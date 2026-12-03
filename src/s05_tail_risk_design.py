"""
===============================================================================
模块 05：双层级尾部风险、压力测试与产品设计权衡 (s05_tail_risk_design.py)
===============================================================================
对应原分工：成员 5（尾部风险分析与保险产品设计）

核心职责：
  0. 跨模块一致性核验：直接调用模块 03 基准（seed=20261130），验证向量化引擎在医疗、
     医保、自付及已对齐的重疾护工年度封顶上与模块 03/04 逐人误差 < 1e-10。
  1. 双层级尾部风险度量：向量化运行 B=2,000 批 × 10,000 人（2,000 万人年，seed=20260501），
     精确计算个人与组合 95% / 99% VaR、TVaR、正态近似偏差、收敛曲线与 Bootstrap 95% CI。
  2. 前向重模拟压力测试：修改前端风险参数（S1 重疾+30%、S2 费用厚尾 d×0.85 中位数不变、
     S3 双重叠加），使用公共随机流重新生成 2,000 批医疗经历并按基准合同重算。
  3. 保障责任贡献分解：按 Euler 法精确分解四大责任对纯保费、个人 95%/99% TVaR 与组合方差的贡献。
  4. 产品设计三维权衡：联动模块 04 代表条款及 2 套推荐优化方案，对比纯保费、组合 99% TVaR 与极端自付。
  5. 输出 5 份规范 CSV + 1 份核心摘要 JSON + 4 张 220 DPI 高清中文图表。

输入依赖：outputs/02_models/model_params.json + s03 基准引擎
输出文件（outputs/05_tail_risk/ 与 figures/05_图1~4_*.png）
===============================================================================
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import json
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from src.config import (
    BASELINE_SIM_SEED,
    BOOTSTRAP_SEED,
    DRUG_SHARE_BETA,
    FIGURES_DIR,
    GROUP_ORDER,
    HOSPITAL_DAYS_PARAM,
    INPATIENT_PROB,
    INSIDE_SHARE_BETA,
    MODEL_PARAMS_JSON,
    MULTI_PORTFOLIO_SEED,
    OUT_05_DIR,
    SPECIFIC_DRUG_THRESHOLD,
    SettlementRules,
    SimulationParameters,
    ensure_directories,
)
from src.s03_simulation_settlement import settle_claims, simulate_experience


GROUP_GENERAL = 0
GROUP_MAJOR = 1
GROUP_INJURY = 2
GROUP_TO_ID = {"普通疾病": GROUP_GENERAL, "恶性肿瘤": GROUP_MAJOR, "损伤及外因": GROUP_INJURY}


@dataclass(frozen=True)
class RiskScenario:
    """前向重模拟压力情景定义。"""

    code: str
    name: str
    major_incidence_mult: float = 1.0     # 含恶性肿瘤组合的无条件发生率乘数
    burr_d_mult: float = 1.0              # Burr XII 尾形状参数 d 乘数（<1 表示右尾加厚）
    preserve_median_on_tail: bool = True  # 下调 d 时同步调整 scale 保持中位数严格不变
    p_any_claim_base: float = 0.20
    social_insured_rate: float = 0.90


# =============================================================================
# 第 1 块：从模块 02 统一参数包加载频率、费用与共现参数（消除重复硬编码）
# =============================================================================
def _load_vec_model_params(params_path: Path = MODEL_PARAMS_JSON) -> dict:
    raw = json.loads(params_path.read_text(encoding="utf-8"))
    freq_params = {
        GROUP_TO_ID[g]: (v["model"], v["parameters"])
        for g, v in raw["frequency_models"].items()
    }
    cost_burr12 = {
        GROUP_TO_ID[g]: (float(v["params_scipy"][0]), float(v["params_scipy"][1]), float(v["params_scipy"][3]))
        for g, v in raw["severity_models"].items()
    }
    group_combos = tuple(
        (tuple(GROUP_TO_ID[g] for g in item["groups"]), int(item["count"]))
        for item in raw["group_combinations"]
    )
    inpatient_prob = {GROUP_TO_ID[g]: INPATIENT_PROB[g] for g in GROUP_ORDER}
    hosp_days = {GROUP_TO_ID[g]: HOSPITAL_DAYS_PARAM[g] for g in GROUP_ORDER}
    inside_beta = {GROUP_TO_ID[g]: INSIDE_SHARE_BETA[g] for g in GROUP_ORDER}
    drug_beta = {GROUP_TO_ID[g]: DRUG_SHARE_BETA[g] for g in GROUP_ORDER}
    return {
        "freq_params": freq_params,
        "cost_burr12": cost_burr12,
        "group_combos": group_combos,
        "inpatient_prob": inpatient_prob,
        "hosp_days": hosp_days,
        "inside_beta": inside_beta,
        "drug_beta": drug_beta,
    }


# =============================================================================
# 第 2 块：向量化高速前向模拟与三方结算引擎（2,000 万人年 < 10 秒）
# =============================================================================
def _sample_positive_count_vec(group: int, n: int, rng: np.random.Generator, freq_params: dict) -> np.ndarray:
    if n == 0:
        return np.empty(0, dtype=np.int64)
    model, params = freq_params[group]
    if model == "one_logser":
        pi, q = params["pi"], params["q"]
        values = np.ones(n, dtype=np.int64)
        remaining = np.flatnonzero(rng.random(n) >= pi)
        while remaining.size:
            proposed = rng.logseries(q, size=remaining.size)
            keep = proposed >= 2
            values[remaining[keep]] = proposed[keep]
            remaining = remaining[~keep]
        return values
    if model == "ztp":
        dist = stats.poisson(params["lambda"])
        p_zero = float(dist.pmf(0))
        draws = np.clip(p_zero + (1.0 - p_zero) * rng.random(n), np.nextafter(p_zero, 1.0), np.nextafter(1.0, 0.0))
        return dist.ppf(draws).astype(np.int64)
    raise ValueError(f"不支持的频率模型：{model}")


def _get_burr_params(group: int, scenario: RiskScenario, cost_burr12: dict) -> tuple[float, float, float]:
    c, d, scale = cost_burr12[group]
    if scenario.burr_d_mult == 1.0:
        return c, d, scale
    d_new = d * scenario.burr_d_mult
    if c * d_new <= 2.0:
        raise ValueError(f"压力后尾指数 c*d={c * d_new:.3f} <= 2，二阶矩发散")
    if scenario.preserve_median_on_tail:
        ratio = (2.0 ** (1.0 / d) - 1.0) / (2.0 ** (1.0 / d_new) - 1.0)
        scale_new = scale * (ratio ** (1.0 / c))
    else:
        scale_new = scale
    return c, d_new, scale_new


def _sample_burr12_vec(c: float, d: float, scale: float, n: int, rng: np.random.Generator) -> np.ndarray:
    """精确逆变换批量抽取 Burr XII(c, d, 0, scale)。"""
    if n == 0:
        return np.empty(0, dtype=np.float64)
    u = np.clip(rng.random(n), np.finfo(np.float64).tiny, 1.0 - np.finfo(np.float64).eps)
    return scale * np.power(np.power(u, -1.0 / d) - 1.0, 1.0 / c)


def _scenario_claim_probs(scenario: RiskScenario, group_combos: tuple) -> tuple[float, np.ndarray]:
    counts = np.array([cnt for _, cnt in group_combos], dtype=np.float64)
    uncond = scenario.p_any_claim_base * (counts / counts.sum())
    for idx, (groups, _) in enumerate(group_combos):
        if GROUP_MAJOR in groups:
            uncond[idx] *= scenario.major_incidence_mult
    p_any_new = float(uncond.sum())
    if p_any_new >= 1.0:
        raise ValueError(f"压力后年度总出险率 {p_any_new:.4f} >= 1")
    return p_any_new, uncond / p_any_new


def simulate_portfolios(n_portfolios: int, n_insured: int, scenario: RiskScenario, seed: int, mp: dict) -> dict:
    """向量化生成 n_portfolios 个独立组合（每批 n_insured 人）的逐笔医疗经历。"""
    rng = np.random.default_rng(seed)
    group_combos = mp["group_combos"]
    p_any, cond_probs = _scenario_claim_probs(scenario, group_combos)

    claimants_per_port = rng.binomial(n_insured, p_any, size=n_portfolios)
    n_claimants = int(claimants_per_port.sum())
    claimant_port = np.repeat(np.arange(n_portfolios, dtype=np.int32), claimants_per_port)
    claimant_social_y = rng.random(n_claimants) < scenario.social_insured_rate
    combo_idx = rng.choice(len(group_combos), size=n_claimants, p=cond_probs)

    parts = {k: [] for k in ("pid", "grp", "cost", "inp", "days", "inside", "drug_sh")}
    for g in (GROUP_GENERAL, GROUP_MAJOR, GROUP_INJURY):
        valid_combos = [i for i, (grps, _) in enumerate(group_combos) if g in grps]
        pids_g = np.flatnonzero(np.isin(combo_idx, valid_combos)).astype(np.int32)
        if pids_g.size == 0:
            continue
        counts_g = _sample_positive_count_vec(g, pids_g.size, rng, mp["freq_params"])
        rep_pids = np.repeat(pids_g, counts_g)
        m = rep_pids.size

        c, d, scale = _get_burr_params(g, scenario, mp["cost_burr12"])
        costs_g = _sample_burr12_vec(c, d, scale, m, rng)

        is_inp = rng.random(m) < mp["inpatient_prob"][g]
        days_g = np.zeros(m, dtype=np.float64)
        n_inp = int(is_inp.sum())
        if n_inp > 0:
            mean_d, sigma_d = mp["hosp_days"][g]
            mu_d = np.log(mean_d) - 0.5 * sigma_d**2
            days_g[is_inp] = np.clip(np.rint(rng.lognormal(mu_d, sigma_d, size=n_inp)), 1.0, 90.0)

        a_in, b_in = mp["inside_beta"][g]
        a_dr, b_dr = mp["drug_beta"][g]
        parts["pid"].append(rep_pids)
        parts["grp"].append(np.full(m, g, dtype=np.int8))
        parts["cost"].append(costs_g)
        parts["inp"].append(is_inp)
        parts["days"].append(days_g)
        parts["inside"].append(costs_g * rng.beta(a_in, b_in, size=m))
        parts["drug_sh"].append(rng.beta(a_dr, b_dr, size=m))

    claim_pid = np.concatenate(parts["pid"])
    claim_grp = np.concatenate(parts["grp"])
    claim_cost = np.concatenate(parts["cost"])
    claim_inp = np.concatenate(parts["inp"])
    claim_days = np.concatenate(parts["days"])
    claim_inside = np.concatenate(parts["inside"])
    claim_drug_share = np.concatenate(parts["drug_sh"])

    # 按 (投保人, 出险日) 稳定排序，再赋予每人年内就诊序号 claim_rank
    n_claims = claim_pid.size
    claim_day = rng.integers(0, 365, size=n_claims, dtype=np.int16)
    order = np.lexsort((claim_day, claim_pid))
    claim_pid = claim_pid[order]
    claim_grp = claim_grp[order]
    claim_cost = claim_cost[order]
    claim_inp = claim_inp[order]
    claim_days = claim_days[order]
    claim_inside = claim_inside[order]
    claim_drug_share = claim_drug_share[order]

    is_new = np.empty(n_claims, dtype=bool)
    is_new[0] = True
    is_new[1:] = claim_pid[1:] != claim_pid[:-1]
    run_starts = np.flatnonzero(is_new)
    claim_rank = (np.arange(n_claims) - run_starts[np.cumsum(is_new) - 1]).astype(np.int16)

    return {
        "n_portfolios": n_portfolios,
        "n_insured": n_insured,
        "n_claimants": n_claimants,
        "n_claims": n_claims,
        "p_any_theoretical": p_any,
        "claimant_port": claimant_port,
        "claimant_social_y": claimant_social_y,
        "claim_pid": claim_pid,
        "claim_grp": claim_grp,
        "claim_cost": claim_cost,
        "claim_inp": claim_inp,
        "claim_days": claim_days,
        "claim_inside": claim_inside,
        "claim_drug_share": claim_drug_share,
        "claim_rank": claim_rank,
    }


def settle_portfolios(exp: dict, rules: SettlementRules) -> dict:
    """按年内赔案次序 rank=0,1,2... 逐轮向量化结算，与模块 03 逐笔循环严格等价。"""
    n_port, n_ins, m_claimants = exp["n_portfolios"], exp["n_insured"], exp["n_claimants"]
    claim_pid, claim_grp = exp["claim_pid"], exp["claim_grp"]
    claim_cost, claim_inp, claim_days = exp["claim_cost"], exp["claim_inp"], exp["claim_days"]
    claim_inside, claim_drug_share, claim_rank = exp["claim_inside"], exp["claim_drug_share"], exp["claim_rank"]
    claimant_social_y, claimant_port = exp["claimant_social_y"], exp["claimant_port"]

    basic_used = np.zeros(m_claimants, dtype=np.float64)
    gen_ded_used = np.zeros(m_claimants, dtype=np.float64)
    maj_ded_used = np.zeros(m_claimants, dtype=np.float64)
    drg_ded_used = np.zeros(m_claimants, dtype=np.float64)

    gen_paid = np.zeros(m_claimants, dtype=np.float64)
    maj_paid = np.zeros(m_claimants, dtype=np.float64)
    drg_paid = np.zeros(m_claimants, dtype=np.float64)
    shared_paid = np.zeros(m_claimants, dtype=np.float64)

    nurs_days_used = np.zeros(m_claimants, dtype=np.float64)
    nurs_paid = np.zeros(m_claimants, dtype=np.float64)
    total_cost_acc = np.zeros(m_claimants, dtype=np.float64)
    oop_acc = np.zeros(m_claimants, dtype=np.float64)

    max_rank = int(claim_rank.max()) if claim_rank.size > 0 else -1
    for r in range(max_rank + 1):
        idx = np.flatnonzero(claim_rank == r)
        pids = claim_pid[idx]
        grps = claim_grp[idx]
        total = claim_cost[idx]
        inside = claim_inside[idx]
        drg_sh = claim_drug_share[idx]
        inp = claim_inp[idx]
        days = claim_days[idx]
        soc_y = claimant_social_y[pids]

        # 1) 基本医保
        basic_cand = np.maximum(rules.basic_ratio * (inside - rules.basic_deductible), 0.0)
        basic = np.where(soc_y, np.minimum(np.minimum(basic_cand, np.maximum(rules.basic_cap - basic_used[pids], 0.0)), total), 0.0)
        basic_used[pids] += basic

        remaining = np.maximum(total - basic, 0.0)
        sanction = np.where(soc_y, 1.0, rules.no_social_factor)

        # 2) 责任互斥分配与年度累计免赔
        is_major = grps == GROUP_MAJOR
        is_spec = is_major & (drg_sh >= SPECIFIC_DRUG_THRESHOLD)
        drg_elig = np.where(is_spec, remaining * drg_sh, 0.0)
        maj_elig = np.where(is_major, remaining - drg_elig, 0.0)
        gen_elig = np.where(~is_major, remaining, 0.0)

        gen_ded = np.minimum(gen_elig, np.maximum(rules.general_deductible - gen_ded_used[pids], 0.0))
        gen_ded_used[pids] += gen_ded
        maj_ded = np.minimum(maj_elig, np.maximum(rules.major_deductible - maj_ded_used[pids], 0.0))
        maj_ded_used[pids] += maj_ded
        drg_ded = np.minimum(drg_elig, np.maximum(rules.drug_deductible - drg_ded_used[pids], 0.0))
        drg_ded_used[pids] += drg_ded

        # 3) 分项限额与共享限额扣减（重疾 -> 特药 -> 一般）
        maj_cand = np.maximum(maj_elig - maj_ded, 0.0) * rules.major_ratio * sanction
        drg_cand = np.maximum(drg_elig - drg_ded, 0.0) * rules.drug_ratio * sanction
        gen_cand = np.maximum(gen_elig - gen_ded, 0.0) * rules.general_ratio * sanction

        shared_rem = np.maximum(rules.shared_limit - shared_paid[pids], 0.0)
        maj_pay = np.minimum(maj_cand, np.minimum(np.maximum(rules.major_limit - maj_paid[pids], 0.0), shared_rem))
        maj_paid[pids] += maj_pay
        shared_rem -= maj_pay

        drg_pay = np.minimum(drg_cand, np.minimum(np.maximum(rules.drug_limit - drg_paid[pids], 0.0), shared_rem))
        drg_paid[pids] += drg_pay
        shared_rem -= drg_pay

        gen_pay = np.minimum(gen_cand, np.minimum(np.maximum(rules.general_limit - gen_paid[pids], 0.0), shared_rem))
        gen_paid[pids] += gen_pay
        shared_paid[pids] += maj_pay + drg_pay + gen_pay

        comm_med = maj_pay + drg_pay + gen_pay

        # 4) 重疾护工（年度累计 30 天 / 15,000 元封顶）
        nurs_cond = is_major & inp & (days > 0.0)
        eff_days = np.where(nurs_cond, np.minimum(days, np.maximum(rules.nursing_max_days - nurs_days_used[pids], 0.0)), 0.0)
        n_pay = np.minimum(eff_days * rules.nursing_daily, np.maximum(rules.nursing_limit - nurs_paid[pids], 0.0))
        nurs_days_used[pids] += eff_days
        nurs_paid[pids] += n_pay

        # 5) 个人自付
        total_cost_acc[pids] += total
        oop_acc[pids] += np.maximum(total - basic - comm_med, 0.0)

    med_paid = gen_paid + maj_paid + drg_paid
    full_paid = med_paid + nurs_paid
    return {
        "n_portfolios": n_port,
        "n_insured": n_ins,
        "n_total_insured": n_port * n_ins,
        "ind_basic": basic_used,
        "ind_gen": gen_paid,
        "ind_maj": maj_paid,
        "ind_drg": drg_paid,
        "ind_nurs": nurs_paid,
        "ind_med": med_paid,
        "ind_full": full_paid,
        "ind_oop": oop_acc,
        "port_gen": np.bincount(claimant_port, weights=gen_paid, minlength=n_port),
        "port_maj": np.bincount(claimant_port, weights=maj_paid, minlength=n_port),
        "port_drg": np.bincount(claimant_port, weights=drg_paid, minlength=n_port),
        "port_nurs": np.bincount(claimant_port, weights=nurs_paid, minlength=n_port),
        "port_med": np.bincount(claimant_port, weights=med_paid, minlength=n_port),
        "port_full": np.bincount(claimant_port, weights=full_paid, minlength=n_port),
        "port_oop": np.bincount(claimant_port, weights=oop_acc, minlength=n_port),
    }


# =============================================================================
# 第 3 块：精确含零 VaR / TVaR 计算与 Bootstrap 稳定性估计
# =============================================================================
def var_tvar_with_zeros(pos_values: np.ndarray, total_n: int, alpha: float) -> tuple[float, float]:
    n_pos = pos_values.size
    n_zero = total_n - n_pos
    if n_zero / total_n >= alpha:
        tail_cnt = total_n * (1.0 - alpha)
        return 0.0, float(pos_values.sum() / tail_cnt) if tail_cnt > 0 else 0.0
    sorted_pos = np.sort(pos_values)
    pos_f = alpha * (total_n - 1) - n_zero
    lo = int(np.floor(pos_f))
    hi = min(int(np.ceil(pos_f)), n_pos - 1)
    frac = pos_f - lo
    v = float(sorted_pos[lo] * (1.0 - frac) + sorted_pos[hi] * frac)
    tail = sorted_pos[sorted_pos >= v]
    return v, float(tail.mean()) if tail.size > 0 else v


def var_tvar_array(values: np.ndarray, alpha: float) -> tuple[float, float]:
    v = float(np.quantile(values, alpha))
    tail = values[values >= v]
    return v, float(tail.mean()) if tail.size > 0 else v


def bootstrap_var_tvar_ci(values: np.ndarray, alpha: float, n_boot: int = 2_000, seed: int = BOOTSTRAP_SEED) -> dict:
    rng = np.random.default_rng(seed)
    n = values.size
    vars_b, tvars_b = np.empty(n_boot), np.empty(n_boot)
    for b in range(n_boot):
        sample = values[rng.integers(0, n, size=n)]
        v = np.quantile(sample, alpha)
        vars_b[b] = v
        tvars_b[b] = sample[sample >= v].mean()
    return {
        "var_se": float(vars_b.std(ddof=1)),
        "var_ci_lo": float(np.quantile(vars_b, 0.025)),
        "var_ci_hi": float(np.quantile(vars_b, 0.975)),
        "tvar_se": float(tvars_b.std(ddof=1)),
        "tvar_ci_lo": float(np.quantile(tvars_b, 0.025)),
        "tvar_ci_hi": float(np.quantile(tvars_b, 0.975)),
    }


# =============================================================================
# 第 4 块：与模块 03 基准（已对齐护工年封顶）逐人交叉核验
# =============================================================================
def verify_against_module03() -> dict:
    """用模块 03 生成的完全同一份基准经历，验证向量化引擎逐人误差 < 1e-9。"""
    _, experience = simulate_experience(SimulationParameters())
    _, annual_m3, _ = settle_claims(experience, SettlementRules())

    exp_s = experience.copy()
    exp_s["出险日期"] = pd.to_datetime(exp_s["出险日期"])
    exp_s = exp_s.sort_values(["投保人ID", "年度", "出险日期", "赔案序号"], kind="stable").reset_index(drop=True)

    unique_pids, inv_pids = np.unique(exp_s["投保人ID"].values, return_inverse=True)
    m_claimants = unique_pids.size
    first_idx = np.empty(m_claimants, dtype=np.int64)
    first_idx[inv_pids[::-1]] = np.arange(len(exp_s) - 1, -1, -1)
    soc_y = exp_s["社保类型"].values[first_idx] == "Y"

    is_new = np.empty(len(exp_s), dtype=bool)
    is_new[0] = True
    is_new[1:] = inv_pids[1:] != inv_pids[:-1]
    run_starts = np.flatnonzero(is_new)
    ranks = (np.arange(len(exp_s)) - run_starts[np.cumsum(is_new) - 1]).astype(np.int16)

    total_c = exp_s["医疗总费用"].values.astype(np.float64)
    drug_c = np.minimum(np.maximum(exp_s["总费用_各种药品费"].values.astype(np.float64), 0.0), total_c)
    exp_vec = {
        "n_portfolios": 1,
        "n_insured": 10_000,
        "n_claimants": m_claimants,
        "n_claims": len(exp_s),
        "p_any_theoretical": 0.20,
        "claimant_port": np.zeros(m_claimants, dtype=np.int32),
        "claimant_social_y": soc_y,
        "claim_pid": inv_pids.astype(np.int32),
        "claim_grp": exp_s["疾病组"].map(GROUP_TO_ID).values.astype(np.int8),
        "claim_cost": total_c,
        "claim_inp": exp_s["就诊类型"].values == "住院",
        "claim_days": exp_s["住院时长_天"].values.astype(np.float64),
        "claim_inside": exp_s["医保目录内费用"].values.astype(np.float64),
        "claim_drug_share": np.where(total_c > 0, drug_c / total_c, 0.0),
        "claim_rank": ranks,
    }
    res_vec = settle_portfolios(exp_vec, SettlementRules())
    ann_m3 = annual_m3.sort_values("投保人ID").reset_index(drop=True)

    diff_med = float(np.max(np.abs(res_vec["ind_med"] - ann_m3["商保医疗赔款"].values)))
    diff_oop = float(np.max(np.abs(res_vec["ind_oop"] - ann_m3["个人自付"].values)))
    diff_basic = float(np.max(np.abs(res_vec["ind_basic"] - ann_m3["医保支付"].values)))
    diff_nurs = float(np.max(np.abs(res_vec["ind_nurs"] - ann_m3["定额给付"].values)))
    diff_full = float(np.max(np.abs(res_vec["ind_full"] - ann_m3["商保完整赔款"].values)))
    assert max(diff_med, diff_oop, diff_basic, diff_nurs, diff_full) < 1e-9

    base_full = np.zeros(10_000, dtype=np.float64)
    base_med = np.zeros(10_000, dtype=np.float64)
    base_full[:m_claimants] = res_vec["ind_full"]
    base_med[:m_claimants] = res_vec["ind_med"]
    return {
        "verification": {
            "seed": BASELINE_SIM_SEED,
            "n_insured": 10_000,
            "n_claimants": int(m_claimants),
            "n_claims": int(len(exp_s)),
            "m3_med_pure_premium": float(res_vec["port_med"][0] / 10_000),
            "m4_full_pure_premium": float(res_vec["port_full"][0] / 10_000),
            "m3_nursing_aligned_sum": float(ann_m3["定额给付"].sum()),
            "m5_nursing_vec_sum": float(res_vec["port_nurs"][0]),
            "max_abs_diff_med": diff_med,
            "max_abs_diff_basic": diff_basic,
            "max_abs_diff_oop": diff_oop,
            "max_abs_diff_nursing": diff_nurs,
            "max_abs_diff_full": diff_full,
        },
        "base_full": base_full,
        "base_med": base_med,
    }


# =============================================================================
# 第 5 块：4 张高清中文图表绘制（220 DPI，直接用于报告与 PPT）
# =============================================================================
def _setup_style() -> None:
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["axes.spines.top"] = False
    plt.rcParams["axes.spines.right"] = False


def _plot_fig1(port_full: np.ndarray, conv_df: pd.DataFrame, out_path: Path) -> None:
    _setup_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.0), gridspec_kw={"width_ratios": [1.25, 1.0]})
    x_w = port_full / 1e4
    mean_w, std_w = float(x_w.mean()), float(x_w.std(ddof=1))
    var95, _ = var_tvar_array(x_w, 0.95)
    var99, tvar99 = var_tvar_array(x_w, 0.99)

    ax1.hist(x_w, bins=40, density=True, color="#4C78A8", alpha=0.55, edgecolor="white", lw=0.6, label="模拟经验分布")
    grid = np.linspace(x_w.min(), x_w.max(), 300)
    ax1.plot(grid, stats.norm.pdf(grid, mean_w, std_w), color="#264653", ls="--", lw=1.8, label="同均值/方差正态参考")
    ax1.axvline(mean_w, color="#1D3557", lw=1.8, label=f"期望总赔款: {mean_w:,.1f}万")
    ax1.axvline(var95, color="#E76F51", lw=1.7, ls="-.", label=f"95% VaR: {var95:,.1f}万")
    ax1.axvline(var99, color="#D62828", lw=1.9, label=f"99% VaR: {var99:,.1f}万")
    ax1.axvline(tvar99, color="#7F0000", lw=2.0, ls=":", label=f"99% TVaR: {tvar99:,.1f}万")
    ax1.set_title("A. 固定1万人组合年度总赔款分布（B=2,000次模拟）", fontsize=11.5, fontweight="bold", pad=10)
    ax1.set_xlabel("组合年度总赔款（万元，完整产品口径）", fontsize=10)
    ax1.set_ylabel("概率密度", fontsize=10)
    ax1.legend(frameon=True, facecolor="white", framealpha=0.9, fontsize=8.5, loc="upper right")
    ax1.grid(axis="y", alpha=0.25)

    ax2.plot(conv_df["批次数B"], conv_df["组合TVaR99_万元"], marker="o", color="#7F0000", lw=2.0, label="99% TVaR")
    ax2.plot(conv_df["批次数B"], conv_df["组合VaR99_万元"], marker="s", color="#D62828", lw=1.8, label="99% VaR")
    ax2.plot(conv_df["批次数B"], conv_df["组合TVaR95_万元"], marker="^", color="#F4A261", lw=1.8, label="95% TVaR")
    ax2.plot(conv_df["批次数B"], conv_df["组合VaR95_万元"], marker="d", color="#E76F51", lw=1.6, ls="--", label="95% VaR")
    ax2.set_title("B. 组合尾部风险估计随模拟批次数的收敛性", fontsize=11.5, fontweight="bold", pad=10)
    ax2.set_xlabel("独立组合模拟批次数 B（每批10,000人）", fontsize=10)
    ax2.set_ylabel("风险指标估计值（万元）", fontsize=10)
    ax2.set_ylim(conv_df["组合VaR95_万元"].min() - 12, conv_df["组合TVaR99_万元"].max() + 36)
    ax2.legend(frameon=True, facecolor="white", ncol=2, fontsize=8.5, loc="upper right")
    ax2.grid(alpha=0.25)

    fig.tight_layout(w_pad=2.5)
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _plot_fig2(stress_df: pd.DataFrame, out_path: Path) -> None:
    _setup_style()
    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.7))
    labels = stress_df["简称"].tolist()
    x = np.arange(len(labels))
    colors = ["#4C78A8", "#F4A261", "#E76F51", "#B2182B"]
    specs = [
        ("完整产品纯保费_元", "A. 人均完整纯保费（元/人）"),
        ("组合TVaR99_万元", "B. 1万人组合 99% TVaR（万元）"),
        ("个人平均自付_元", "C. 人均个人自付（元/人）"),
    ]
    for ax, (col, title) in zip(axes, specs):
        vals = stress_df[col].values
        bars = ax.bar(x, vals, color=colors, width=0.58, edgecolor="white")
        base = vals[0]
        for bar, v in zip(bars, vals):
            pct = (v / base - 1.0) * 100
            tag = "基准" if abs(pct) < 1e-6 else f"+{pct:.1f}%"
            ax.text(bar.get_x() + bar.get_width() / 2, v + base * 0.02, f"{v:,.0f}\n({tag})", ha="center", va="bottom", fontsize=8.8, fontweight="bold")
        ax.set_title(title, fontsize=11, fontweight="bold", pad=10)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=9)
        ax.set_ylim(0, vals.max() * 1.22)
        ax.grid(axis="y", alpha=0.25)
    fig.suptitle("压力测试：前向重模拟下的期望赔款、尾部风险与个人负担对比（B=2,000批 × 10,000人）", fontsize=12.2, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _plot_fig3(contrib_df: pd.DataFrame, out_path: Path) -> None:
    _setup_style()
    fig, ax = plt.subplots(figsize=(10.4, 5.2))
    items = contrib_df["保障责任"].tolist()
    x, w = np.arange(len(items)), 0.20
    series = [
        ("纯保费占比_%", "纯保费均值占比", "#4C78A8", -1.5),
        ("个人TVaR95贡献_%", "个人 95% TVaR 贡献", "#72B7B2", -0.5),
        ("个人TVaR99贡献_%", "个人 99% TVaR 贡献", "#E76F51", 0.5),
        ("组合方差贡献_%", "组合波动（方差）贡献", "#9E2A2B", 1.5),
    ]
    max_h = 0.0
    for col, lbl, color, shift in series:
        vals = contrib_df[col].values
        max_h = max(max_h, float(vals.max()))
        bars = ax.bar(x + shift * w, vals, w, label=lbl, color=color)
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.8, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.2)
    ax.set_title("各保障责任对纯保费、极端尾部风险与组合波动的贡献分解（Euler 法）", fontsize=12, fontweight="bold", pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels(items, fontsize=10.5)
    ax.set_ylabel("占对应风险指标的比例（%）", fontsize=10)
    ax.set_ylim(0, max_h * 1.18)
    ax.legend(frameon=True, facecolor="white", ncol=2, fontsize=9.2, loc="upper right")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _plot_fig4(prod_df: pd.DataFrame, out_path: Path) -> None:
    _setup_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.4), gridspec_kw={"width_ratios": [1.25, 1.0]})
    x = prod_df["完整产品纯保费_元"].values
    y = prod_df["个人TVaR99自付_元"].values / 1e4
    z = prod_df["组合TVaR99_万元"].values

    sc = ax1.scatter(x, y, c=z, cmap="RdYlBu_r", s=165, edgecolors="#222222", lw=1.1, zorder=4)
    fig.colorbar(sc, ax=ax1, pad=0.02).set_label("1万人组合 99% TVaR（万元）", fontsize=9)
    frontier = ["一般免赔0元", "一般免赔5000元", "基准方案", "推荐A: 免赔1.5万(保100%)", "一般免赔20000元"]
    fsub = prod_df.set_index("方案").loc[frontier]
    ax1.plot(fsub["完整产品纯保费_元"].values, fsub["个人TVaR99自付_元"].values / 1e4, color="#457B9D", ls="--", lw=1.4, alpha=0.8, zorder=2, label="100%赔付免赔额前沿")

    offsets = {
        "基准方案": (18, 12), "一般免赔0元": (-92, 10), "一般免赔5000元": (16, -4),
        "一般免赔20000元": (14, -14), "重疾免赔10000元": (-64, -24), "一般赔付80%": (14, 6),
        "一般限额10万元": (14, 6), "推荐A: 免赔1.5万(保100%)": (18, 6), "推荐B: 1.5万+90%共付": (14, 4),
    }
    for _, row in prod_df.iterrows():
        name = row["方案"]
        dx, dy = offsets.get(name, (10, 8))
        ax1.annotate(
            name,
            xy=(row["完整产品纯保费_元"], row["个人TVaR99自付_元"] / 1e4),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=8.4,
            fontweight="bold" if ("推荐" in name or name == "基准方案") else "normal",
            color="#9E2A2B" if "推荐" in name else ("#1D3557" if name == "基准方案" else "#333333"),
            arrowprops=dict(arrowstyle="-", color="#777777", lw=0.75),
        )
    ax1.set_title("A. 成本与灾难性自付权衡前沿（左下更优，色标为组合99% TVaR）", fontsize=10.8, fontweight="bold", pad=10)
    ax1.set_xlabel("完整产品纯保费（元/人/年）", fontsize=10)
    ax1.set_ylabel("个人 99% 极端自付 TVaR99（万元/人）", fontsize=10)
    ax1.set_xlim(x.min() - 150, x.max() + 260)
    ax1.set_ylim(y.min() - 0.25, y.max() + 0.22)
    ax1.legend(frameon=True, facecolor="white", fontsize=8.5, loc="upper right")
    ax1.grid(alpha=0.25)

    sub = prod_df[prod_df["方案"] != "基准方案"].copy().iloc[::-1]
    yy, h = np.arange(len(sub)), 0.36
    ax2.barh(yy + h / 2, sub["纯保费变化_%"], height=h, color="#4C78A8", label="纯保费变化(%)")
    ax2.barh(yy - h / 2, sub["组合TVaR99变化_%"], height=h, color="#D62828", label="组合 99% TVaR 变化(%)")
    ax2.axvline(0, color="#333333", lw=1.0)
    ax2.set_yticks(yy)
    ax2.set_yticklabels(sub["方案"], fontsize=8.8)
    ax2.set_xlabel("相对基准方案的变化幅度（%）", fontsize=10)
    ax2.set_title("B. 条款调整对纯保费与组合尾部风险的相对影响", fontsize=10.8, fontweight="bold", pad=10)
    ax2.legend(frameon=True, facecolor="white", fontsize=8.8, loc="lower right")
    ax2.grid(axis="x", alpha=0.25)

    fig.tight_layout(w_pad=2.2)
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# 第 6 块：对外主入口 run_tail_risk_module()
# =============================================================================
def run_tail_risk_module(n_portfolios: int = 2_000, n_insured: int = 10_000) -> dict:
    """执行模块 05 全部尾部风险、压力测试、责任分解、产品权衡与出图。"""
    ensure_directories()
    t0 = time.time()
    mp = _load_vec_model_params()
    base_rules = SettlementRules()

    # 6.0 引擎一致性对拍（与已修正护工年封顶的模块 03 逐人核验）
    ver = verify_against_module03()
    vinfo = ver["verification"]

    # 6.1 基准多批次模拟 + 双层级 VaR/TVaR + 收敛与 Bootstrap
    s0 = RiskScenario(code="S0", name="基准情景")
    exp_s0 = simulate_portfolios(n_portfolios, n_insured, s0, seed=MULTI_PORTFOLIO_SEED, mp=mp)
    res_s0 = settle_portfolios(exp_s0, base_rules)

    def _tail_row(level: str, metric: str, vals: np.ndarray, total_n: int, is_port: bool) -> dict:
        if is_port:
            mean, sd = float(vals.mean()), float(vals.std(ddof=1))
            skew = float(stats.skew(vals, bias=False))
            v95, tv95 = var_tvar_array(vals, 0.95)
            v99, tv99 = var_tvar_array(vals, 0.99)
        else:
            mean = float(vals.sum()) / total_n
            sd = float(np.sqrt(max((float(np.square(vals).sum()) - total_n * mean * mean) / (total_n - 1), 0.0)))
            m3 = float(np.power(vals - mean, 3).sum() + (total_n - vals.size) * ((-mean) ** 3)) / total_n
            skew = float(m3 / (sd**3)) if sd > 0 else 0.0
            v95, tv95 = var_tvar_with_zeros(vals, total_n, 0.95)
            v99, tv99 = var_tvar_with_zeros(vals, total_n, 0.99)
        return {
            "统计层级": level, "统计口径": metric, "样本规模": total_n,
            "期望_元": mean, "标准差_元": sd, "偏度": skew,
            "VaR95_元": v95, "TVaR95_元": tv95, "VaR99_元": v99, "TVaR99_元": tv99,
            "最大值_元": float(vals.max()), "99%非预期损失_元": v99 - mean,
            "99%TVaR风险附加率_%": (tv99 - mean) / mean * 100 if mean > 0 else 0.0,
        }

    tail_df = pd.DataFrame([
        _tail_row("个人层级(基准1万人)", "完整产品给付", ver["base_full"][ver["base_full"] > 0], 10_000, False),
        _tail_row("个人层级(基准1万人)", "纯医疗补偿", ver["base_med"][ver["base_med"] > 0], 10_000, False),
        _tail_row("个人层级(大样本2000万人年)", "完整产品给付", res_s0["ind_full"], res_s0["n_total_insured"], False),
        _tail_row("个人层级(大样本2000万人年)", "纯医疗补偿", res_s0["ind_med"], res_s0["n_total_insured"], False),
        _tail_row("个人层级(仅出险人群条件)", "完整产品给付", res_s0["ind_full"], res_s0["ind_full"].size, True),
        _tail_row("组合层级(1万人×2000批)", "完整产品总赔款", res_s0["port_full"], n_portfolios, True),
        _tail_row("组合层级(1万人×2000批)", "纯医疗补偿总赔款", res_s0["port_med"], n_portfolios, True),
    ])
    tail_df.to_csv(OUT_05_DIR / "05_双层级尾部风险指标.csv", index=False, encoding="utf-8-sig")

    pf = res_s0["port_full"]
    pf_mean, pf_std = float(pf.mean()), float(pf.std(ddof=1))
    z95, z99 = stats.norm.ppf(0.95), stats.norm.ppf(0.99)
    norm_var95, norm_tvar95 = pf_mean + z95 * pf_std, pf_mean + (stats.norm.pdf(z95) / 0.05) * pf_std
    norm_var99, norm_tvar99 = pf_mean + z99 * pf_std, pf_mean + (stats.norm.pdf(z99) / 0.01) * pf_std
    emp_var95, emp_tvar95 = var_tvar_array(pf, 0.95)
    emp_var99, emp_tvar99 = var_tvar_array(pf, 0.99)
    boot95 = bootstrap_var_tvar_ci(pf, 0.95)
    boot99 = bootstrap_var_tvar_ci(pf, 0.99)

    conv_rows = []
    for b_sub in (50, 100, 200, 500, 1_000, 1_500, 2_000):
        sub = pf[:b_sub] / 1e4
        v95, tv95 = var_tvar_array(sub, 0.95)
        v99, tv99 = var_tvar_array(sub, 0.99)
        conv_rows.append({"批次数B": b_sub, "组合期望_万元": float(sub.mean()), "组合标准差_万元": float(sub.std(ddof=1)), "组合VaR95_万元": v95, "组合TVaR95_万元": tv95, "组合VaR99_万元": v99, "组合TVaR99_万元": tv99})
    conv_df = pd.DataFrame(conv_rows)
    conv_df.to_csv(OUT_05_DIR / "05_组合尾部收敛检验.csv", index=False, encoding="utf-8-sig")

    # 6.2 三类前向重模拟压力测试
    stress_specs = [
        (s0, "基准(S0)"),
        (RiskScenario("S1", "重疾发生风险提高(+30%)", major_incidence_mult=1.30), "重疾+30%(S1)"),
        (RiskScenario("S2", "高额医疗费用波动加剧(d×0.85,中位数不变)", burr_d_mult=0.85, preserve_median_on_tail=True), "费用厚尾(S2)"),
        (RiskScenario("S3", "双重叠加压力(重疾+30%且费用厚尾)", major_incidence_mult=1.30, burr_d_mult=0.85, preserve_median_on_tail=True), "双重叠加(S3)"),
    ]
    stress_rows = []
    for sc, short_name in stress_specs:
        exp_sc, res_sc = (exp_s0, res_s0) if sc.code == "S0" else (
            (e := simulate_portfolios(n_portfolios, n_insured, sc, seed=MULTI_PORTFOLIO_SEED, mp=mp)),
            settle_portfolios(e, base_rules),
        )
        n_tot = res_sc["n_total_insured"]
        p_full, p_med, p_oop = res_sc["port_full"], res_sc["port_med"], res_sc["port_oop"]
        ind_v95, ind_tv95 = var_tvar_with_zeros(res_sc["ind_full"], n_tot, 0.95)
        ind_v99, ind_tv99 = var_tvar_with_zeros(res_sc["ind_full"], n_tot, 0.99)
        oop_v99, oop_tv99 = var_tvar_with_zeros(res_sc["ind_oop"], n_tot, 0.99)
        pv95, ptv95 = var_tvar_array(p_full, 0.95)
        pv99, ptv99 = var_tvar_array(p_full, 0.99)
        stress_rows.append({
            "情景编码": sc.code, "简称": short_name, "情景描述": sc.name,
            "年度出险率_%": exp_sc["p_any_theoretical"] * 100,
            "医疗补偿纯保费_元": float(p_med.mean() / n_insured),
            "完整产品纯保费_元": float(p_full.mean() / n_insured),
            "个人VaR95_元": ind_v95, "个人TVaR95_元": ind_tv95,
            "个人VaR99_元": ind_v99, "个人TVaR99_元": ind_tv99,
            "组合期望总赔款_万元": float(p_full.mean() / 1e4),
            "组合标准差_万元": float(p_full.std(ddof=1) / 1e4),
            "组合VaR95_万元": pv95 / 1e4, "组合TVaR95_万元": ptv95 / 1e4,
            "组合VaR99_万元": pv99 / 1e4, "组合TVaR99_万元": ptv99 / 1e4,
            "组合99%TVaR风险附加率_%": (ptv99 - float(p_full.mean())) / float(p_full.mean()) * 100,
            "个人平均自付_元": float(p_oop.mean() / n_insured),
            "个人VaR99自付_元": oop_v99, "个人TVaR99自付_元": oop_tv99,
            "单人超50万赔案数_每千万": float((res_sc["ind_full"] > 500_000).sum() / (n_tot / 1e7)),
            "单人超100万赔案数_每千万": float((res_sc["ind_full"] > 1_000_000).sum() / (n_tot / 1e7)),
        })
    stress_df = pd.DataFrame(stress_rows)
    stress_df["纯保费变化_%"] = (stress_df["完整产品纯保费_元"] / stress_df.loc[0, "完整产品纯保费_元"] - 1.0) * 100
    stress_df["组合TVaR99变化_%"] = (stress_df["组合TVaR99_万元"] / stress_df.loc[0, "组合TVaR99_万元"] - 1.0) * 100
    stress_df["个人自付变化_%"] = (stress_df["个人平均自付_元"] / stress_df.loc[0, "个人平均自付_元"] - 1.0) * 100
    stress_df.to_csv(OUT_05_DIR / "05_压力测试结果对比.csv", index=False, encoding="utf-8-sig")

    # 6.3 保障责任 Euler 精确贡献分解
    n_tot0 = res_s0["n_total_insured"]
    ind_f = res_s0["ind_full"]
    ind_v95_0, ind_tv95_0 = var_tvar_with_zeros(ind_f, n_tot0, 0.95)
    ind_v99_0, ind_tv99_0 = var_tvar_with_zeros(ind_f, n_tot0, 0.99)
    mask_i95, mask_i99 = ind_f >= ind_v95_0, ind_f >= ind_v99_0
    mask_p95, mask_p99 = pf >= emp_var95, pf >= emp_var99
    p_var_tot = float(pf.var(ddof=1))

    contrib_rows = []
    for rname, ikey, pkey in (("一般医疗", "ind_gen", "port_gen"), ("重大疾病医疗", "ind_maj", "port_maj"), ("特定药品", "ind_drg", "port_drg"), ("重疾护工", "ind_nurs", "port_nurs")):
        iv, pv = res_s0[ikey], res_s0[pkey]
        mean_pp = float(iv.sum() / n_tot0)
        mean_sh = mean_pp / (pf_mean / n_insured) * 100
        i95, i99 = float(iv[mask_i95].mean()), float(iv[mask_i99].mean())
        p95, p99 = float(pv[mask_p95].mean()), float(pv[mask_p99].mean())
        _, loo_tv99 = var_tvar_array(pf - pv, 0.99)
        contrib_rows.append({
            "保障责任": rname,
            "纯保费贡献_元": mean_pp, "纯保费占比_%": mean_sh,
            "个人TVaR95贡献_元": i95, "个人TVaR95贡献_%": i95 / ind_tv95_0 * 100,
            "个人TVaR99贡献_元": i99, "个人TVaR99贡献_%": i99 / ind_tv99_0 * 100,
            "个人99%尾部集中度倍数": (i99 / ind_tv99_0 * 100) / mean_sh,
            "组合TVaR95贡献_万元": p95 / 1e4, "组合TVaR95贡献_%": p95 / emp_tvar95 * 100,
            "组合TVaR99贡献_万元": p99 / 1e4, "组合TVaR99贡献_%": p99 / emp_tvar99 * 100,
            "组合超额TVaR99贡献_%": (p99 - float(pv.mean())) / (emp_tvar99 - pf_mean) * 100,
            "组合方差贡献_%": float(np.cov(pv, pf, ddof=1)[0, 1]) / p_var_tot * 100,
            "剔除后组合TVaR99下降_万元": (emp_tvar99 - loo_tv99) / 1e4,
        })
    contrib_df = pd.DataFrame(contrib_rows)
    contrib_df.to_csv(OUT_05_DIR / "05_保障责任贡献分解.csv", index=False, encoding="utf-8-sig")

    # 6.4 产品设计三维权衡对比（9 套方案）
    product_plans = [
        ("基准方案", {}, "一般1万/重疾0/特药0/赔付100%/限额300万"),
        ("一般免赔0元", {"general_deductible": 0.0}, "成员4方案：一般医疗0免赔"),
        ("一般免赔5000元", {"general_deductible": 5_000.0}, "成员4方案：一般医疗5000元免赔"),
        ("一般免赔20000元", {"general_deductible": 20_000.0}, "成员4方案：一般医疗2万元免赔"),
        ("重疾免赔10000元", {"major_deductible": 10_000.0}, "成员4方案：重大疾病1万元免赔"),
        ("一般赔付80%", {"general_ratio": 0.80}, "成员4方案：一般医疗80%赔付"),
        ("一般限额10万元", {"general_limit": 100_000.0}, "成员4方案：一般医疗限额压至10万元"),
        ("推荐A: 免赔1.5万(保100%)", {"general_deductible": 15_000.0}, "一般免赔提至1.5万保持100%赔付；重疾/特药0免赔100%"),
        ("推荐B: 1.5万+90%共付", {"general_deductible": 15_000.0, "general_ratio": 0.90}, "一般免赔1.5万+赔付90%；重疾/特药0免赔100%"),
    ]
    prod_rows = []
    for pname, changes, desc in product_plans:
        res_p = res_s0 if not changes else settle_portfolios(exp_s0, replace(base_rules, **changes))
        pf_p, pm_p, po_p = res_p["port_full"], res_p["port_med"], res_p["port_oop"]
        pv99, ptv99 = var_tvar_array(pf_p, 0.99)
        oop_v99, oop_tv99 = var_tvar_with_zeros(res_p["ind_oop"], res_p["n_total_insured"], 0.99)
        prod_rows.append({
            "方案": pname, "条款说明": desc,
            "医疗补偿纯保费_元": float(pm_p.mean() / n_insured),
            "完整产品纯保费_元": float(pf_p.mean() / n_insured),
            "组合期望总赔款_万元": float(pf_p.mean() / 1e4),
            "组合VaR99_万元": pv99 / 1e4, "组合TVaR99_万元": ptv99 / 1e4,
            "组合99%风险资本_万元": (ptv99 - float(pf_p.mean())) / 1e4,
            "个人平均自付_元": float(po_p.mean() / n_insured),
            "个人VaR99自付_元": oop_v99, "个人TVaR99自付_元": oop_tv99,
        })
    prod_df = pd.DataFrame(prod_rows)
    prod_df["纯保费变化_元"] = prod_df["完整产品纯保费_元"] - prod_df.loc[0, "完整产品纯保费_元"]
    prod_df["纯保费变化_%"] = (prod_df["完整产品纯保费_元"] / prod_df.loc[0, "完整产品纯保费_元"] - 1.0) * 100
    prod_df["组合TVaR99变化_%"] = (prod_df["组合TVaR99_万元"] / prod_df.loc[0, "组合TVaR99_万元"] - 1.0) * 100
    prod_df["个人自付变化_元"] = prod_df["个人平均自付_元"] - prod_df.loc[0, "个人平均自付_元"]
    prod_df.to_csv(OUT_05_DIR / "05_产品设计权衡对比.csv", index=False, encoding="utf-8-sig")

    # 6.5 保存核心摘要 JSON 与 4 张高清图
    summary = {
        "meta": {
            "n_portfolios": n_portfolios,
            "n_insured_per_portfolio": n_insured,
            "total_insured_years": n_portfolios * n_insured,
            "multi_portfolio_seed": MULTI_PORTFOLIO_SEED,
            "baseline_single_seed": BASELINE_SIM_SEED,
            "nursing_cap_rule": "保单年度累计最多30天、最高15,000元（模块03/04/05完全统一）",
            "price_basis": "2020年价格（人民币元）",
        },
        "verification_vs_m3_m4": vinfo,
        "portfolio_normal_comparison": {
            "emp_mean_wan": pf_mean / 1e4,
            "emp_std_wan": pf_std / 1e4,
            "emp_var95_wan": emp_var95 / 1e4,
            "norm_var95_wan": norm_var95 / 1e4,
            "var95_tail_excess_pct": (emp_var95 / norm_var95 - 1.0) * 100,
            "emp_tvar95_wan": emp_tvar95 / 1e4,
            "norm_tvar95_wan": norm_tvar95 / 1e4,
            "tvar95_tail_excess_pct": (emp_tvar95 / norm_tvar95 - 1.0) * 100,
            "emp_var99_wan": emp_var99 / 1e4,
            "norm_var99_wan": norm_var99 / 1e4,
            "var99_tail_excess_pct": (emp_var99 / norm_var99 - 1.0) * 100,
            "emp_tvar99_wan": emp_tvar99 / 1e4,
            "norm_tvar99_wan": norm_tvar99 / 1e4,
            "tvar99_tail_excess_pct": (emp_tvar99 / norm_tvar99 - 1.0) * 100,
        },
        "portfolio_bootstrap_ci_wan": {
            "95": {k: v / 1e4 for k, v in boot95.items()},
            "99": {k: v / 1e4 for k, v in boot99.items()},
        },
        "extreme_claim_counts_pooled": {
            "total_insured_years": int(res_s0["n_total_insured"]),
            "gt_200k_count": int((ind_f > 200_000).sum()),
            "gt_500k_count": int((ind_f > 500_000).sum()),
            "gt_1m_count": int((ind_f > 1_000_000).sum()),
            "gt_3m_count": int((ind_f > 3_000_000).sum()),
            "max_single_insured_full": float(ind_f.max()),
            "max_single_claim_cost": float(exp_s0["claim_cost"].max()),
        },
    }
    (OUT_05_DIR / "05_尾部风险核心摘要.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    _plot_fig1(pf, conv_df, FIGURES_DIR / "05_图1_组合总赔款分布与尾部收敛.png")
    _plot_fig2(stress_df, FIGURES_DIR / "05_图2_压力测试核心指标对比.png")
    _plot_fig3(contrib_df, FIGURES_DIR / "05_图3_保障责任均值与尾部贡献分解.png")
    _plot_fig4(prod_df, FIGURES_DIR / "05_图4_产品方案三维权衡对比.png")

    print(
        f"[05 尾部风险与产品设计完成] 耗时 {time.time() - t0:.1f}s | "
        f"2,000万人年均值 {pf_mean / n_insured:.2f} 元 | "
        f"组合99%TVaR {emp_tvar99 / 1e4:.2f} 万 | "
        f"与模块03逐人最大误差 {vinfo['max_abs_diff_full']:.2e}"
    )
    return summary


if __name__ == "__main__":
    run_tail_risk_module()
