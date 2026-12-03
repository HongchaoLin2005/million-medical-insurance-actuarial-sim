"""
===============================================================================
模块 03：年度医疗经历模拟与三方费用结算 (s03_simulation_settlement.py)
===============================================================================
对应原分工：成员 3（年度医疗经历模拟与三方费用结算）

核心职责：
  1. 从模块 02 产出的 model_params.json 自动加载疾病组共现比例、细病种分布、
     频率抽样器 (sample_positive_count) 与费用抽样器 (sample_cost)。
  2. 模拟 10,000 名 30-60 岁投保人的年度医疗经历（seed=20261130，出险率情景 20%），
     严格保留全部未出险投保人的零记录。
  3. 按保单年度时间先后逐笔执行「基本医保 -> 商业保险互斥责任 -> 个人自付」三方结算，
     确保费用补偿型责任严格满足守恒式：医疗总费用 = 医保支付 + 商业医疗赔款 + 个人自付。
  4. 【口径统一修正】重疾护工定额给付改为按「保单年度累计最多 30 天、最高 15,000 元封顶」，
     消除原成员 3 仅按单次住院截断导致的超付（由 301.60 万修正为 253.55 万），
     与成员 4、成员 5 实现 0.00 元误差彻底对齐。
  5. 运行典型赔付场景测试（A-G）与费用守恒/限额越界全项核验。

输入依赖：outputs/02_models/model_params.json + s02 抽样函数
输出文件（outputs/03_simulation/）：
  - 投保人主表.csv              （10,000 人基础画像与年度汇总）
  - 逐次医疗与结算明细.csv       （2,662 笔就诊逐笔三方分摊明细）
  - 个人年度汇总.csv            （10,000 人完整年度财务汇总，含零赔案）
  - 典型赔付测试.csv            （7 类典型合同规则手工可核对测试）
  - 费用守恒检验结果.csv         （守恒误差与各类限额超限核查）
  - 模拟结果摘要.json           （基准汇总指标，统一含纯医疗与完整产品口径）
===============================================================================
"""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import (
    DRUG_SHARE_BETA,
    HOSPITAL_DAYS_PARAM,
    INPATIENT_PROB,
    INSIDE_SHARE_BETA,
    MODEL_PARAMS_JSON,
    OUT_03_DIR,
    SPECIFIC_DRUG_THRESHOLD,
    SettlementRules,
    SimulationParameters,
    ensure_directories,
)
from src.s02_frequency_model import sample_positive_count
from src.s02_severity_model import sample_cost


FLOAT_TOL = 1e-6


# =============================================================================
# 第 1 块：从模块 02 统一参数文件加载疾病组共现组合与细分病种频数
# =============================================================================
def _load_empirical_structures(params_path: Path = MODEL_PARAMS_JSON) -> tuple[tuple, dict[str, dict[str, int]]]:
    """读取 02 模型产出的疾病组共现组合（按频数降序）和 20 类细病种频数。"""
    data = json.loads(params_path.read_text(encoding="utf-8"))
    group_combos = tuple(
        (tuple(item["groups"]), int(item["count"]))
        for item in data["group_combinations"]
    )
    disease_counts = {
        grp: {label: int(cnt) for label, cnt in mapping.items()}
        for grp, mapping in data["disease_counts"].items()
    }
    return group_combos, disease_counts


# =============================================================================
# 第 2 块：前向随机抽样工具（严格保持与原成员 3 一致的随机数消耗顺序）
# =============================================================================
def _choice_with_counts(rng: np.random.Generator, values: tuple, counts: tuple[int, ...]):
    probs = np.asarray(counts, dtype=float)
    probs /= probs.sum()
    return rng.choice(values, p=probs)


def _sample_group_set(rng: np.random.Generator, group_combos: tuple) -> tuple[str, ...]:
    combos = tuple(item[0] for item in group_combos)
    counts = tuple(item[1] for item in group_combos)
    probs = np.asarray(counts, dtype=float)
    probs /= probs.sum()
    idx = int(rng.choice(len(combos), p=probs))
    return tuple(combos[idx])


def _sample_disease_code(rng: np.random.Generator, group: str, disease_counts: dict) -> str:
    labels = tuple(disease_counts[group])
    counts = tuple(disease_counts[group].values())
    return str(_choice_with_counts(rng, labels, counts))


def _sample_service_and_days(rng: np.random.Generator, group: str) -> tuple[str, int]:
    """抽取就诊类型（门诊治疗 / 住院）及住院天数（截断至 1-90 天）。"""
    if rng.random() >= INPATIENT_PROB[group]:
        return "门诊治疗", 0
    mean_days, sigma = HOSPITAL_DAYS_PARAM[group]
    mu = np.log(mean_days) - 0.5 * sigma**2
    days = int(np.clip(np.rint(rng.lognormal(mu, sigma)), 1, 90))
    return "住院", days


def _sample_inside_share(rng: np.random.Generator, group: str) -> float:
    alpha, beta = INSIDE_SHARE_BETA[group]
    return float(rng.beta(alpha, beta))


def _sample_drug_share(rng: np.random.Generator, group: str) -> float:
    alpha, beta = DRUG_SHARE_BETA[group]
    return float(rng.beta(alpha, beta))


def _date_from_fraction(year: int, fraction: float) -> str:
    start = np.datetime64(f"{year}-01-01")
    end = np.datetime64(f"{year}-12-31")
    days = int((end - start).astype(int)) + 1
    offset = min(max(int(fraction * days), 0), days - 1)
    return str(start + np.timedelta64(offset, "D"))


# =============================================================================
# 第 3 块：年度医疗经历生成器 simulate_experience()
# =============================================================================
def simulate_experience(
    params: SimulationParameters | None = None,
    positive_count_sampler=sample_positive_count,
    cost_sampler=sample_cost,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    生成 N 名投保人的基础主表 (master) 与逐笔医疗经历明细 (experience)。
    注意：未出险投保人完整保留在 master 中，赔案件数为 0；
    随机数生成顺序与原成员 3 保持 100% 一致，确保基准 2,662 笔赔案逐笔复现。
    """
    params = params or SimulationParameters()
    group_combos, disease_counts = _load_empirical_structures()
    rng = np.random.default_rng(params.seed)

    # 3.1 生成全体投保人人口学与社保属性、年度是否出险标记
    insured_id = np.arange(1, params.n_insured + 1)
    sex = rng.choice(("男", "女"), size=params.n_insured, p=(0.5, 0.5))
    age = rng.integers(params.age_min, params.age_max + 1, size=params.n_insured)
    social_insured = rng.random(params.n_insured) < params.social_insured_rate
    any_claim = rng.random(params.n_insured) < params.p_any_claim

    master = pd.DataFrame({
        "投保人ID": insured_id,
        "年度": params.scenario_year,
        "性别": sex,
        "年龄": age,
        "社保类型": np.where(social_insured, "Y", "N"),
        "是否出险": any_claim,
        "疾病组组合": "无",
        "赔案件数": 0,
    })

    # 3.2 对每个出险投保人生成：疾病组组合 -> 各组正次数 -> 逐笔疾病/费用/就医/目录结构/日期
    records: list[dict] = []
    claim_id = 0
    positive_ids = insured_id[any_claim]
    for person_id in positive_ids:
        idx = int(person_id) - 1
        p_sex = str(sex[idx])
        p_age = int(age[idx])
        p_soc = "Y" if social_insured[idx] else "N"

        groups = _sample_group_set(rng, group_combos)
        master.at[idx, "疾病组组合"] = "、".join(groups)

        for group in groups:
            positive_count = int(positive_count_sampler(group, 1, rng)[0])
            for _ in range(positive_count):
                claim_id += 1
                disease_code = _sample_disease_code(rng, group, disease_counts)
                total_cost = float(max(cost_sampler(disease_code, 1, rng)[0], 0.0))
                service_type, hospital_days = _sample_service_and_days(rng, group)
                inside_share = _sample_inside_share(rng, group)
                inside_cost = total_cost * inside_share
                outside_cost = total_cost - inside_cost
                drug_share = _sample_drug_share(rng, group)
                drug_cost = total_cost * drug_share
                claim_date = _date_from_fraction(params.scenario_year, rng.random())

                records.append({
                    "投保人ID": int(person_id),
                    "赔案序号": claim_id,
                    "出险日期": claim_date,
                    "年度": params.scenario_year,
                    "性别": p_sex,
                    "年龄": p_age,
                    "社保类型": p_soc,
                    "疾病组": group,
                    "疾病大类": disease_code,
                    "就诊类型": service_type,
                    "住院时长_天": hospital_days,
                    "医院等级": "二级及以上公立医院普通部",
                    "医疗总费用": total_cost,
                    "医保目录内费用": inside_cost,
                    "医保目录外费用": outside_cost,
                    "总费用_各种药品费": drug_cost,
                })

    experience = pd.DataFrame(records)
    if experience.empty:
        raise RuntimeError("模拟未产生任何赔案，请检查 p_any_claim 或抽样参数")

    # 按时间先后稳定排序，用于后续年度免赔额与年度限额的逐笔累计扣减
    experience = experience.sort_values(
        ["投保人ID", "出险日期", "赔案序号"], kind="stable"
    ).reset_index(drop=True)

    claim_counts = experience.groupby("投保人ID").size()
    master["赔案件数"] = master["投保人ID"].map(claim_counts).fillna(0).astype(int)
    return master, experience


# =============================================================================
# 第 4 块：三方费用结算引擎 settle_claims()（含重疾护工年度累计封顶修正）
# =============================================================================
def _prepare_experience(experience: pd.DataFrame) -> pd.DataFrame:
    required = {
        "投保人ID", "赔案序号", "出险日期", "年度", "社保类型",
        "疾病组", "疾病大类", "就诊类型", "住院时长_天",
        "医疗总费用", "医保目录内费用", "医保目录外费用", "总费用_各种药品费",
    }
    missing = sorted(required.difference(experience.columns))
    if missing:
        raise ValueError(f"医疗经历缺少必要字段：{missing}")
    data = experience.copy()
    for col in ("住院时长_天", "医疗总费用", "医保目录内费用", "医保目录外费用", "总费用_各种药品费"):
        data[col] = pd.to_numeric(data[col], errors="coerce").fillna(0.0)
    data["出险日期"] = pd.to_datetime(data["出险日期"])
    return data.sort_values(["投保人ID", "年度", "出险日期", "赔案序号"], kind="stable").reset_index(drop=True)


def settle_claims(
    experience: pd.DataFrame,
    rules: SettlementRules | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """
    按给定合同条款逐笔结算医保支付、商业医疗赔款、定额给付（重疾护工）与个人自付。

    关键精算规则：
      1) 医保结算：仅对目录内超起付线费用按 80% 报销，受年度 50 万元封顶。
      2) 责任互斥：恶性肿瘤且药费占比>=35% 按药费比例拆入特定药品，其余归重疾医疗；非恶性肿瘤归一般医疗。
      3) 年度累计免赔与限额：跨多次就诊同一年度免赔额只累计扣一次，赔款受分项限额与 600 万共享限额双重约束。
      4) 重疾护工年度封顶（与成员 4/5 统一）：按保单年度累计追踪已给付天数与金额，封顶 30 天 / 15,000 元。
    """
    rules = rules or SettlementRules()
    data = _prepare_experience(experience)

    # 个人保单年度累计账户（key = (投保人ID, 年度)）
    basic_cap_used: dict[tuple[int, int], float] = {}
    general_ded_used: dict[tuple[int, int], float] = {}
    major_ded_used: dict[tuple[int, int], float] = {}
    drug_ded_used: dict[tuple[int, int], float] = {}
    resp_paid_used: dict[tuple[int, int, str], float] = {}
    shared_paid_used: dict[tuple[int, int], float] = {}
    nursing_days_used: dict[tuple[int, int], float] = {}   # 【修正】年度累计护工天数账户
    nursing_paid_used: dict[tuple[int, int], float] = {}   # 【修正】年度累计护工金额账户
    allowance_days_used: dict[tuple[int, int], float] = {}

    records: list[dict] = []
    for _, row in data.iterrows():
        pid = int(row["投保人ID"])
        year = int(row["年度"])
        period = (pid, year)
        total = float(row["医疗总费用"])
        social_y = str(row["社保类型"]) == "Y"

        # 步骤 A：基本医保支付（受目录内费用和年度 50 万封顶约束）
        if social_y:
            basic_before = basic_cap_used.get(period, 0.0)
            basic_cand = max(rules.basic_ratio * (float(row["医保目录内费用"]) - rules.basic_deductible), 0.0)
            basic = min(basic_cand, max(rules.basic_cap - basic_before, 0.0), total)
            basic_cap_used[period] = basic_before + basic
        else:
            basic = 0.0

        remaining = max(total - basic, 0.0)
        hospital_days = max(float(row["住院时长_天"]), 0.0)
        drug_cost = min(max(float(row["总费用_各种药品费"]), 0.0), total)
        drug_share = drug_cost / total if total > 0 else 0.0
        sanction = 1.0 if social_y else rules.no_social_factor

        # 步骤 B：商业保险互斥责任划分（同一笔费用绝不重复补偿）
        is_major = str(row["疾病组"]) == "恶性肿瘤"
        is_specific_drug = is_major and drug_share >= SPECIFIC_DRUG_THRESHOLD
        if is_major:
            drug_elig = remaining * drug_share if is_specific_drug else 0.0
            major_elig = remaining - drug_elig
            general_elig = 0.0
        else:
            general_elig, major_elig, drug_elig = remaining, 0.0, 0.0

        # 步骤 C：年度累计免赔额逐笔抵扣
        gen_before = general_ded_used.get(period, 0.0)
        gen_ded = min(general_elig, max(rules.general_deductible - gen_before, 0.0))
        general_ded_used[period] = gen_before + gen_ded

        maj_before = major_ded_used.get(period, 0.0)
        maj_ded = min(major_elig, max(rules.major_deductible - maj_before, 0.0))
        major_ded_used[period] = maj_before + maj_ded

        drg_before = drug_ded_used.get(period, 0.0)
        drg_ded = min(drug_elig, max(rules.drug_deductible - drg_before, 0.0))
        drug_ded_used[period] = drg_before + drg_ded

        # 步骤 D：赔付比例 + 未医保罚则 + 按（重大疾病 -> 特定药品 -> 一般医疗）受分项与共享限额约束
        candidates = {
            "一般医疗": max(general_elig - gen_ded, 0.0) * rules.general_ratio * sanction,
            "重大疾病": max(major_elig - maj_ded, 0.0) * rules.major_ratio * sanction,
            "特定药品": max(drug_elig - drg_ded, 0.0) * rules.drug_ratio * sanction,
        }
        caps = {
            "一般医疗": rules.general_limit,
            "重大疾病": rules.major_limit,
            "特定药品": rules.drug_limit,
        }
        paid_by_resp = {k: 0.0 for k in caps}
        shared_rem = max(rules.shared_limit - shared_paid_used.get(period, 0.0), 0.0)
        for resp in ("重大疾病", "特定药品", "一般医疗"):
            rkey = (pid, year, resp)
            used = resp_paid_used.get(rkey, 0.0)
            cap_rem = max(caps[resp] - used, 0.0)
            paid = min(candidates[resp], cap_rem, shared_rem)
            paid_by_resp[resp] = paid
            resp_paid_used[rkey] = used + paid
            shared_rem -= paid
            shared_paid_used[period] = shared_paid_used.get(period, 0.0) + paid

        commercial_med = sum(paid_by_resp.values())

        # 步骤 E：【统一修正】重疾护工定额给付——严格按保单年度累计最多 30 天、最高 15,000 元封顶
        nursing = 0.0
        if is_major and str(row["就诊类型"]) == "住院" and hospital_days > 0:
            used_n_days = nursing_days_used.get(period, 0.0)
            used_n_paid = nursing_paid_used.get(period, 0.0)
            elig_n_days = min(hospital_days, max(rules.nursing_max_days - used_n_days, 0.0))
            nursing = min(
                elig_n_days * rules.nursing_daily,
                max(rules.nursing_limit - used_n_paid, 0.0),
            )
            nursing_days_used[period] = used_n_days + elig_n_days
            nursing_paid_used[period] = used_n_paid + nursing

        # 步骤 F：可选住院津贴（基准关闭）
        optional_allowance = 0.0
        if (
            rules.optional_allowance_enabled
            and str(row["就诊类型"]) == "住院"
            and hospital_days > rules.allowance_wait_days
        ):
            used_a_days = allowance_days_used.get(period, 0.0)
            elig_a_days = min(
                hospital_days - rules.allowance_wait_days,
                rules.allowance_max_days,
                max(rules.allowance_annual_days - used_a_days, 0.0),
            )
            optional_allowance = min(max(elig_a_days, 0.0) * rules.allowance_daily, rules.allowance_limit)
            allowance_days_used[period] = used_a_days + max(elig_a_days, 0.0)

        # 步骤 G：个人最终自付（严格满足费用补偿守恒式）
        oop = max(total - basic - commercial_med, 0.0)
        residual = total - basic - commercial_med - oop
        resp_label = "特定药品+重大疾病" if (is_major and is_specific_drug) else ("重大疾病" if is_major else "一般医疗")

        row_dict = row.to_dict()
        row_dict["出险日期"] = row["出险日期"].strftime("%Y-%m-%d")
        records.append({
            **row_dict,
            "医保支付": basic,
            "医保后剩余": remaining,
            "责任类别": resp_label,
            "一般医疗合格费用": general_elig,
            "重大疾病合格费用": major_elig,
            "特定药品合格费用": drug_elig,
            "一般医疗免赔扣除": gen_ded,
            "重大疾病免赔扣除": maj_ded,
            "特定药品免赔扣除": drg_ded,
            "一般医疗赔款": paid_by_resp["一般医疗"],
            "重大疾病赔款": paid_by_resp["重大疾病"],
            "特定药品赔款": paid_by_resp["特定药品"],
            "商业医疗赔款": commercial_med,
            "重疾护工给付": nursing,
            "可选住院津贴": optional_allowance,
            "定额给付合计": nursing + optional_allowance,
            "个人自付": oop,
            "守恒残差": residual,
        })

    detail = pd.DataFrame(records)

    # 汇总有赔案保单年度
    annual = (
        detail.groupby(["投保人ID", "年度"], as_index=False)
        .agg(
            赔案件数=("赔案序号", "size"),
            医疗总费用=("医疗总费用", "sum"),
            医保目录内费用=("医保目录内费用", "sum"),
            医保目录外费用=("医保目录外费用", "sum"),
            医保支付=("医保支付", "sum"),
            商保医疗赔款=("商业医疗赔款", "sum"),
            个人自付=("个人自付", "sum"),
            定额给付=("定额给付合计", "sum"),
        )
        .reset_index(drop=True)
    )
    annual["商保完整赔款"] = annual["商保医疗赔款"] + annual["定额给付"]
    annual["守恒残差"] = annual["医疗总费用"] - annual["医保支付"] - annual["商保医疗赔款"] - annual["个人自付"]

    # 核查各项守恒与限额约束
    total_cost = float(detail["医疗总费用"].sum())
    total_basic = float(detail["医保支付"].sum())
    total_comm_med = float(detail["商业医疗赔款"].sum())
    total_oop = float(detail["个人自付"].sum())
    total_fixed = float(detail["定额给付合计"].sum())
    total_nursing = float(detail["重疾护工给付"].sum())

    py_check = detail.groupby(["投保人ID", "年度"], as_index=False).agg(
        年度一般免赔扣除=("一般医疗免赔扣除", "sum"),
        年度医保支付=("医保支付", "sum"),
        年度商保赔款=("商业医疗赔款", "sum"),
        年度护工给付=("重疾护工给付", "sum"),
    )
    range_res = detail["医保目录内费用"] + detail["医保目录外费用"] - detail["医疗总费用"]
    resp_sum = detail["一般医疗赔款"] + detail["重大疾病赔款"] + detail["特定药品赔款"]

    summary = {
        "claims": int(len(detail)),
        "insured_with_claims": int(detail["投保人ID"].nunique()),
        "total_medical_cost": total_cost,
        "basic_paid": total_basic,
        "commercial_medical_paid": total_comm_med,
        "personal_out_of_pocket": total_oop,
        "fixed_benefit": total_fixed,
        "nursing_benefit": total_nursing,
        "optional_allowance": float(detail["可选住院津贴"].sum()),
        "full_commercial_paid": total_comm_med + total_fixed,
        "shares": {
            "医保": total_basic / total_cost if total_cost else 0.0,
            "商保": total_comm_med / total_cost if total_cost else 0.0,
            "个人": total_oop / total_cost if total_cost else 0.0,
        },
        "conservation_total_residual": float(detail["守恒残差"].sum()),
        "conservation_max_abs_residual": float(detail["守恒残差"].abs().max()),
        "range_split_max_abs_residual": float(range_res.abs().max()),
        "responsibility_allocation_max_abs_residual": float((resp_sum - detail["商业医疗赔款"]).abs().max()),
        "deductible_overrun_count": int((py_check["年度一般免赔扣除"] > rules.general_deductible + 1e-8).sum()),
        "basic_cap_overrun_count": int((py_check["年度医保支付"] > rules.basic_cap + 1e-8).sum()),
        "shared_limit_overrun_count": int((py_check["年度商保赔款"] > rules.shared_limit + 1e-8).sum()),
        "nursing_cap_overrun_count": int((py_check["年度护工给付"] > rules.nursing_limit + 1e-8).sum()),
        "negative_personal_out_of_pocket_count": int((detail["个人自付"] < -1e-8).sum()),
        "claims_with_general_deduction": int((detail["一般医疗免赔扣除"] > 0).sum()),
        "policy_years_reaching_general_deductible": int((py_check["年度一般免赔扣除"] >= rules.general_deductible - 1e-9).sum()),
        "responsibility_paid": {
            "重大疾病": float(detail["重大疾病赔款"].sum()),
            "特定药品": float(detail["特定药品赔款"].sum()),
            "一般医疗": float(detail["一般医疗赔款"].sum()),
        },
        "rules": asdict(rules),
    }
    return detail, annual, summary


# =============================================================================
# 第 5 块：全量合并输出、典型赔付场景测试（A-G）与守恒检验表
# =============================================================================
def _build_master_and_annual(master: pd.DataFrame, annual_claimants: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    m_cols = ["投保人ID", "年度", "赔案件数", "医疗总费用", "医保支付", "商保医疗赔款", "个人自付", "定额给付", "商保完整赔款"]
    master_out = master.merge(annual_claimants[m_cols], on=["投保人ID", "年度"], how="left", suffixes=("", "_年度"))
    for col in ("赔案件数_年度", "医疗总费用", "医保支付", "商保医疗赔款", "个人自付", "定额给付", "商保完整赔款"):
        master_out[col] = master_out[col].fillna(0.0)
    master_out["赔案件数"] = master_out["赔案件数_年度"].astype(int)
    master_out = master_out.drop(columns=["赔案件数_年度"])

    annual_out = master[["投保人ID", "年度", "是否出险", "疾病组组合"]].merge(
        annual_claimants, on=["投保人ID", "年度"], how="left"
    )
    for col in ("赔案件数", "医疗总费用", "医保目录内费用", "医保目录外费用", "医保支付", "商保医疗赔款", "个人自付", "定额给付", "商保完整赔款", "守恒残差"):
        annual_out[col] = annual_out[col].fillna(0.0)
    annual_out["赔案件数"] = annual_out["赔案件数"].astype(int)
    return master_out, annual_out


def build_typical_cases(rules: SettlementRules | None = None) -> pd.DataFrame:
    """构造 7 类手工可核对的典型赔付测试（含新增 G 场景：验证同年度多次重疾住院护工封顶）。"""
    rules = rules or SettlementRules()
    base = {
        "年度": 2026, "社保类型": "Y", "疾病组": "普通疾病", "疾病大类": "呼吸系统疾病",
        "就诊类型": "住院", "住院时长_天": 7, "医保目录内费用": 0.0, "医保目录外费用": 0.0,
    }
    rows = []
    # A：年度 3 次一般住院，累计 1 万免赔额（第 1 次扣 7200，第 2 次补扣 2800，第 3 次不扣）
    for idx, (dt, total, basic) in enumerate([("2026-01-10", 20_000.0, 12_800.0), ("2026-04-12", 50_000.0, 32_000.0), ("2026-08-20", 10_000.0, 6_400.0)], 1):
        rows.append({**base, "投保人ID": 900_001, "赔案序号": idx, "出险日期": dt, "医疗总费用": total, "医保目录内费用": basic / 0.8, "医保目录外费用": total - basic / 0.8, "总费用_各种药品费": total * 0.20})

    rows.extend([
        # B：重大疾病 0 免赔
        {**base, "投保人ID": 900_002, "赔案序号": 1, "出险日期": "2026-03-08", "疾病组": "恶性肿瘤", "疾病大类": "恶性肿瘤-乳腺", "住院时长_天": 18, "医疗总费用": 120_000.0, "医保目录内费用": 100_000.0, "医保目录外费用": 20_000.0, "总费用_各种药品费": 30_000.0},
        # C：无社保按 60% 赔付
        {**base, "投保人ID": 900_003, "赔案序号": 1, "出险日期": "2026-02-15", "社保类型": "N", "住院时长_天": 7, "医疗总费用": 30_000.0, "医保目录内费用": 24_000.0, "医保目录外费用": 6_000.0, "总费用_各种药品费": 6_000.0},
        # D：恶性肿瘤门诊特定药品（0 免赔）
        {**base, "投保人ID": 900_004, "赔案序号": 1, "出险日期": "2026-05-09", "疾病组": "恶性肿瘤", "疾病大类": "恶性肿瘤-其他部位", "就诊类型": "门诊治疗", "住院时长_天": 0, "医疗总费用": 40_000.0, "医保目录内费用": 12_500.0, "医保目录外费用": 27_500.0, "总费用_各种药品费": 40_000.0},
        # E：单次重疾住院 40 天，护工封顶 30 天 = 15,000 元
        {**base, "投保人ID": 900_005, "赔案序号": 1, "出险日期": "2026-06-11", "疾病组": "恶性肿瘤", "疾病大类": "恶性肿瘤-乳腺", "住院时长_天": 40, "医疗总费用": 100_000.0, "医保目录内费用": 87_500.0, "医保目录外费用": 12_500.0, "总费用_各种药品费": 25_000.0},
        # F：恶性肿瘤且药费占比 75%（>=35%），重疾与特定药品互斥拆分
        {**base, "投保人ID": 900_006, "赔案序号": 1, "出险日期": "2026-07-07", "疾病组": "恶性肿瘤", "疾病大类": "恶性肿瘤-乳腺", "住院时长_天": 10, "医疗总费用": 80_000.0, "医保目录内费用": 62_500.0, "医保目录外费用": 17_500.0, "总费用_各种药品费": 60_000.0},
        # G：同年度两次重疾住院各 20 天 -> 合计 40 天，按年封顶第 1 次 10,000 元、第 2 次 5,000 元（总计 15,000 元）
        {**base, "投保人ID": 900_007, "赔案序号": 1, "出险日期": "2026-03-01", "疾病组": "恶性肿瘤", "疾病大类": "恶性肿瘤-消化系统", "住院时长_天": 20, "医疗总费用": 60_000.0, "医保目录内费用": 50_000.0, "医保目录外费用": 10_000.0, "总费用_各种药品费": 12_000.0},
        {**base, "投保人ID": 900_007, "赔案序号": 2, "出险日期": "2026-09-01", "疾病组": "恶性肿瘤", "疾病大类": "恶性肿瘤-消化系统", "住院时长_天": 20, "医疗总费用": 60_000.0, "医保目录内费用": 50_000.0, "医保目录外费用": 10_000.0, "总费用_各种药品费": 12_000.0},
    ])
    detail, _, _ = settle_claims(pd.DataFrame(rows), rules)
    case_names = {
        900_001: "A 三次一般住院",
        900_002: "B 重大疾病",
        900_003: "C 未医保结算",
        900_004: "D 特定药品",
        900_005: "E 单次重疾护工封顶",
        900_006: "F 责任交叉互斥",
        900_007: "G 多次重疾住院年度护工封顶",
    }
    detail["测试场景"] = detail["投保人ID"].map(case_names)
    return detail


def build_conservation_table(master: pd.DataFrame, detail: pd.DataFrame, annual: pd.DataFrame, summary: dict) -> pd.DataFrame:
    items = [
        ("投保人数", len(master), "统计"),
        ("出险投保人数", int(master["是否出险"].sum()), "统计"),
        ("零赔案投保人数", int((~master["是否出险"]).sum()), "统计"),
        ("赔案数量", len(detail), "统计"),
        ("年度汇总行数", len(annual), "统计"),
        ("医疗总费用", summary["total_medical_cost"], "金额（元）"),
        ("基本医保支付", summary["basic_paid"], "金额（元）"),
        ("商业医疗赔款", summary["commercial_medical_paid"], "金额（元）"),
        ("个人自付", summary["personal_out_of_pocket"], "金额（元）"),
        ("三方费用合计", summary["basic_paid"] + summary["commercial_medical_paid"] + summary["personal_out_of_pocket"], "金额（元）"),
        ("三方合计减医疗总费用", summary["basic_paid"] + summary["commercial_medical_paid"] + summary["personal_out_of_pocket"] - summary["total_medical_cost"], "check_tol"),
        ("逐笔守恒残差合计", summary["conservation_total_residual"], "check_tol"),
        ("逐笔最大绝对残差", summary["conservation_max_abs_residual"], "check_tol"),
        ("目录内加目录外减总费用最大绝对误差", summary["range_split_max_abs_residual"], "check_tol"),
        ("三类责任赔款减商业医疗赔款最大绝对误差", summary["responsibility_allocation_max_abs_residual"], "check_tol"),
        ("一般医疗免赔额超扣保单年度数", summary["deductible_overrun_count"], "check_zero"),
        ("医保支付超年度上限保单年度数", summary["basic_cap_overrun_count"], "check_zero"),
        ("共享限额超限保单年度数", summary["shared_limit_overrun_count"], "check_zero"),
        ("重疾护工超年度限额保单年度数", summary["nursing_cap_overrun_count"], "check_zero"),
        ("个人自付为负的赔案数", summary["negative_personal_out_of_pocket_count"], "check_zero"),
        ("定额给付合计（重疾护工年度封顶）", summary["fixed_benefit"], "单列，不进入医疗费用守恒式"),
        ("商保完整给付合计（医疗+定额）", summary["full_commercial_paid"], "金额（元）"),
    ]
    rows = []
    for name, val, kind in items:
        if kind == "check_tol":
            verdict = "通过" if abs(val) < FLOAT_TOL else "未通过"
        elif kind == "check_zero":
            verdict = "通过" if val == 0 else "未通过"
        else:
            verdict = kind
        rows.append({"检验项目": name, "结果": val, "判定": verdict})
    return pd.DataFrame(rows)


# =============================================================================
# 第 6 块：对外主入口 run_baseline() 与文件导出 run_simulation_module()
# =============================================================================
def run_baseline(
    simulation: SimulationParameters | None = None,
    settlement: SettlementRules | None = None,
):
    """独立可调用的全套模拟+结算函数（供模块 04 重复模拟与模块 05 核验直接调用）。"""
    simulation = simulation or SimulationParameters()
    settlement = settlement or SettlementRules()
    master, experience = simulate_experience(simulation)
    detail, annual_claimants, summary = settle_claims(experience, settlement)
    master_out, annual_out = _build_master_and_annual(master, annual_claimants)
    typical = build_typical_cases(settlement)
    conservation = build_conservation_table(master_out, detail, annual_out, summary)

    n = len(master_out)
    summary["simulation"] = asdict(simulation)
    summary["claim_frequency"] = len(detail) / n
    summary["claim_event_rate"] = float(master_out["是否出险"].mean())
    summary["zero_claim_insureds"] = int((~master_out["是否出险"]).sum())
    summary["mean_medical_cost_per_insured"] = summary["total_medical_cost"] / n
    summary["mean_commercial_paid_per_insured"] = summary["commercial_medical_paid"] / n
    summary["mean_full_paid_per_insured"] = summary["full_commercial_paid"] / n
    return master_out, detail, annual_out, typical, conservation, summary


def run_simulation_module() -> dict:
    """运行基准 10,000 人年度模拟与三方结算，保存全部 03 阶段标准交付物。"""
    ensure_directories()
    master, detail, annual, typical, conservation, summary = run_baseline()

    master.to_csv(OUT_03_DIR / "投保人主表.csv", index=False, encoding="utf-8-sig")
    detail.to_csv(OUT_03_DIR / "逐次医疗与结算明细.csv", index=False, encoding="utf-8-sig")
    annual.to_csv(OUT_03_DIR / "个人年度汇总.csv", index=False, encoding="utf-8-sig")
    typical.to_csv(OUT_03_DIR / "典型赔付测试.csv", index=False, encoding="utf-8-sig")
    conservation.to_csv(OUT_03_DIR / "费用守恒检验结果.csv", index=False, encoding="utf-8-sig")
    (OUT_03_DIR / "模拟结果摘要.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=float),
        encoding="utf-8",
    )

    print(
        f"[03 模拟结算完成] 10,000 人 | 出险 {summary['insured_with_claims']:,} 人 / {summary['claims']:,} 笔 | "
        f"纯医疗 {summary['mean_commercial_paid_per_insured']:.2f} 元 | "
        f"护工(年封顶) {summary['nursing_benefit']:,.0f} 元 | "
        f"完整纯保费 {summary['mean_full_paid_per_insured']:.2f} 元"
    )
    return summary


if __name__ == "__main__":
    run_simulation_module()
