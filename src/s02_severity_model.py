"""
===============================================================================
模块 02-2：三类疾病单笔医疗费用分布建模、抽样与模型汇总输出 (s02_severity_model.py)
===============================================================================
对应原分工：成员 2（医疗费用分布建模）

核心职责：
  1. 直接读取模块 01 清洗后的「费用建模样本」（18,170 笔，2020 年通胀调整价格口径）。
  2. 按保单层级 80%/20% 划分拟合集与留出集（seed=20261128），在拟合集内做 5 折交叉验证，
     比较 7 类正连续分布：指数、Gamma、Weibull、对数正态、对数逻辑斯蒂、Burr XII、逆高斯。
  3. 选定三组最优分布（均为 Burr XII）并用全样本重估参数。
  4. 合并模块 02-1 频率结果，统一导出：
       - outputs/02_models/model_params.json        （供模块 03/05 直接读取）
       - outputs/02_models/02_模型参数与验证汇总.csv （精简清晰的模型总览表）
       - figures/02_频率与费用拟合诊断图.png          （合并高清拟合诊断图）
  5. 暴露标准抽样函数 sample_cost() 供模块 03/05 调用。

输入文件：outputs/01_clean/医疗赔款案例数据_独立清洗后.xlsx（费用建模样本）
输出接口：fit_severity_models() / run_modeling() / sample_cost()
===============================================================================
"""

from __future__ import annotations

import hashlib
import json
from numbers import Integral
from pathlib import Path
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
from openpyxl import load_workbook
from scipy import optimize, stats

from src.config import (
    CLEAN_EXCEL_FILE,
    DISEASE_GROUPS,
    DISEASE_TO_GROUP,
    FIGURES_DIR,
    GROUP_ORDER,
    MODEL_PARAMS_JSON,
    MODEL_SPLIT_SEED,
    OUT_02_DIR,
    ensure_directories,
)
from src.s02_frequency_model import fit_frequency_models, reset_frequency_cache


# =============================================================================
# 第 1 块：候选分布族与建模常量
# =============================================================================
FAMILIES = {
    "expon": ("指数", ("scale",)),
    "gamma": ("Gamma", ("a", "scale")),
    "weibull_min": ("Weibull", ("c", "scale")),
    "lognorm": ("对数正态", ("s", "scale")),
    "fisk": ("对数逻辑斯蒂", ("c", "scale")),
    "burr12": ("Burr XII", ("c", "d", "scale")),
    "invgauss": ("逆高斯", ("mu", "scale")),
}
N_FOLDS = 5
HOLDOUT_SHARE = 0.20
UNIT = 10_000.0
THRESHOLD_100K = 100_000.0
SHEET_SEV = "费用建模样本"
AMOUNT_COL = "单次通胀调整医疗费用"

_CACHED_COST_PARAMS: dict | None = None


# =============================================================================
# 第 2 块：从清洗工作簿读取单笔医疗费用样本
# =============================================================================
def load_severity_claims(excel_path: Path = CLEAN_EXCEL_FILE) -> list[tuple]:
    """读取 18,170 笔单次通胀调整医疗费用，并校验主键唯一性与正金额有效性。"""
    workbook = load_workbook(excel_path, read_only=True, data_only=True)
    claims = []
    seen = set()
    try:
        rows = iter(workbook[SHEET_SEV].values)
        header = next(rows)
        names = ("保单序号", "赔案序号", "标准出险年月", "疾病大类", AMOUNT_COL)
        pos = [header.index(name) for name in names]
        for line, row in enumerate(rows, 2):
            policy, claim, month, label, cost = (row[p] for p in pos)
            if policy in (None, "") or claim in (None, "") or claim in seen:
                raise ValueError(f"第 {line} 行保单或赔案标识缺失或重复")
            if label not in DISEASE_TO_GROUP:
                raise ValueError(f"第 {line} 行疾病标签未建立映射：{label}")
            if isinstance(cost, bool) or not isinstance(cost, (int, float)) or not np.isfinite(cost) or cost <= 0:
                raise ValueError(f"第 {line} 行缺少有效正费用")
            if not isinstance(month, str) or len(month) != 7:
                raise ValueError(f"第 {line} 行缺少标准出险年月")
            claims.append((str(policy), claim, month, label, float(cost)))
            seen.add(claim)
    finally:
        workbook.close()
    return claims


def _split_policies(claims: list[tuple]) -> tuple[set, dict]:
    """按保单序号做 80/20 留出与 5 折交叉验证划分（seed=20261128）。"""
    policies = np.array(sorted({row[0] for row in claims}))
    shuffled = np.random.default_rng(MODEL_SPLIT_SEED).permutation(policies)
    size = round(len(shuffled) * HOLDOUT_SHARE)
    holdout = set(shuffled[:size])
    training = shuffled[size:]
    folds = {policy: idx % N_FOLDS for idx, policy in enumerate(training)}
    return holdout, folds


def _describe_costs(claims: list[tuple]) -> dict:
    costs = np.array([row[4] for row in claims], dtype=np.float64)
    median, p90, p95, p99 = np.quantile(costs, [0.5, 0.9, 0.95, 0.99])
    return {
        "claims": len(claims),
        "policies": len({row[0] for row in claims}),
        "total": float(costs.sum()),
        "mean": float(costs.mean()),
        "median": float(median),
        "std": float(costs.std(ddof=1)),
        "skew": float(stats.skew(costs, bias=False)),
        "p90": float(p90),
        "p95": float(p95),
        "p99": float(p99),
        "max": float(costs.max()),
        "above100k": int(np.count_nonzero(costs > THRESHOLD_100K)),
    }


# =============================================================================
# 第 3 块：Burr XII 剖面极大似然拟合与 7 候选分布交叉验证选型
# =============================================================================
def _fit_burr12_profile(costs_scaled: np.ndarray) -> tuple[tuple[float, float, float, float], bool]:
    """给定 (c, scale) 闭式求解 d 的剖面极大似然估计，采用多起点 L-BFGS-B 确保全局最优。"""
    log_costs = np.log(costs_scaled)

    def profile(log_params):
        c, scale = np.exp(log_params)
        log_z = log_costs - np.log(scale)
        t = np.logaddexp(0.0, c * log_z)
        d = costs_scaled.size / t.sum()
        log_density = np.log(c * d / scale) + (c - 1.0) * log_z - (d + 1.0) * t
        return -log_density.mean(), (c, d, 0.0, scale)

    bounds = [(-4.5, 4.5), (-14.0, 14.0)]
    starts = [(c, np.median(costs_scaled) * s) for c in (0.7, 1.5, 3.0) for s in (0.5, 1.0, 4.0)]
    results = [
        optimize.minimize(
            lambda u: profile(u)[0],
            np.log(start),
            method="L-BFGS-B",
            bounds=bounds,
            options={"ftol": 1e-12, "gtol": 1e-7, "maxiter": 1500},
        )
        for start in starts
    ]
    converged = [res for res in results if res.success and np.isfinite(res.fun)]
    if not converged:
        raise RuntimeError("Burr XII 多起点优化未收敛")
    best = min(converged, key=lambda res: res.fun)
    at_bound = any(min(abs(x - lo), abs(x - hi)) < 1e-5 for x, (lo, hi) in zip(best.x, bounds))
    return profile(best.x)[1], at_bound


def _fit_single_dist(key: str, costs: np.ndarray) -> tuple[tuple[float, ...], bool]:
    """拟合单个候选分布（固定 loc=0，缩放至万元尺度后还原至元）。"""
    dist = getattr(stats, key)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        if key == "burr12":
            params, boundary = _fit_burr12_profile(costs / UNIT)
        else:
            params, boundary = dist.fit(costs / UNIT, floc=0), False
    params = tuple(map(float, (*params[:-1], params[-1] * UNIT)))
    if not np.all(np.isfinite(dist.logpdf(costs, *params))):
        raise RuntimeError(f"{key} 拟合的对数密度出现非有限值")
    return params, boundary


def _model_theory_stats(key: str, params: tuple[float, ...]) -> dict:
    dist = getattr(stats, key)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mean, variance = dist.stats(*params, moments="mv")
        p95, p99, p999 = dist.ppf([0.95, 0.99, 0.999], *params)
    return {
        "mean": float(mean) if np.isfinite(mean) else None,
        "variance": float(variance) if np.isfinite(variance) else None,
        "p95": float(p95) if np.isfinite(p95) else None,
        "p99": float(p99) if np.isfinite(p99) else None,
        "p999": float(p999) if np.isfinite(p999) else None,
        "above100k_rate": float(dist.sf(THRESHOLD_100K, *params)),
    }


def _evaluate_dist(key: str, params: tuple[float, ...], costs: np.ndarray) -> dict:
    dist = getattr(stats, key)
    fitted = _model_theory_stats(key, params)
    obs_p95, obs_p99 = np.quantile(costs, [0.95, 0.99])
    observed = {
        "mean": float(costs.mean()),
        "p95": float(obs_p95),
        "p99": float(obs_p99),
        "above100k_rate": float(np.mean(costs > THRESHOLD_100K)),
    }
    rel_err = {
        metric: None if fitted[metric] is None else fitted[metric] / observed[metric] - 1.0
        for metric in ("mean", "p95", "p99")
    }
    return {
        "n": len(costs),
        "observed": observed,
        "fitted": fitted,
        "relative_error": rel_err,
        "nll": float(-dist.logpdf(costs, *params).mean()),
        "ks": float(stats.ks_1samp(costs, lambda x: dist.cdf(x, *params)).statistic),
    }


def _fit_candidates(costs: np.ndarray, fold_ids: np.ndarray) -> tuple[list[dict], dict, dict]:
    """对单组费用数据执行 7 候选分布的 5 折交叉验证与两阶段复选选型。"""
    candidates = []
    for key, (name, param_names) in FAMILIES.items():
        params, at_bound = _fit_single_dist(key, costs)
        fitted = _evaluate_dist(key, params, costs)
        k = len(param_names)
        ll = -fitted["nll"] * len(costs)

        held_folds = []
        for f_idx in range(N_FOLDS):
            mask = fold_ids == f_idx
            f_params, f_bound = _fit_single_dist(key, costs[~mask])
            fold = _evaluate_dist(key, f_params, costs[mask])
            fold["eligible"] = (
                not f_bound
                and fold["fitted"]["mean"] is not None
                and fold["fitted"]["variance"] is not None
            )
            held_folds.append(fold)

        ok = (
            not at_bound
            and fitted["fitted"]["mean"] is not None
            and fitted["fitted"]["variance"] is not None
            and all(f["eligible"] for f in held_folds)
        )
        weights = [f["n"] for f in held_folds]
        cv_abs = {}
        for metric in ("mean", "p95", "p99"):
            vals = [f["relative_error"][metric] for f in held_folds]
            cv_abs[metric] = None if None in vals else float(np.average(np.abs(vals), weights=weights))

        candidates.append({
            "id": key,
            "name": name,
            "k": k,
            "params": params,
            "param_names": param_names,
            "loglik": ll,
            "aic": 2 * k - 2 * ll,
            "bic": k * np.log(len(costs)) - 2 * ll,
            "ks": fitted["ks"],
            "cv": held_folds,
            "cv_nll": float(np.average([f["nll"] for f in held_folds], weights=weights)),
            "cv_abs": cv_abs,
            "eligible": ok,
        })

    # 选型规则：以 5 折样本外平均负对数密度最小者为基准，1 倍折间标准误内进入复选，按均值与 P95 综合误差排序
    eligible = [c for c in candidates if c["eligible"]]
    leader = min(eligible, key=lambda c: c["cv_nll"])
    for c in candidates:
        diffs = [a["nll"] - b["nll"] for a, b in zip(c["cv"], leader["cv"])]
        se = float(np.std(diffs, ddof=1) / np.sqrt(N_FOLDS))
        c["cv_gap"] = c["cv_nll"] - leader["cv_nll"]
        c["cv_se"] = se
        c["shortlisted"] = bool(c["eligible"] and c["cv_gap"] <= se + 1e-9)
        errs = c["cv_abs"]
        c["selection_error"] = None if errs["mean"] is None else (errs["mean"] + errs["p95"]) / 2.0

    shortlist = [c for c in candidates if c["shortlisted"]]
    selected = min(shortlist, key=lambda c: (c["selection_error"], c["bic"]))
    return candidates, selected, leader


def _build_plot_points(key: str, params: tuple[float, ...], training: np.ndarray, holdout: np.ndarray) -> dict:
    dist = getattr(stats, key)
    upper = max(float(np.quantile(holdout, 0.998)), float(dist.ppf(0.998, *params)))
    lower = 0.85 * min(float(np.quantile(holdout, 0.75)), float(dist.ppf(0.75, *params)))
    grid = np.geomspace(lower, upper, 90)
    return {
        "x_wan": (grid / UNIT).tolist(),
        "obs_sf": [float(np.mean(holdout > x)) for x in grid],
        "theory_sf": [float(dist.sf(x, *params)) for x in grid],
    }


def fit_severity_models(excel_path: Path = CLEAN_EXCEL_FILE) -> dict:
    """运行全部三类疾病的单笔医疗费用分布拟合与留出验证。"""
    claims = load_severity_claims(excel_path)
    held, folds = _split_policies(claims)

    groups_res = []
    disease_counts: dict[str, dict[str, int]] = {}
    for group, labels in DISEASE_GROUPS.items():
        rows = [row for row in claims if DISEASE_TO_GROUP[row[3]] == group]
        train_rows = [row for row in rows if row[0] in folds]
        hold_rows = [row for row in rows if row[0] in held]

        training = np.array([row[4] for row in train_rows], dtype=np.float64)
        holdout = np.array([row[4] for row in hold_rows], dtype=np.float64)
        fold_ids = np.array([folds[row[0]] for row in train_rows])

        candidates, best, leader = _fit_candidates(training, fold_ids)
        key = best["id"]
        final_params, final_bound = _fit_single_dist(key, np.array([row[4] for row in rows], dtype=np.float64))
        final_theory = _model_theory_stats(key, final_params)
        if final_bound or final_theory["mean"] is None or final_theory["variance"] is None:
            raise RuntimeError(f"{group} 全样本重估未通过参数有限性检查")

        # 记录组内细分疾病大类样本频数（供模块 03 抽样细化病种）
        disease_counts[group] = {}
        for label in labels:
            cnt = sum(1 for r in rows if r[3] == label)
            if cnt > 0:
                disease_counts[group][label] = int(cnt)

        groups_res.append({
            "group": group,
            "description": _describe_costs(rows),
            "train": _describe_costs(train_rows),
            "holdout": _describe_costs(hold_rows),
            "candidates": candidates,
            "selected": key,
            "leader": leader["id"],
            "validation": _evaluate_dist(key, best["params"], holdout),
            "final": {
                "name": best["name"],
                "id": key,
                "params": list(final_params),
                "param_names": list(best["param_names"]),
                "theory": final_theory,
            },
            "plots": _build_plot_points(key, best["params"], training, holdout),
        })

    assert sum(g["description"]["claims"] for g in groups_res) == len(claims)
    return {
        "source": excel_path.name,
        "sha256": hashlib.sha256(excel_path.read_bytes()).hexdigest(),
        "seed": MODEL_SPLIT_SEED,
        "folds": N_FOLDS,
        "description": _describe_costs(claims),
        "groups": groups_res,
        "disease_counts": disease_counts,
        "versions": {"numpy": np.__version__, "scipy": scipy.__version__},
    }


# =============================================================================
# 第 4 块：统一导出交接参数、精简汇总表与高清拟合诊断图
# =============================================================================
def _plot_combined_diagnostics(freq_res: dict, sev_res: dict, out_path: Path) -> None:
    """绘制 2×3 高清中文诊断图：上排正次数留出超越概率，下排医疗费用留出超越概率。"""
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.6))
    freq_by_g = {g["group"]: g for g in freq_res["groups"]}
    sev_by_g = {g["group"]: g for g in sev_res["groups"]}

    for col, group in enumerate(GROUP_ORDER):
        # 上排：频率留出诊断
        ax_f = axes[0, col]
        fg = freq_by_g[group]
        curve = fg["diag_curve"]
        ks = np.array(curve["k"])
        obs = np.array(curve["obs_sf"])
        sel = np.array(curve["selected_sf"])
        ztp = np.array(curve["ztp_sf"])

        mask_obs = obs > 0
        ax_f.semilogy(ks, np.maximum(sel, 1e-6), color="#1D3557", lw=2.2, label=f"入选：{fg['final']['name']}")
        if fg["selected"] != "ztp":
            ax_f.semilogy(ks, np.maximum(ztp, 1e-6), color="#94A3B8", lw=1.3, ls="--", label="零截断泊松对照")
        ax_f.scatter(ks[mask_obs], obs[mask_obs], color="#D62828", s=28, zorder=5, label="留出样本观测")
        ax_f.set_title(f"{group} · 正次数频率（留出 KS={fg['selected_train']['holdout']['ks']:.4f}）", fontsize=10.5, fontweight="bold")
        ax_f.set_xlabel("年度赔案次数阈值 k（笔）", fontsize=9)
        if col == 0:
            ax_f.set_ylabel("P(N ≥ k)（对数刻度）", fontsize=9.5)
        ax_f.set_ylim(1e-4, 0.5)
        ax_f.grid(alpha=0.25)
        ax_f.legend(fontsize=8, frameon=True, facecolor="white")

        # 下排：费用尾部留出诊断
        ax_s = axes[1, col]
        sg = sev_by_g[group]
        pts = sg["plots"]
        x_w = np.array(pts["x_wan"])
        obs_s = np.array(pts["obs_sf"])
        th_s = np.array(pts["theory_sf"])
        mask_s = obs_s > 0
        p95_err = sg["validation"]["relative_error"]["p95"] * 100
        p99_err = sg["validation"]["relative_error"]["p99"] * 100

        ax_s.loglog(x_w, th_s, color="#1D3557", lw=2.2, label="Burr XII 理论超越概率")
        ax_s.scatter(x_w[mask_s], obs_s[mask_s], color="#E76F51", s=22, zorder=5, label="留出样本经验值")
        ax_s.set_title(f"{group} · 单笔费用（P95误差 {p95_err:+.1f}% | P99 {p99_err:+.1f}%）", fontsize=10.2, fontweight="bold")
        ax_s.set_xlabel("单笔医疗费用阈值（万元，2020年价）", fontsize=9)
        if col == 0:
            ax_s.set_ylabel("超越概率 P(X > x)（对数）", fontsize=9.5)
        ax_s.set_ylim(8e-4, 0.4)
        ax_s.grid(alpha=0.25, which="both")
        ax_s.legend(fontsize=8, frameon=True, facecolor="white")

    fig.suptitle("模块 02 模型留出集诊断：三类疾病赔案频率（上）与单笔医疗费用尾部（下）", fontsize=12.5, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def run_modeling(excel_path: Path = CLEAN_EXCEL_FILE) -> dict:
    """串联运行模块 02-1 频率建模与模块 02-2 费用建模，并保存精简规范交接成果。"""
    ensure_directories()
    freq_res = fit_frequency_models(excel_path)
    sev_res = fit_severity_models(excel_path)

    # 4.1 组装全组统一交接参数包 model_params.json（供模块 03 / 05 直接加载）
    model_params = {
        "source_file": excel_path.name,
        "split_seed": MODEL_SPLIT_SEED,
        "price_basis": "2020年价格（人民币元）",
        "frequency_models": {
            g["group"]: {
                "model": g["final"]["id"],
                "name": g["final"]["name"],
                "parameters": g["final"]["parameters"],
            }
            for g in freq_res["groups"]
        },
        "severity_models": {
            g["group"]: {
                "model": g["final"]["id"],
                "name": g["final"]["name"],
                "params_scipy": g["final"]["params"],  # (c, d, loc=0.0, scale)
            }
            for g in sev_res["groups"]
        },
        "group_combinations": [
            {"groups": item["groups"], "count": item["n"]}
            for item in freq_res["occurrence"]
        ],
        "disease_counts": sev_res["disease_counts"],
    }
    MODEL_PARAMS_JSON.write_text(
        json.dumps(model_params, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    reset_frequency_cache()
    reset_severity_cache()

    # 4.2 导出精简可读的模型参数与留出验证总览表 CSV
    freq_by_g = {g["group"]: g for g in freq_res["groups"]}
    sev_by_g = {g["group"]: g for g in sev_res["groups"]}
    summary_rows = []
    for group in GROUP_ORDER:
        fg = freq_by_g[group]
        sg = sev_by_g[group]
        fp = fg["final"]["parameters"]
        sp = sg["final"]["params"]
        freq_param_str = ", ".join(f"{k}={v:.6f}" for k, v in fp.items())
        sev_param_str = f"c={sp[0]:.6f}, d={sp[1]:.6f}, scale={sp[3]:.2f}"
        summary_rows.append({
            "疾病组": group,
            "完整年正次数样本": fg["main"]["n"],
            "年度次数均值": round(fg["main"]["mean"], 4),
            "重复赔案占比_%": round(fg["main"]["p2"] * 100, 2),
            "频率入选模型": fg["final"]["name"],
            "频率全样本参数": freq_param_str,
            "频率留出KS": round(fg["selected_train"]["holdout"]["ks"], 4),
            "费用全期笔数": sg["description"]["claims"],
            "费用均值_元": round(sg["description"]["mean"], 2),
            "费用P95_元": round(sg["description"]["p95"], 2),
            "费用入选模型": sg["final"]["name"],
            "费用全样本参数": sev_param_str,
            "费用留出P95误差_%": round(sg["validation"]["relative_error"]["p95"] * 100, 2),
            "费用留出P99误差_%": round(sg["validation"]["relative_error"]["p99"] * 100, 2),
        })
    pd.DataFrame(summary_rows).to_csv(
        OUT_02_DIR / "02_模型参数与验证汇总.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # 4.3 绘制合并拟合诊断图
    _plot_combined_diagnostics(freq_res, sev_res, FIGURES_DIR / "02_频率与费用拟合诊断图.png")

    print("[02 建模完成] 参数交接文件：", MODEL_PARAMS_JSON)
    for row in summary_rows:
        print(
            f"  {row['疾病组']:<6s} | 频率: {row['频率入选模型']} ({row['频率全样本参数']}) "
            f"| 费用: {row['费用入选模型']} ({row['费用全样本参数']})"
        )
    return {"frequency": freq_res, "severity": sev_res, "params": model_params}


# =============================================================================
# 第 5 块：标准单笔医疗费用抽样接口（供模块 03 / 05 直接调用）
# =============================================================================
def load_severity_models(params_path: Path = MODEL_PARAMS_JSON) -> dict[str, tuple[str, tuple[float, ...]]]:
    """从统一参数文件加载费用模型参数。"""
    global _CACHED_COST_PARAMS
    if _CACHED_COST_PARAMS is None or params_path != MODEL_PARAMS_JSON:
        data = json.loads(params_path.read_text(encoding="utf-8"))
        models = {
            g: (v["model"], tuple(v["params_scipy"]))
            for g, v in data["severity_models"].items()
        }
        if params_path == MODEL_PARAMS_JSON:
            _CACHED_COST_PARAMS = models
        return models
    return _CACHED_COST_PARAMS


def reset_severity_cache() -> None:
    """参数更新后刷新内存缓存。"""
    global _CACHED_COST_PARAMS
    _CACHED_COST_PARAMS = None


def sample_cost(
    disease_code: str,
    n: int,
    rng: np.random.Generator,
    params: dict | None = None,
) -> np.ndarray:
    """
    输出形状为 (n,) 的单笔医疗总费用数组（单位：人民币元，2020 年价格口径）。
    支持传入 20 个原始疾病大类或 3 个建模疾病组名称，算法与原成员 2 完全一致。
    """
    if isinstance(n, bool) or not isinstance(n, Integral) or n < 0:
        raise ValueError("n 必须是非负整数")
    if not isinstance(rng, np.random.Generator):
        raise TypeError("rng 必须是 numpy.random.Generator")
    active = params if params is not None else load_severity_models()
    group = DISEASE_TO_GROUP.get(disease_code, disease_code)
    if group not in active:
        raise ValueError(f"未知疾病编码：{disease_code}")
    dist_key, dist_params = active[group]
    return np.asarray(getattr(stats, dist_key).rvs(*dist_params, size=n, random_state=rng))


if __name__ == "__main__":
    run_modeling()
