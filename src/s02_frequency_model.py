"""
===============================================================================
模块 02-1：三类疾病正赔案次数频率建模与抽样 (s02_frequency_model.py)
===============================================================================
对应原分工：成员 1（疾病分类与赔案频率建模）

核心职责：
  1. 读取模块 01 清洗后的 2019-2020 完整自然年有赔案保单年度数据（12,266 个保单年度）。
  2. 将 20 个原始疾病大类合并为 3 大疾病组（普通疾病、恶性肿瘤、损伤及外因）。
  3. 按保单层级 80%/20% 划分拟合集与留出集（seed=20261128），在拟合集内做 5 折交叉验证，
     比较 4 类候选分布：对数级数、零截断泊松(ZTP)、零截断负二项(ZTNB)、单笔概率独立估计的对数级数(one_logser)。
  4. 用全样本重估入选分布参数，并导出标准抽样函数 sample_positive_count() 供模块 03/05 调用。

输入文件：outputs/01_clean/医疗赔款案例数据_独立清洗后.xlsx（频率建模样本、保单年度疾病汇总）
输出接口：fit_frequency_models() / sample_positive_count()
===============================================================================
"""

from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
from numbers import Integral
from pathlib import Path

import numpy as np
import scipy
from openpyxl import load_workbook
from scipy.optimize import brentq, minimize_scalar
from scipy.special import gammaln
from scipy.stats import nbinom, poisson

from src.config import (
    CLEAN_EXCEL_FILE,
    DISEASE_GROUPS,
    DISEASE_TO_GROUP,
    MODEL_PARAMS_JSON,
    MODEL_SPLIT_SEED,
)


# =============================================================================
# 第 1 块：建模常量与候选分布定义
# =============================================================================
SHEET_FREQ = "频率建模样本"
SHEET_DISEASE = "保单年度疾病汇总"
N_FOLDS = 5
HOLDOUT_SHARE = 0.20

DIST_NAMES = {
    "logser": "对数级数",
    "ztp": "零截断泊松",
    "ztnb": "零截断负二项",
    "one_logser": "单笔概率独立估计的对数级数",
}
PARAM_COUNTS = {"logser": 1, "ztp": 1, "ztnb": 2, "one_logser": 2}

# 缓存最近一次加载的抽样参数，避免重复读取 JSON
_CACHED_FREQ_MODELS: dict | None = None


# =============================================================================
# 第 2 块：从清洗工作簿读取完整年度频率样本
# =============================================================================
def load_frequency_rows(excel_path: Path = CLEAN_EXCEL_FILE):
    """读取保单年度总次数及按三大疾病组汇总的赔案次数，并做跨表一致性核对。"""
    workbook = load_workbook(excel_path, read_only=True, data_only=True)
    try:
        # 2.1 读取保单年度总次数表
        source = iter(workbook[SHEET_FREQ].values)
        header = next(source)
        needed = ("保单序号", "出险年度", "赔案次数", "完整自然年度标记", "完整年度频率适用标记")
        pos = [header.index(name) for name in needed]
        rows = []
        seen = set()
        for line, row in enumerate(source, 2):
            policy, year, count, full, eligible = (row[i] for i in pos)
            key = (str(policy), year)
            if policy in (None, "") or type(year) is not int or key in seen:
                raise ValueError(f"第 {line} 行保单年度键缺失或重复")
            if type(count) is not int or count < 1:
                raise ValueError(f"第 {line} 行赔案次数必须为正整数")
            if type(full) is not bool or type(eligible) is not bool or (eligible and not full):
                raise ValueError(f"第 {line} 行完整年度标记无效")
            rows.append((str(policy), year, count, eligible))
            seen.add(key)

        # 2.2 读取保单年度疾病明细，映射归并到三大疾病组
        base = {(r[0], r[1]): r for r in rows}
        disease_rows = iter(workbook[SHEET_DISEASE].values)
        header_d = next(disease_rows)
        needed_d = ("保单序号", "出险年度", "疾病大类", "赔案次数", "完整年度频率适用标记")
        pos_d = [header_d.index(name) for name in needed_d]
        counts_by_py = defaultdict(Counter)
        seen_detail = set()
        for line, row in enumerate(disease_rows, 2):
            policy, year, disease, count, eligible = (row[i] for i in pos_d)
            key = (str(policy), year)
            detail_key = (*key, disease)
            if (
                key not in base
                or eligible is not base[key][3]
                or disease not in DISEASE_TO_GROUP
                or detail_key in seen_detail
                or type(count) is not int
                or count < 1
            ):
                raise ValueError(f"疾病汇总表第 {line} 行口径不匹配或键重复")
            counts_by_py[key][DISEASE_TO_GROUP[disease]] += count
            seen_detail.add(detail_key)

        # 2.3 核对各组次数合计严格等于保单年度总次数
        for key, row in base.items():
            if sum(counts_by_py[key].values()) != row[2]:
                raise ValueError(f"保单年度 {key} 的组内次数合计与总次数不一致")
    finally:
        workbook.close()
    return rows, counts_by_py


# =============================================================================
# 第 3 块：正次数分布数学函数（均值方程、对数概率、矩与生存函数）
# =============================================================================
def _log_remainder(q: float) -> float:
    """计算 -ln(1-q) - q，小 q 时用泰勒展开避免精度抵消。"""
    if q < 1e-4:
        return q * q * (0.5 + q / 3 + q * q / 4 + q * q * q / 5)
    return float(-np.log1p(-q) - q)


def _logser_mean(q: float) -> float:
    return float(q / ((1.0 - q) * -np.log1p(-q)))


def _repeat_mean(q: float) -> float:
    """条件于 k >= 2 时的截断对数级数均值。"""
    return float(q * q / ((1.0 - q) * _log_remainder(q)))


def _ztnb_mean(r: float, q: float) -> float:
    return float(r * q / ((1.0 - q) * -np.expm1(r * np.log1p(-q))))


def _solve_q(target_mean: float, mean_fn) -> float:
    """用 Brent 求根法从样本均值反解极大似然参数 q。"""
    return float(brentq(lambda q: mean_fn(q) - target_mean, 1e-10, 1.0 - 1e-10, xtol=1e-13))


def log_pmf(model: dict, k) -> np.ndarray:
    """计算候选正次数分布在正整数 k 处的对数概率质量函数 ln P(N=k)。"""
    k = np.asarray(k, dtype=np.int64)
    if np.any(k < 1):
        raise ValueError("正次数分布输入必须为正整数")
    key, p = model["id"], model["parameters"]
    boundary = model.get("boundary")

    if key == "logser" or (key == "ztnb" and boundary == "logser"):
        q = p["q"]
        return k * np.log(q) - np.log(k) - np.log(-np.log1p(-q))

    if key == "ztp" or (key == "ztnb" and boundary == "ztp"):
        lam = p["lambda"]
        return poisson.logpmf(k, lam) - np.log(-np.expm1(-lam))

    if key == "ztnb":
        r, q = p["r"], p["q"]
        positive_rising = np.r_[0.0, np.cumsum(np.log(r + np.arange(1, int(k.max()))))]
        a = r * -np.log1p(-q)
        log_den = a + np.log(-np.expm1(-a))
        return np.log(r) + positive_rising[k - 1] + k * np.log(q) - gammaln(k + 1) - log_den

    if key == "one_logser":
        q, pi = p["q"], p["pi"]
        if q == 0:
            return np.where(k == 1, np.log(pi), np.where(k == 2, np.log1p(-pi), -np.inf))
        return np.where(
            k == 1,
            np.log(pi),
            np.log1p(-pi) + k * np.log(q) - np.log(k) - np.log(_log_remainder(q)),
        )

    raise ValueError(f"未知分布标识：{key}")


def theoretical_moments(model: dict) -> tuple[float, float]:
    """解析计算入选分布的理论均值与方差。"""
    key, p = model["id"], model["parameters"]
    boundary = model.get("boundary")
    if key == "logser" or boundary == "logser":
        mean = _logser_mean(p["q"])
        second = mean / (1.0 - p["q"])
    elif key == "ztp" or boundary == "ztp":
        lam = p["lambda"]
        mean = lam / -np.expm1(-lam)
        second = mean * (1.0 + lam)
    elif key == "ztnb":
        r, q = p["r"], p["q"]
        mean = _ztnb_mean(r, q)
        second = mean * (1.0 + (r + 1.0) * q / (1.0 - q))
    else:
        q, pi = p["q"], p["pi"]
        mean_repeat = _repeat_mean(q) if q else 2.0
        mean = pi + (1.0 - pi) * mean_repeat
        second = pi + (1.0 - pi) * mean_repeat * (2.0 - q) / (1.0 - q)
    return float(mean), float(second - mean * mean)


def survival_prob(model: dict, threshold: int) -> float:
    """精确计算右尾概率 P(N >= threshold)，避免 1 - CDF 精度损失。"""
    if threshold <= 1:
        return 1.0
    key, p = model["id"], model["parameters"]
    boundary = model.get("boundary")
    if key == "ztp" or boundary == "ztp":
        return float(poisson.sf(threshold - 1, p["lambda"]) / -np.expm1(-p["lambda"]))
    if key == "ztnb" and boundary is None:
        return float(nbinom.sf(threshold - 1, p["r"], p["p"]) / -np.expm1(p["r"] * np.log(p["p"])))
    if boundary == "bernoulli":
        return 1.0 - p["pi"] if threshold == 2 else 0.0

    # 对数级数家族采用递推级数求和
    q = p["q"]
    k = threshold
    term = float(np.exp(log_pmf(model, [k])[0]))
    tail = term
    while term * q / (1.0 - q) > tail * 1e-15:
        term *= q * k / (k + 1)
        tail += term
        k += 1
    return tail


# =============================================================================
# 第 4 块：极大似然估计、5 折交叉验证与留出诊断
# =============================================================================
def fit_candidate_models(counts: np.ndarray) -> list[dict]:
    """对单组正次数样本拟合全部 4 类候选模型并计算对数似然、AIC、BIC。"""
    k_vals, counts_of_k = np.unique(counts, return_counts=True)
    n, mean = len(counts), float(np.mean(counts))
    if not (np.any(counts == 1) and np.any(counts >= 2)):
        raise ValueError("参与拟合的样本须同时包含单笔和多笔记录")

    log_q = _solve_q(mean, _logser_mean)
    poisson_lambda = float(brentq(lambda x: x / -np.expm1(-x) - mean, 1e-10, max(mean, 1.0)))
    pi = float(np.mean(counts == 1))
    repeat_avg = float(np.mean(counts[counts >= 2]))
    single_q = _solve_q(repeat_avg, _repeat_mean) if repeat_avg > 2.0 else 0.0

    def ll(m: dict) -> float:
        return float(np.dot(counts_of_k, log_pmf(m, k_vals)))

    def make_model(key: str, params: dict, boundary: str | None = None) -> dict:
        d = {"id": key, "name": DIST_NAMES[key], "parameters": params, "boundary": boundary}
        d["ll"] = ll(d)
        dof = PARAM_COUNTS[key]
        d["aic"] = 2 * dof - 2 * d["ll"]
        d["bic"] = np.log(n) * dof - 2 * d["ll"]
        return d

    def on_profile(log_r: float) -> dict:
        r = float(np.exp(log_r))
        q = _solve_q(mean, lambda u: _ztnb_mean(r, u))
        return make_model("ztnb", {"r": r, "q": q, "p": 1.0 - q})

    logser = make_model("logser", {"q": log_q})
    ztp = make_model("ztp", {"lambda": poisson_lambda})

    # ZTNB 沿剖面似然网格搜索，并检查 r->0 (logser) 和 r->inf (ztp) 边界极限
    ends = [
        make_model("ztnb", {"r": 0.0, "q": log_q, "p": 1.0 - log_q}, "logser"),
        make_model("ztnb", {"lambda": poisson_lambda}, "ztp"),
    ]
    grid = np.linspace(-14, 12, 65)
    profile = [on_profile(t) for t in grid]
    for i in range(1, len(grid) - 1):
        if profile[i]["ll"] >= max(profile[i - 1]["ll"], profile[i + 1]["ll"]):
            opt = minimize_scalar(
                lambda t: -on_profile(t)["ll"],
                bounds=(grid[i - 1], grid[i + 1]),
                method="bounded",
                options={"xatol": 1e-10},
            )
            if opt.success:
                profile.append(on_profile(opt.x))
    finite_best = max(profile, key=lambda m: m["ll"])
    boundary_best = max(ends, key=lambda m: m["ll"])
    nb = boundary_best if boundary_best["ll"] >= finite_best["ll"] - 1e-7 else finite_best

    extended = make_model(
        "one_logser",
        {"pi": pi, "q": single_q},
        "bernoulli" if single_q == 0.0 else None,
    )
    return [logser, ztp, nb, extended]


def _describe_counts(rows: list) -> dict:
    values = np.asarray([r[2] for r in rows])
    variance = float(values.var(ddof=1)) if len(values) > 1 else 0.0
    return {
        "n": len(rows),
        "policies": len({r[0] for r in rows}),
        "claims": int(values.sum()),
        "mean": float(values.mean()),
        "variance": variance,
        "vmr": variance / float(values.mean()),
        "p1": float(np.mean(values == 1)),
        "p2": float(np.mean(values >= 2)),
        "p5": float(np.mean(values >= 5)),
        "p10": float(np.mean(values >= 10)),
        "max": int(values.max()),
    }


def _validate_counts(model: dict, values: np.ndarray) -> dict:
    n = len(values)
    k = np.arange(1, int(values.max()) + 1)
    obs_cdf = np.bincount(values, minlength=len(k) + 1)[1:].cumsum() / n
    exp_cdf = np.exp(log_pmf(model, k)).cumsum()
    mean, variance = theoretical_moments(model)
    nll = float(-log_pmf(model, values).mean())
    return {
        "n": n,
        "nll": nll if np.isfinite(nll) else None,
        "ks": float(np.max(np.abs(obs_cdf - exp_cdf))),
        "mean": mean,
        "variance": variance,
        "p1": float(np.exp(log_pmf(model, [1])[0])),
        "p2": survival_prob(model, 2),
        "p5": survival_prob(model, 5),
        "p10": survival_prob(model, 10),
    }


def _fit_single_group(group: str, eligible: list, holdout_ids: set, fold_map: dict) -> dict:
    """对单个疾病组执行 5 折交叉验证选型、留出评估与全样本参数重估。"""
    training = [r for r in eligible if r[0] in fold_map]
    holdout = [r for r in eligible if r[0] in holdout_ids]
    assert len(training) + len(holdout) == len(eligible)

    train_vals = np.array([r[2] for r in training])
    hold_vals = np.array([r[2] for r in holdout])
    folds = np.array([fold_map[r[0]] for r in training])

    candidates = fit_candidate_models(train_vals)
    cv_scores = {m["id"]: [] for m in candidates}
    for f_idx in range(N_FOLDS):
        test_mask = folds == f_idx
        for m in fit_candidate_models(train_vals[~test_mask]):
            cv_scores[m["id"]].append(_validate_counts(m, train_vals[test_mask]))

    for m in candidates:
        m["train"] = _validate_counts(m, train_vals)
        m["holdout"] = _validate_counts(m, hold_vals)
        losses = [a["nll"] for a in cv_scores[m["id"]]]
        m["cv_nll"] = (
            None
            if None in losses
            else float(np.average(losses, weights=[a["n"] for a in cv_scores[m["id"]]]))
        )

    # 选型规则：排除退化边界模型后，以 5 折样本外平均负对数概率(NLL)最小者为准，平手取 BIC 较小者
    regular = [m for m in candidates if m.get("boundary") is None and m["cv_nll"] is not None]
    selected = min(regular, key=lambda m: (m["cv_nll"], m["bic"]))

    # 使用 2019-2020 全样本重估最终交接参数
    all_vals = np.array([r[2] for r in eligible])
    final = next(m for m in fit_candidate_models(all_vals) if m["id"] == selected["id"])
    final["fit"] = _validate_counts(final, all_vals)

    # 保存留出集与理论超越概率曲线数据（用于画诊断图）
    thresholds = list(range(2, 11))
    diag_curve = {
        "k": thresholds,
        "obs_sf": [float(np.mean(hold_vals >= t)) for t in thresholds],
        "selected_sf": [survival_prob(selected, t) for t in thresholds],
        "logser_sf": [survival_prob(next(m for m in candidates if m["id"] == "logser"), t) for t in thresholds],
        "ztp_sf": [survival_prob(next(m for m in candidates if m["id"] == "ztp"), t) for t in thresholds],
    }

    return {
        "group": group,
        "main": _describe_counts(eligible),
        "training": _describe_counts(training),
        "holdout": _describe_counts(holdout),
        "candidates": candidates,
        "selected": selected["id"],
        "selected_train": selected,
        "final": final,
        "diag_curve": diag_curve,
    }


def fit_frequency_models(excel_path: Path = CLEAN_EXCEL_FILE) -> dict:
    """运行全部三类疾病的正赔案次数频率建模，返回完整结果字典。"""
    rows, by_group = load_frequency_rows(excel_path)
    eligible = [r for r in rows if r[3]]

    # 严格按保单序号做 80/20 留出与 5 折划分，防止同一保单跨集泄漏
    policy_ids = sorted({r[0] for r in eligible})
    perm = np.random.default_rng(MODEL_SPLIT_SEED).permutation(policy_ids)
    holdout_size = round(len(perm) * HOLDOUT_SHARE)
    holdout_ids = set(perm[:holdout_size])
    fold_map = {p: i % N_FOLDS for i, p in enumerate(perm[holdout_size:])}
    assert not holdout_ids.intersection(fold_map)

    groups_res = []
    for group in DISEASE_GROUPS:
        group_rows = [
            (policy, year, by_group[(policy, year)][group])
            for policy, year, *_ in eligible
            if by_group[(policy, year)][group] > 0
        ]
        groups_res.append(_fit_single_group(group, group_rows, holdout_ids, fold_map))

    # 统计完整自然年保单年度内的疾病组共现组合频数（直接供模块 03/05 使用）
    occurrence = Counter(
        tuple(g for g in DISEASE_GROUPS if by_group[(r[0], r[1])][g])
        for r in eligible
    )
    assert sum(g["main"]["claims"] for g in groups_res) == sum(r[2] for r in eligible)

    return {
        "source": excel_path.name,
        "sha256": hashlib.sha256(excel_path.read_bytes()).hexdigest(),
        "seed": MODEL_SPLIT_SEED,
        "folds": N_FOLDS,
        "main": _describe_counts(eligible),
        "all": _describe_counts(rows),
        "groups": groups_res,
        "occurrence": [
            {"groups": list(combo), "n": int(n), "share": float(n / len(eligible))}
            for combo, n in sorted(occurrence.items(), key=lambda x: (-x[1], x[0]))
        ],
        "versions": {"numpy": np.__version__, "scipy": scipy.__version__},
    }


# =============================================================================
# 第 5 块：标准正赔案次数抽样接口（供模块 03 / 05 直接调用）
# =============================================================================
def load_frequency_models(params_path: Path = MODEL_PARAMS_JSON) -> dict[str, tuple[str, dict]]:
    """从统一参数文件加载频率模型参数。"""
    global _CACHED_FREQ_MODELS
    if _CACHED_FREQ_MODELS is None or params_path != MODEL_PARAMS_JSON:
        data = json.loads(params_path.read_text(encoding="utf-8"))
        models = {g: (v["model"], v["parameters"]) for g, v in data["frequency_models"].items()}
        if params_path == MODEL_PARAMS_JSON:
            _CACHED_FREQ_MODELS = models
        return models
    return _CACHED_FREQ_MODELS


def reset_frequency_cache() -> None:
    """参数更新后刷新内存缓存。"""
    global _CACHED_FREQ_MODELS
    _CACHED_FREQ_MODELS = None


def sample_positive_count(
    disease_group: str,
    n: int,
    rng: np.random.Generator,
    models: dict | None = None,
) -> np.ndarray:
    """
    为 n 个已出现指定疾病组的保单年度生成该组的正赔案笔数（支持 n=0）。
    算法与原成员 1 交接的 sample_positive_count.py 逐行等价。
    """
    if isinstance(n, bool) or not isinstance(n, Integral) or n < 0:
        raise ValueError("n 必须是非负整数")
    if not isinstance(rng, np.random.Generator):
        raise TypeError("rng 必须是 numpy.random.Generator")
    active_models = models if models is not None else load_frequency_models()
    if disease_group not in active_models:
        raise ValueError(f"未知疾病组：{disease_group}")

    model_id, params = active_models[disease_group]
    if model_id == "logser":
        return rng.logseries(params["q"], size=n)

    if model_id == "one_logser":
        q = params["q"]
        values = np.ones(n, dtype=np.int64)
        remaining = np.flatnonzero(rng.random(n) >= params["pi"])
        while remaining.size:
            proposed = rng.logseries(q, size=remaining.size)
            keep = proposed >= 2
            values[remaining[keep]] = proposed[keep]
            remaining = remaining[~keep]
        return values

    if model_id == "ztp":
        dist = poisson(params["lambda"])
    else:
        dist = nbinom(params["r"], params["p"])
    p_zero = float(dist.pmf(0))
    draws = p_zero + (1.0 - p_zero) * rng.random(n)
    draws = np.clip(draws, np.nextafter(p_zero, 1.0), np.nextafter(1.0, 0.0))
    return dist.ppf(draws).astype(np.int64)
