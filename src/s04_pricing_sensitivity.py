"""
===============================================================================
模块 04：纯保费估计、蒙特卡洛稳定性与条款敏感性分析 (s04_pricing_sensitivity.py)
===============================================================================
对应原分工：成员 4（纯保费估计与保险条款敏感性分析）

核心职责：
  1. 读取模块 03 基准 10,000 人模拟结果（已统一重疾护工年度封顶口径），
     计算纯医疗补偿与完整产品纯保费、方差、95% 蒙特卡洛置信区间与三方负担占比。
  2. 执行 20 次独立 10,000 人重复模拟（seed = 20261203 ~ 20261222），检验纯保费估计稳定性。
  3. 固定同一套 10,000 人基准医疗经历，只改变合同条款参数，重算全部 14 套合同方案：
       - 一般医疗年度免赔额：0 / 5,000 / 10,000(基准) / 20,000 元
       - 重大疾病年度免赔额：0(基准) / 10,000 元
       - 一般 / 重疾 / 特药赔付比例：100%(基准) / 90% / 80%
       - 一般医疗年度责任限额：300万(基准) / 20万 / 10万 / 5万
  4. 绘制 2×2 高清中文汇总图 figures/04_纯保费稳定性与条款敏感性.png。

输入依赖：outputs/03_simulation/（个人年度汇总.csv、逐次医疗与结算明细.csv）+ s03 结算函数
输出文件（outputs/04_pricing/，精简无冗余）：
  - 04_基准纯保费与三方分摊.csv
  - 04_蒙特卡洛稳定性结果.csv
  - 04_全部条款敏感性结果.csv
===============================================================================
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import (
    FIGURES_DIR,
    MC_REPEAT_BASE_SEED,
    OUT_03_DIR,
    OUT_04_DIR,
    SettlementRules,
    SimulationParameters,
    ensure_directories,
)
from src.s03_simulation_settlement import run_baseline, settle_claims


EXPERIENCE_COLS = [
    "投保人ID", "赔案序号", "出险日期", "年度", "性别", "年龄",
    "社保类型", "疾病组", "疾病大类", "就诊类型", "住院时长_天",
    "医院等级", "医疗总费用", "医保目录内费用", "医保目录外费用", "总费用_各种药品费",
]


# =============================================================================
# 第 1 块：基准纯保费、置信区间与三方费用分摊统计
# =============================================================================
def compute_baseline_pricing(annual_df: pd.DataFrame) -> pd.DataFrame:
    """基于全体 10,000 名投保人（含未出险零记录）计算基准纯保费、标准误、95%CI 及三方分担。"""
    n = len(annual_df)
    assert n == 10_000, f"预期投保人数 10,000，实际 {n}"
    assert (annual_df["定额给付"] <= 15_000.0 + 1e-8).all(), "检测到护工定额给付超出年度 15,000 元上限"

    def _stats_row(label: str, vals: pd.Series) -> dict:
        v = pd.to_numeric(vals)
        mean = float(v.mean())
        std = float(v.std(ddof=1))
        se = std / np.sqrt(n)
        return {
            "统计口径": label,
            "投保人数": n,
            "组合总额_元": float(v.sum()),
            "人均期望_元": mean,
            "个人标准差_元": std,
            "蒙特卡洛标准误_元": float(se),
            "95%CI下限_元": float(mean - 1.96 * se),
            "95%CI上限_元": float(mean + 1.96 * se),
            "占医疗总费用比例_%": float(v.sum() / annual_df["医疗总费用"].sum() * 100),
        }

    rows = [
        _stats_row("完整产品商保赔款（医疗+护工）", annual_df["商保完整赔款"]),
        _stats_row("纯医疗补偿商保赔款", annual_df["商保医疗赔款"]),
        _stats_row("重疾护工定额给付（年封顶）", annual_df["定额给付"]),
        _stats_row("基本医保支付", annual_df["医保支付"]),
        _stats_row("个人自付", annual_df["个人自付"]),
        _stats_row("年度医疗总费用", annual_df["医疗总费用"]),
    ]
    return pd.DataFrame(rows)


# =============================================================================
# 第 2 块：20 次重复模拟稳定性检验（seed = 20261203 ~ 20261222）
# =============================================================================
def run_mc_stability(
    baseline_full_premium: float,
    n_reps: int = 20,
    n_insured: int = 10_000,
    base_seed: int = MC_REPEAT_BASE_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """执行 20 轮独立 10,000 人年度模拟与结算，评估完整产品纯保费的抽样稳定性。"""
    records = []
    for r in range(n_reps):
        seed = base_seed + r
        _, _, ann, _, _, _ = run_baseline(simulation=SimulationParameters(n_insured=n_insured, seed=seed))
        paid = ann["商保完整赔款"]
        records.append({
            "模拟次数": r + 1,
            "随机种子": seed,
            "纯保费": float(paid.mean()),
            "组合总赔款": float(paid.sum()),
        })

    repeat_df = pd.DataFrame(records)
    summary_df = pd.DataFrame({
        "指标": [
            "重复模拟次数",
            "每次投保人数",
            "初始纯保费",
            "重复模拟平均纯保费",
            "重复模拟纯保费标准差",
            "平均组合总赔款",
            "组合总赔款方差",
        ],
        "数值": [
            float(len(repeat_df)),
            float(n_insured),
            float(baseline_full_premium),
            float(repeat_df["纯保费"].mean()),
            float(repeat_df["纯保费"].std(ddof=1)),
            float(repeat_df["组合总赔款"].mean()),
            float(repeat_df["组合总赔款"].var(ddof=1)),
        ],
    })
    return repeat_df, summary_df


# =============================================================================
# 第 3 块：14 套合同条款敏感性分析（固定同一份基准医疗经历，消除抽样噪声）
# =============================================================================
def run_contract_sensitivity(annual_df: pd.DataFrame, detail_df: pd.DataFrame) -> pd.DataFrame:
    """保持 10,000 人医疗经历完全不变，逐项变动免赔额、赔付比例与责任限额重新结算。"""
    experience = detail_df[EXPERIENCE_COLS].copy()
    base_rules = SettlementRules()

    # 严格按原成员 4 的 14 套条款顺序排列
    scenarios: list[tuple[str, dict]] = [
        ("基准方案", {}),
        ("一般免赔0元", {"general_deductible": 0.0}),
        ("一般免赔5000元", {"general_deductible": 5_000.0}),
        ("一般免赔20000元", {"general_deductible": 20_000.0}),
        ("重疾免赔10000元", {"major_deductible": 10_000.0}),
        ("一般赔付90%", {"general_ratio": 0.90}),
        ("一般赔付80%", {"general_ratio": 0.80}),
        ("重疾赔付90%", {"major_ratio": 0.90}),
        ("重疾赔付80%", {"major_ratio": 0.80}),
        ("特药赔付90%", {"drug_ratio": 0.90}),
        ("特药赔付80%", {"drug_ratio": 0.80}),
        ("限额20万元", {"general_limit": 200_000.0}),
        ("限额10万元", {"general_limit": 100_000.0}),
        ("限额5万元", {"general_limit": 50_000.0}),
    ]

    all_keys = annual_df[["投保人ID", "年度"]]
    rows = []
    for name, changes in scenarios:
        rules = replace(base_rules, **changes)
        _, ann_new, _ = settle_claims(experience, rules=rules)
        merged = all_keys.merge(ann_new[["投保人ID", "年度", "商保完整赔款", "个人自付"]], on=["投保人ID", "年度"], how="left").fillna(0.0)
        rows.append({
            "方案": name,
            "完整产品纯保费": float(merged["商保完整赔款"].mean()),
            "个人平均自付": float(merged["个人自付"].mean()),
        })

    sens_df = pd.DataFrame(rows)
    base_pp = sens_df.loc[0, "完整产品纯保费"]
    base_oop = sens_df.loc[0, "个人平均自付"]
    sens_df["纯保费变化(元)"] = sens_df["完整产品纯保费"] - base_pp
    sens_df["纯保费变化(%)"] = sens_df["纯保费变化(元)"] / base_pp * 100.0
    sens_df["个人自付变化(元)"] = sens_df["个人平均自付"] - base_oop
    return sens_df[["方案", "完整产品纯保费", "纯保费变化(元)", "纯保费变化(%)", "个人平均自付", "个人自付变化(元)"]]


# =============================================================================
# 第 4 块：绘制模块 04 合并汇总图（2×2 高清中文图）
# =============================================================================
def _plot_pricing_summary(repeat_df: pd.DataFrame, sens_df: pd.DataFrame, out_path: Path) -> None:
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.6))
    s_idx = sens_df.set_index("方案")
    base_pp = float(s_idx.loc["基准方案", "完整产品纯保费"])

    # A. 20 次重复模拟纯保费稳定性
    ax = axes[0, 0]
    mean_mc = float(repeat_df["纯保费"].mean())
    sd_mc = float(repeat_df["纯保费"].std(ddof=1))
    ax.plot(repeat_df["模拟次数"], repeat_df["纯保费"], marker="o", color="#4C78A8", lw=1.8, label="各轮模拟纯保费")
    ax.axhline(mean_mc, color="#D62828", ls="--", lw=1.6, label=f"20次均值: {mean_mc:,.2f} 元")
    ax.axhspan(mean_mc - sd_mc, mean_mc + sd_mc, color="#D62828", alpha=0.10, label=f"±1 SD (±{sd_mc:.1f} 元)")
    ax.set_title("A. 20 次独立万人模拟的纯保费稳定性", fontsize=11, fontweight="bold")
    ax.set_xlabel("重复模拟轮次（每轮 10,000 人）", fontsize=9.5)
    ax.set_ylabel("完整产品纯保费（元/人）", fontsize=9.5)
    ax.set_xticks(range(1, len(repeat_df) + 1, 2))
    ax.legend(fontsize=8.5, frameon=True, facecolor="white")
    ax.grid(alpha=0.25)

    # B. 一般医疗年度免赔额敏感性
    ax = axes[0, 1]
    ded_x = [0, 5000, 10000, 20000]
    ded_y = [
        float(s_idx.loc["一般免赔0元", "完整产品纯保费"]),
        float(s_idx.loc["一般免赔5000元", "完整产品纯保费"]),
        base_pp,
        float(s_idx.loc["一般免赔20000元", "完整产品纯保费"]),
    ]
    ax.plot(ded_x, ded_y, marker="s", color="#1D3557", lw=2.2)
    for xv, yv in zip(ded_x, ded_y):
        dx = 14 if xv in (5000, 10000) else (8 if xv == 0 else -6)
        ax.annotate(f"{yv:,.0f}元", (xv, yv), xytext=(dx, 10), textcoords="offset points", ha="center", fontsize=8.8, fontweight="bold")
    ax.set_title("B. 一般医疗年度免赔额对纯保费的影响", fontsize=11, fontweight="bold")
    ax.set_xlabel("一般医疗年度免赔额（元）", fontsize=9.5)
    ax.set_ylabel("完整产品纯保费（元/人）", fontsize=9.5)
    ax.set_ylim(min(ded_y) * 0.85, max(ded_y) * 1.12)
    ax.grid(alpha=0.25)

    # C. 三类医疗责任赔付比例敏感性
    ax = axes[1, 0]
    ratios = [80, 90, 100]
    palette = {"一般": "#4C78A8", "重疾": "#E76F51", "特药": "#2A9D8F"}
    for label, color in palette.items():
        ys = [
            float(s_idx.loc[f"{label}赔付80%", "完整产品纯保费"]),
            float(s_idx.loc[f"{label}赔付90%", "完整产品纯保费"]),
            base_pp,
        ]
        ax.plot(ratios, ys, marker="o", lw=2.0, color=color, label=f"{label}医疗责任")
    ax.set_title("C. 三类医疗责任赔付比例敏感性比较", fontsize=11, fontweight="bold")
    ax.set_xlabel("赔付比例（%）", fontsize=9.5)
    ax.set_ylabel("完整产品纯保费（元/人）", fontsize=9.5)
    ax.set_xticks(ratios)
    ax.legend(fontsize=9, frameon=True, facecolor="white")
    ax.grid(alpha=0.25)

    # D. 全部 13 套变动方案相对基准的纯保费变化（水平条形图，清晰不拥挤）
    ax = axes[1, 1]
    sub = sens_df.iloc[1:].iloc[::-1]
    colors = ["#E76F51" if v > 0 else "#4C78A8" for v in sub["纯保费变化(%)"]]
    bars = ax.barh(sub["方案"], sub["纯保费变化(%)"], color=colors, height=0.66)
    ax.axvline(0, color="#333333", lw=1.0)
    for bar, v in zip(bars, sub["纯保费变化(%)"]):
        offset = 1.0 if v >= 0 else -1.0
        ha = "left" if v >= 0 else "right"
        ax.text(v + offset, bar.get_y() + bar.get_height() / 2, f"{v:+.1f}%", va="center", ha=ha, fontsize=8.2)
    ax.set_title("D. 各条款调整相对基准方案的纯保费变化幅度", fontsize=11, fontweight="bold")
    ax.set_xlabel("纯保费相对变化（%）", fontsize=9.5)
    ax.set_xlim(sub["纯保费变化(%)"].min() - 10, sub["纯保费变化(%)"].max() + 14)
    ax.grid(axis="x", alpha=0.25)

    fig.suptitle("模块 04 定价核心结果：纯保费蒙特卡洛稳定性与 14 套条款敏感性分析", fontsize=12.5, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# 第 5 块：对外主入口 run_pricing_module()
# =============================================================================
def run_pricing_module() -> dict:
    """运行模块 04 全部定价、稳定性与条款敏感性分析，保存 3 份精简 CSV 与 1 张汇总图。"""
    ensure_directories()
    annual_df = pd.read_csv(OUT_03_DIR / "个人年度汇总.csv")
    detail_df = pd.read_csv(OUT_03_DIR / "逐次医疗与结算明细.csv")

    baseline_df = compute_baseline_pricing(annual_df)
    base_full_pp = float(annual_df["商保完整赔款"].mean())

    repeat_df, mc_summary_df = run_mc_stability(base_full_pp)
    sens_df = run_contract_sensitivity(annual_df, detail_df)

    baseline_df.to_csv(OUT_04_DIR / "04_基准纯保费与三方分摊.csv", index=False, encoding="utf-8-sig")
    mc_summary_df.to_csv(OUT_04_DIR / "04_蒙特卡洛稳定性结果.csv", index=False, encoding="utf-8-sig")
    sens_df.to_csv(OUT_04_DIR / "04_全部条款敏感性结果.csv", index=False, encoding="utf-8-sig")
    _plot_pricing_summary(repeat_df, sens_df, FIGURES_DIR / "04_纯保费稳定性与条款敏感性.png")

    mc_mean = float(repeat_df["纯保费"].mean())
    mc_sd = float(repeat_df["纯保费"].std(ddof=1))
    print(
        f"[04 定价敏感性完成] 基准完整纯保费 {base_full_pp:.2f} 元 | "
        f"20次均值 {mc_mean:.2f} ± {mc_sd:.2f} 元 | 完成 14 套条款重算"
    )
    return {
        "baseline_full_premium": base_full_pp,
        "mc_mean": mc_mean,
        "mc_std": mc_sd,
        "n_scenarios": len(sens_df),
    }


if __name__ == "__main__":
    run_pricing_module()
