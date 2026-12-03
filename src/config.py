"""
===============================================================================
公共配置模块 (config.py)
===============================================================================
职责：
  集中管理全项目 5 个阶段共享的目录路径、疾病分类映射、随机种子、
  模拟与保险合同参数、以及原始字段教师字典，确保全链条「单一数据源、唯一口径」。

使用方式：
  由 s01 ~ s05 统一导入，禁止在各模块内重复硬编码。
===============================================================================
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


# =============================================================================
# 第 1 块：统一目录与文件路径（全部使用相对 PROJECT_ROOT 的动态路径，无本机硬编码）
# =============================================================================
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
RAW_DATA_FILE = DATA_RAW_DIR / "医疗赔款案例数据(1).xlsx"

OUTPUTS_DIR = PROJECT_ROOT / "outputs"
OUT_01_DIR = OUTPUTS_DIR / "01_clean"
OUT_02_DIR = OUTPUTS_DIR / "02_models"
OUT_03_DIR = OUTPUTS_DIR / "03_simulation"
OUT_04_DIR = OUTPUTS_DIR / "04_pricing"
OUT_05_DIR = OUTPUTS_DIR / "05_tail_risk"

FIGURES_DIR = PROJECT_ROOT / "figures"

# 各阶段核心交接文件路径
CLEAN_EXCEL_FILE = OUT_01_DIR / "医疗赔款案例数据_独立清洗后.xlsx"
CLEAN_SUMMARY_JSON = OUT_01_DIR / "01_清洗核查摘要.json"
MODEL_PARAMS_JSON = OUT_02_DIR / "model_params.json"


def ensure_directories() -> None:
    """确保所有标准输出目录存在。"""
    for folder in (
        DATA_RAW_DIR,
        OUT_01_DIR,
        OUT_02_DIR,
        OUT_03_DIR,
        OUT_04_DIR,
        OUT_05_DIR,
        FIGURES_DIR,
    ):
        folder.mkdir(parents=True, exist_ok=True)


# =============================================================================
# 第 2 块：统一随机种子（严格沿用各成员定稿种子，确保结果 100% 可复现）
# =============================================================================
MODEL_SPLIT_SEED = 20261128     # 模块 02：保单级拟合/留出划分与 5 折交叉验证
BASELINE_SIM_SEED = 20261130    # 模块 03 / 04：10,000 人基准年度医疗经历模拟
MC_REPEAT_BASE_SEED = 20261203  # 模块 04：20 次重复模拟起始种子（20261203 ~ 20261222）
MULTI_PORTFOLIO_SEED = 20260501 # 模块 05：2,000 批 × 10,000 人组合模拟
BOOTSTRAP_SEED = 20260599       # 模块 05：组合 VaR / TVaR Bootstrap 置信区间


# =============================================================================
# 第 3 块：统一疾病分类映射（20 个原始疾病大类 → 3 大建模疾病组）
# =============================================================================
DISEASE_GROUPS: dict[str, tuple[str, ...]] = {
    "普通疾病": (
        "其他疾病",
        "消化系统疾病",
        "循环系统疾病",
        "泌尿生殖系统疾病",
        "呼吸系统疾病",
        "肌肉骨骼系统疾病",
        "内分泌与代谢疾病",
        "神经系统疾病",
        "感染性疾病",
        "良性肿瘤",
        "肿瘤(性质待定)",
    ),
    "恶性肿瘤": (
        "恶性肿瘤-甲状腺",
        "恶性肿瘤-乳腺",
        "恶性肿瘤-消化系统",
        "恶性肿瘤-呼吸系统",
        "恶性肿瘤-女性生殖系统",
        "恶性肿瘤-泌尿系统",
        "恶性肿瘤-其他部位",
    ),
    "损伤及外因": (
        "损伤(意外)",
        "中毒及外因",
    ),
}

GROUP_ORDER = ("普通疾病", "恶性肿瘤", "损伤及外因")

# 反向字典：原始疾病标签 -> 所属三大疾病组
DISEASE_TO_GROUP: dict[str, str] = {
    label: group
    for group, labels in DISEASE_GROUPS.items()
    for label in labels
}


# =============================================================================
# 第 4 块：模块 01 内置教师原始字段字典（无外部字典文件时无缝重建一致结果）
# =============================================================================
DEFAULT_FIELD_DICTIONARY: dict[str, str] = {
    "性别": "1-男，2-女",
    "给付类型": "1-正常给付，2-通融（协议）给付",
    "社保类型": "Y-有社保，N-无社保",
    "赔付类型": "一般医疗/特定疾病/重大疾病",
    "原始总费用": "原始医疗总账单费用（社保统筹报销前原始总费用）",
    "社保报销金额": "社保统筹报销费用",
    "实际赔付金额": "保险公司实际赔付金额",
}


# =============================================================================
# 第 5 块：统一模拟参数与保险合同结算条款（全组统一口径）
# =============================================================================
@dataclass(frozen=True)
class SimulationParameters:
    """年度医疗经历基准模拟参数（模块 03 / 04 共用）。"""

    n_insured: int = 10_000           # 单次模拟投保人数
    seed: int = BASELINE_SIM_SEED     # 随机种子
    p_any_claim: float = 0.20         # 年度至少发生一次赔案的概率（显式课堂情景参数）
    scenario_year: int = 2026         # 情景保单年度
    age_min: int = 30                 # 目标投保年龄下限（岁）
    age_max: int = 60                 # 目标投保年龄上限（岁）
    social_insured_rate: float = 0.90 # 有基本医保参保比例


@dataclass(frozen=True)
class SettlementRules:
    """
    基本医保与商业百万医疗保险合同规则（金额单位：人民币元，2020 年价格口径）。

    重要口径说明（已全组统一）：
      - 商业医疗责任互斥分配：恶性肿瘤且药费占比>=35%按药费比例拆入特定药品，其余归重疾；非恶性肿瘤归一般医疗。
      - 重疾护工定额给付：500元/天，按「保单年度累计最多30天、最高15,000元封顶」（模块03/04/05已彻底对齐）。
      - 费用补偿型责任严格满足逐笔守恒：医疗总费用 = 医保支付 + 商业医疗赔款 + 个人自付；定额给付单列。
    """

    # 基本医保结算规则
    basic_ratio: float = 0.80         # 医保目录内费用报销比例
    basic_deductible: float = 0.0     # 医保起付线（简化假设为0）
    basic_cap: float = 500_000.0      # 医保年度支付封顶线

    # 商业保险 · 一般疾病医疗
    general_deductible: float = 10_000.0  # 年度累计免赔额
    general_ratio: float = 1.00           # 经医保后赔付比例
    general_limit: float = 3_000_000.0    # 年度分项限额

    # 商业保险 · 重大疾病医疗
    major_deductible: float = 0.0         # 年度免赔额（0免赔）
    major_ratio: float = 1.00             # 赔付比例
    major_limit: float = 6_000_000.0      # 年度分项限额

    # 商业保险 · 特定药品费用
    drug_deductible: float = 0.0          # 年度免赔额（0免赔）
    drug_ratio: float = 1.00              # 赔付比例
    drug_limit: float = 6_000_000.0       # 年度分项限额

    # 共享限额与未医保结算罚则
    shared_limit: float = 6_000_000.0     # 三类医疗责任年度共享总限额
    no_social_factor: float = 0.60        # 无医保/未经医保结算的商保赔付打折因子

    # 商业保险 · 重疾护工（定额给付，年度累计封顶）
    nursing_daily: float = 500.0          # 日给付标准（元/天）
    nursing_max_days: float = 30.0        # 保单年度累计最高给付天数
    nursing_limit: float = 15_000.0       # 保单年度累计最高给付金额

    # 可选住院津贴（基准方案关闭）
    optional_allowance_enabled: bool = False
    allowance_daily: float = 100.0
    allowance_wait_days: float = 3.0
    allowance_max_days: float = 30.0
    allowance_annual_days: float = 60.0
    allowance_limit: float = 6_000.0


# 模块 03 / 05 共用的就医结构与费用拆分补齐参数
INPATIENT_PROB: dict[str, float] = {
    "普通疾病": 0.55,
    "恶性肿瘤": 0.80,
    "损伤及外因": 0.75,
}
HOSPITAL_DAYS_PARAM: dict[str, tuple[float, float]] = {
    # (期望住院天数, 对数正态 sigma)
    "普通疾病": (7.0, 0.45),
    "恶性肿瘤": (12.0, 0.55),
    "损伤及外因": (9.0, 0.40),
}
INSIDE_SHARE_BETA: dict[str, tuple[float, float]] = {
    # 医保目录内费用占比 Beta(alpha, beta)
    "普通疾病": (8.0, 2.0),
    "恶性肿瘤": (6.0, 2.0),
    "损伤及外因": (7.0, 3.0),
}
DRUG_SHARE_BETA: dict[str, tuple[float, float]] = {
    # 药品费用占总费用比例 Beta(alpha, beta)
    "普通疾病": (2.0, 7.0),
    "恶性肿瘤": (3.0, 4.0),
    "损伤及外因": (3.0, 7.0),
}
SPECIFIC_DRUG_THRESHOLD = 0.35  # 恶性肿瘤赔案药费占比 >= 35% 触发特定药品责任拆分
