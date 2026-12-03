"""
===============================================================================
模块 01：原始赔案数据独立清洗与通胀调整 (s01_data_cleaning.py)
===============================================================================
对应原分工：前置数据基础（医疗赔款案例数据独立清洗）

核心职责：
  1. 读取原始工作簿 data/raw/医疗赔款案例数据(1).xlsx（18,170 笔赔案，13,167 张保单）。
  2. 执行编码核对、年月标准化、重复与主键审计、年龄/社保/住院天数异常标记（保留原值）。
  3. 清洗医保统筹金额（2,149 笔无社保且为空值记为结构性 0；54 笔有社保缺失保留为空），
     计算社保后剩余费用 R = X - M。
  4. 采用国家统计局全国医疗保健类 CPI 链式折算至 2020 年统一价格基期。
  5. 构造频率建模样本、费用建模样本、联合建模明细、保单年度汇总及全部核查表，
     导出并回读校验 outputs/01_clean/医疗赔款案例数据_独立清洗后.xlsx。

输入文件：data/raw/医疗赔款案例数据(1).xlsx
输出文件：
  - outputs/01_clean/医疗赔款案例数据_独立清洗后.xlsx（19 张标准化工作表）
  - outputs/01_clean/01_清洗核查摘要.json（供总览文档与自动对拍使用）
===============================================================================
"""

from __future__ import annotations

from collections import Counter
from hashlib import sha256
import json
from math import ceil, isclose
from pathlib import Path
from tempfile import NamedTemporaryFile
import unicodedata

import numpy as np
import pandas as pd
from openpyxl import Workbook, load_workbook
from openpyxl.cell import WriteOnlyCell
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from src.config import (
    CLEAN_EXCEL_FILE,
    CLEAN_SUMMARY_JSON,
    DEFAULT_FIELD_DICTIONARY,
    RAW_DATA_FILE,
    ensure_directories,
)


# =============================================================================
# 第 1 块：字段常量、业务核查阈值与国家统计局医疗保健 CPI 参数
# =============================================================================
P, C, SEX, AGE, DATE, STAY, PAYTYPE, DIS, GIVE, SOC, X, M, H = (
    "保单序号", "赔案序号", "性别", "年龄", "出险年月", "住院时长_天", "赔付类型",
    "疾病大类", "给付类型", "社保类型", "原始总费用", "社保报销金额", "实际赔付金额",
)
PARTS = tuple(
    "总费用_" + item
    for item in ("门诊费", "床位费", "各种药品费", "治疗费", "手术费", "各种材料器械费", "各种检查化验费", "其他费用")
)
SCHEMA = (P, C, SEX, AGE, DATE, STAY, PAYTYPE, DIS, GIVE, SOC, X, M, H, *PARTS)

SEX_CODES = {1: "男", 2: "女"}
GIVE_CODES = {1: "正常给付", 2: "通融（协议）给付"}
SOC_CODES = {"Y": "有社保", "N": "无社保"}
DICT_CHECK = {
    SEX: "1-男，2-女",
    GIVE: "1-正常给付，2-通融（协议）给付",
    SOC: "Y-有社保，N-无社保",
}

BASE_YEAR = 2020
ANCHOR_YEAR = 2017
BASE_COST_UNIT = "元（按人民币元暂定，原表未明示）"
BASE_COST_ADJ_UNIT = f"{BASE_YEAR}年价格元（币种和单位暂定）"

AGE_MIN, AGE_MAX = 0, 120
LONG_STAY_DAYS = 90
VERY_LONG_STAY_DAYS = 365
TAIL_SHARE = 0.01
SUM_TOL = ceil((len(PARTS) + 1) * 0.5)
LOGIC_TOL = 0
VERIFY_ABS_TOL = 1e-6
VERIFY_REL_TOL = 1e-12

# 国家统计局全国居民消费价格指数（医疗保健类）同比涨幅
SOURCE_NAME = "国家统计局全国居民消费价格指数（医疗保健类）"
CPI_SCOPE = "全国城乡居民医疗保健类商品和服务消费价格。作为课程样本的全国代理。"
CPI = {
    2018: (0.043, "表2", "https://www.stats.gov.cn/sj/zxfb/202302/t20230203_1900241.html?eqid=8941dc25000954ec00000003642fc101"),
    2019: (0.024, "表2", "https://www.stats.gov.cn/sj/zxfb/202302/t20230203_1900640.html"),
    2020: (0.018, "表1", "https://www.stats.gov.cn/sj/zxfb/202302/t20230203_1901004.html"),
    2021: (0.004, "表2", "https://www.stats.gov.cn/sj/zxfb/202302/t20230203_1901393.html"),
}
# 国家医保局城乡居民医保次均住院费用（仅作对照展示，未参与折算）
NHSA = {
    2018: (6577, "https://www.nhsa.gov.cn/art/2019/6/30/art_7_1477.html"),
    2019: (7049, "https://www.nhsa.gov.cn/art/2020/6/24/art_7_3268.html"),
    2020: (7546, "https://www.nhsa.gov.cn/art/2021/6/8/art_7_5232.html"),
    2021: (8023, "https://www.nhsa.gov.cn/art/2022/6/8/art_7_8276.html"),
}
SCENARIOS = {"零增长": 0.00, "低增长": 0.02, "中增长": 0.05, "高增长": 0.08}

YEAR, MONTH, PERIOD = "出险年度", "出险月份", "标准出险年月"
ROW, RID = "原始Excel行号", "原始行标识"
FULL, CONSIST = "完整自然年度标记", "分项一致性状态"
X0, XC, XA = "单次原始医疗费用", "单次清洗医疗费用", "单次通胀调整医疗费用"
MC, R, MA, RA = "社保报销金额_清洗", "社保后剩余费用", "通胀调整社保报销金额", "通胀调整社保后剩余费用"
FREQ, SEV, JOINT = "频率记录纳入标记", "费用主样本适用标记", "联合明细纳入标记"
ISSUE, TAGS = "需复核标记", "复核事项"
COUNT, POLICY_YEAR, GROUP = "赔案次数", [P, YEAR], [P, YEAR, DIS]
AGG_AMOUNTS = {
    X0: "年度原始医疗总费用",
    XC: "年度清洗医疗总费用",
    XA: "年度通胀调整医疗总费用",
    MC: "年度清洗社保报销金额",
    R: "年度社保后剩余费用",
    MA: "年度通胀调整社保报销金额",
    RA: "年度通胀调整社保后剩余费用",
    H: "年度历史实际赔付金额",
}
FLAG = "布尔（TRUE/FALSE）"

FREQUENCY_FIELDS = [
    P, YEAR, COUNT, FULL, "完整年度频率适用标记", "保单年度疾病大类数",
    "涉及疾病大类", "同病类追加赔案件数", "疾病未分类赔案件数",
    "同月多赔案记录数", "同病类多赔案记录数", "重复序号记录数", "待复核记录数",
]
IDENTITY = [RID, ROW, P, C, YEAR, PERIOD, DIS]
MODEL_INSURANCE = [SOC, M, MC, R, MA, RA, "社保金额清洗状态", "社保后剩余可计算标记"]
MODEL_COST = [X0, XC, XA, "医疗费用有效标记", SEV, "通胀费用样本适用标记", "费用备选复核标记"]
TAIL_FLAGS = ["原始费用最高1%标记", "历史赔付最高1%标记"]


class Definitions:
    """记录清洗过程中全部派生字段定义与复核标记规则，自动生成《字段说明》与《清洗日志》。"""

    def __init__(self):
        self.fields: dict[str, tuple[str, str, str]] = {}
        self.rules: dict[str, tuple[str, str, bool]] = {}

    def add(self, frame: pd.DataFrame, field: str, value, unit: str, definition: str, kind: str = "派生"):
        frame[field] = value
        self.fields[field] = (kind, unit, definition)
        return frame[field]

    def flag(self, frame: pd.DataFrame, field: str, value, rule: str, review: bool = True, action: str = "保留原值，提请核查"):
        result = self.add(frame, field, value.fillna(False).astype(bool), FLAG, rule, "标记")
        self.rules[field] = (rule, action, review)
        return result


def _numeric(series: pd.Series) -> pd.Series:
    parsed = pd.to_numeric(series, errors="coerce")
    return parsed.where(np.isfinite(parsed))


# =============================================================================
# 第 2 块：读取原始赔案工作簿与字段字典
# =============================================================================
def read_source_workbook(path: Path):
    """读取唯一符合 21 列原始表头结构的赔案工作表，保留物理行号与 SHA-256。"""
    digest = sha256(path.read_bytes()).hexdigest()
    book = load_workbook(path, read_only=True, data_only=False)
    try:
        candidates = [
            sheet for sheet in book
            if len(header := next(sheet.values, ())) == len(SCHEMA) and set(header) == set(SCHEMA)
        ]
        if len(candidates) != 1:
            raise ValueError(f"工作簿 {book.sheetnames} 中匹配原始结构的表数为 {len(candidates)}")
        sheet = candidates[0]
        records, row_numbers, source_types = [], [], [Counter() for _ in SCHEMA]
        rows = sheet.iter_rows()
        header = [cell.value for cell in next(rows)]
        for row_num, row in enumerate(rows, start=2):
            if all(cell.value is None for cell in row):
                continue
            if any(cell.data_type in {"f", "e"} for cell in row):
                raise ValueError(f"源表第 {row_num} 行存在公式或错误值")
            records.append([cell.value for cell in row])
            row_numbers.append(row_num)
            for counts, cell in zip(source_types, row):
                if cell.value is not None:
                    counts[type(cell.value).__name__] += 1
        raw = pd.DataFrame(records, columns=header, dtype=object)
        return raw, sheet.title, row_numbers, dict(zip(header, source_types)), digest
    finally:
        book.close()


def load_dictionary(path: Path | None) -> tuple[dict[str, str], str]:
    """优先读取外部教师字典 Excel；若未提供则无缝使用 config 内置教师字典。"""
    if path is not None and path.is_file():
        book = load_workbook(path, read_only=True, data_only=True)
        try:
            rows = list(book.active.values)
            if rows[0][:2] != ("理赔字段名称", "说明"):
                raise ValueError("字段说明工作表表头不符合预期")
            metadata = {row[0]: row[1] for row in rows[1:] if row[0]}
            for field, expected in DICT_CHECK.items():
                if metadata.get(field) != expected:
                    raise ValueError(f"字段说明 {field} 编码与程序配置不一致")
            return metadata, path.name
        finally:
            book.close()
    return dict(DEFAULT_FIELD_DICTIONARY), "内置教师字段字典（与原案例2字典一致）"


# =============================================================================
# 第 3 块：基础字段标准化、属性审计、费用核查与 2020 年 CPI 通胀折算
# =============================================================================
def _audit_structure(raw: pd.DataFrame, types: dict) -> pd.DataFrame:
    categories = {P: "标识", C: "标识", SEX: "分类编码", SOC: "分类编码", GIVE: "分类编码", PAYTYPE: "分类标签", DIS: "分类标签", DATE: "年月"}
    rows = []
    for field, values in raw.items():
        present = values.dropna()
        limits = _numeric(present) if field not in categories or field in (P, C, SEX, GIVE) else present
        rows.append((
            field, categories.get(field, "数值"), " / ".join(types[field]), len(values),
            values.isna().sum(), values.isna().mean(), present.nunique(),
            limits.min() if len(limits) else None, limits.max() if len(limits) else None,
        ))
    return pd.DataFrame(rows, columns=["字段", "变量角色", "Excel读入类型", "记录数", "缺失数", "缺失比例", "非缺失不同值数", "最小值", "最大值"])


def _clean_basics(raw: pd.DataFrame, sheet: str, row_numbers: list[int], defs: Definitions) -> pd.DataFrame:
    """标准化编码、出险年月与主键重复标记。"""
    d = raw.copy()
    add, flag = defs.add, defs.flag
    add(d, ROW, row_numbers, "行", "原工作表Excel物理行号，表头为第1行。", "溯源")
    add(d, RID, [f"{sheet}!R{i}" for i in row_numbers], "标识", "原工作表名与物理行号的组合。", "溯源")

    for field, mapping in ((SEX, SEX_CODES), (GIVE, GIVE_CODES), (SOC, SOC_CODES)):
        add(d, field + "说明", d[field].map(mapping), "类别", f"按教师字典解释 {field}。", "标准化")
        flag(d, field + "未识别标记", ~d[field].isin(mapping), "原值缺失或超出教师字典核实的编码。")

    label = d[DATE].astype("string").str.strip()
    valid = label.str.fullmatch(r"[0-9]{4}-(0[1-9]|1[0-2])").fillna(False) & label.str[:4].ne("0000").fillna(False)
    add(d, PERIOD, label.where(valid), "YYYY-MM", "年月精度的ISO文本，不补写具体日期。", "标准化")
    add(d, YEAR, d[PERIOD].str[:4].astype("Int64"), "年", "标准出险年月的四位年份。", "标准化")
    add(d, MONTH, d[PERIOD].str[5:].astype("Int64"), "月", "标准出险年月中1至12的月份。", "标准化")
    add(d, "日期有效标记", valid, FLAG, "原始年月符合YYYY-MM，月份有效。", "标记")
    flag(d, "出险年月无效标记", ~valid, "缺失或无效年月。", action="保留原行，从按年度分组的样本排除")

    # 12 个月均有赔案观测的自然年标记为完整自然年度（2019、2020）
    months_per_year = d.groupby(YEAR)[MONTH].nunique()
    covered_years = months_per_year[months_per_year.eq(12)].index
    add(d, FULL, d[YEAR].isin(covered_years), FLAG, "数据库该年1至12月均观测到赔案。承保暴露未知。", "标记")

    valid_policy = d[P].notna() & d[P].astype("string").str.strip().ne("").fillna(False)
    valid_claim = d[C].notna() & d[C].astype("string").str.strip().ne("").fillna(False)
    flag(d, "标识缺失标记", ~(valid_policy & valid_claim), "赔案序号或保单序号为空或空白。")

    exact_all = raw.duplicated(keep=False)
    repeated = valid_claim & d[C].duplicated(keep=False)
    conflicts = d.loc[valid_claim].drop_duplicates(subset=list(raw.columns))[C].value_counts()
    flag(d, "内容完全重复标记", exact_all, "21个原字段完全相同的组内全部原行。", review=False, action="结合赔案主键确认，完整明细保留全部原行")
    flag(d, "赔案序号重复标记", repeated, "同一非空赔案序号关联多条原行。", review=False, action="检查内容冲突标记和确定重复副本标记")
    flag(d, "赔案序号内容冲突标记", d[C].map(conflicts).gt(1), "同一赔案序号有两种及以上原始字段组合。", action="保留并按记录计数")
    flag(
        d,
        "赔案序号金额冲突标记",
        d[C].map(d.loc[valid_claim, [C, X, M, H]].drop_duplicates()[C].value_counts()).gt(1),
        "同一赔案序号的总费用、医保或历史赔付至少一个字段不同。",
    )
    duplicates = flag(
        d,
        "确定重复副本标记",
        valid_claim & raw.duplicated(keep="first"),
        "非空赔案主键及全部原字段一致。最早Excel行作为建模代表行。",
        review=False,
        action="保留原行，重复副本从建模样本排除",
    )
    add(d, FREQ, valid & valid_policy & valid_claim & ~duplicates, FLAG, "有效年月及非空双键的赔案记录，剔除确定重复副本。", "样本")
    flag(d, "疾病大类缺失标记", d[DIS].isna() | d[DIS].astype("string").str.strip().eq(""), "疾病大类标签缺失。", action="保留在总体次数中")
    flag(
        d,
        "赔付类型字典口径待确认标记",
        ~d[PAYTYPE].isin(["一般医疗保险金", "重大疾病医疗保险金"]),
        "赔付类型的实际标签无法直接对应字典所列一般医疗、特定疾病或重大疾病。",
        review=False,
        action="列入编码口径确认，保留原标签",
    )
    return d


def _audit_attributes(d: pd.DataFrame, defs: Definitions) -> None:
    """审计年龄、性别、社保状态时变与住院时长异常（全部保留原值，仅打标记）。"""
    flag = defs.flag
    age, stay = _numeric(d[AGE]), _numeric(d[STAY])
    flag(d, "年龄格式范围异常标记", age.isna() | age.mod(1).ne(0) | ~age.between(AGE_MIN, AGE_MAX), f"年龄缺失、非整数或不在{AGE_MIN}至{AGE_MAX}岁之间。")

    by_policy = d.groupby(P, dropna=True)
    for field, title in ((SEX, "性别冲突"), (SOC, "社保状态变化"), (AGE, "年龄出现变化")):
        flag(
            d,
            title + "标记",
            by_policy[field].transform("nunique").gt(1),
            f"同一保单观察期内 {field} 有多个非空原值，标记该保单的全部记录。",
            review=field == SEX,
            action="保留原值，核查属性时按记录读取",
        )

    usable = d.loc[d[P].notna() & d["日期有效标记"], [P, PERIOD, YEAR, MONTH, SOC]].copy()
    usable["有效年龄"] = age.where(~d["年龄格式范围异常标记"])
    monthly = usable.groupby([P, PERIOD], sort=True).agg(
        age_min=("有效年龄", "min"),
        age_max=("有效年龄", "max"),
        year=(YEAR, "first"),
        month=(MONTH, "first"),
        social=(SOC, "first"),
        social_n=(SOC, "nunique"),
    )
    monthly["month_seq"] = monthly["year"] * 12 + monthly["month"]
    previous = monthly.groupby(level=0).shift(1)
    gap = monthly["month_seq"] - previous["month_seq"]
    up = monthly["age_max"] - previous["age_min"]
    down = monthly["age_min"] - previous["age_max"]
    idx = pd.MultiIndex.from_frame(d[[P, PERIOD]])
    month_rules = {
        "同月年龄差超一岁标记": (monthly.age_max - monthly.age_min > 1, "同保单同月年龄极差超过1岁。", True),
        "年龄下降标记": (down < 0, "较晚观测月最小年龄低于前一观测月最大年龄。", True),
        "年龄增长过快标记": (up > gap // 12 + 1, "相邻观测月最大可能年龄差超出按月差计算的生日次数上界。", True),
        "年龄增长偏慢标记": (gap.gt(12) & (up < (gap - 1) // 12), "间隔超过12个月，最大可能年龄差小于最少生日次数。", True),
        "跨年年龄变化标记": (monthly.year.ne(previous.year) & gap.notna() & up.notna() & (up.ne(0) | down.ne(0)), "相邻观测月跨自然年且年龄范围包含异值。", False),
        "同月社保状态并存标记": (monthly.social_n.gt(1), "同一保单在同月出现多个非空社保状态。", True),
        "跨月社保状态切换标记": (monthly.social_n.eq(1) & previous.social_n.eq(1) & monthly.social.ne(previous.social), "相邻观测月社保状态不同。", False),
    }
    for field, (values, rule, review) in month_rules.items():
        flag(d, field, pd.Series(values.reindex(idx).array, index=d.index), rule, review=review, action="保留原值，按赔案时点解读")

    flag(d, "住院天数异常标记", stay.isna() | stay.lt(0) | stay.mod(1).ne(0), "住院时长缺失、负数或非整数。")
    flag(d, "零住院天数标记", stay.eq(0), "住院时长为0天，可能对应非住院服务。", review=False, action="保留，并结合就诊类型核查")
    flag(d, "长住院标记", stay.ge(LONG_STAY_DAYS), f"住院时长至少{LONG_STAY_DAYS}天，复核阈值。")
    flag(d, "住院至少一年标记", stay.ge(VERY_LONG_STAY_DAYS), f"住院时长至少{VERY_LONG_STAY_DAYS}天。")
    flag(d, "零住院天数有床位费标记", stay.eq(0) & _numeric(d["总费用_床位费"]).gt(0), "住院时长为0天但床位费为正。")


def _audit_costs(d: pd.DataFrame, defs: Definitions) -> None:
    """核查总费用、八个分项费用、社保统筹报销（构造结构性 0）与社保后剩余费用 R = X - M。"""
    add, flag = defs.add, defs.flag
    x, m, h = (_numeric(d[field]) for field in (X, M, H))
    x_valid = x.ge(0)
    add(d, X0, x, BASE_COST_UNIT, "原始总费用的数值副本，保留零值和负值。")
    add(d, XC, x.where(x_valid), BASE_COST_UNIT, "非负且有效的原始总费用，未修改任何有效原金额。", "清洗")
    add(d, "医疗费用有效标记", x_valid, FLAG, "总医疗费用数值有效且非负。", "标记")
    flag(d, "原始总费用无效标记", ~x_valid, "总费用缺失、格式异常、非有限或为负数。", action="保留原值，清洗总费用留空")
    flag(d, "原始总费用零值标记", x.eq(0), "总费用为0，不纳入正金额拟合样本。", action="保留原值，不纳入正金额拟合样本")

    parts = d[list(PARTS)].apply(_numeric)
    count = parts.notna().sum(axis=1)
    observed = parts.sum(axis=1, min_count=1)
    complete = count.eq(len(PARTS))
    diff = x - observed
    add(d, "可用分项数量", count, "项", "八个分项中存在可解析数值的个数。")
    add(d, "分项完整标记", complete, FLAG, "八个分项均有可解析数值。", "标记")
    add(d, "已观测分项合计", observed, BASE_COST_UNIT, "仅对存在数值的分项求和，无观测时留空。")
    add(d, "完整分项合计", observed.where(complete), BASE_COST_UNIT, "仅在八个分项完整时提供。")
    add(d, "总费用减已观测分项", diff, BASE_COST_UNIT, "总费用减已观测分项合计，仅作诊断。")
    add(d, "总费用减完整分项", diff.where(complete), BASE_COST_UNIT, "总费用减完整分项合计。")
    add(d, "已观测分项相对差额", diff.div(x.where(x.gt(0))), "比例", "已观测分项诊断差额除以正总费用。")
    add(d, "完整分项相对差额", diff.where(complete).div(x.where(x.gt(0))), "比例", "完整分项差额除以正总费用。")
    statuses = np.select(
        [~x_valid | count.eq(0), ~complete, diff.abs().le(SUM_TOL)],
        ["无法评估", "有分项缺失，无法判定", "分项完整，容限内吻合"],
        default="分项完整，差额超容限",
    )
    add(d, CONSIST, statuses, "状态", f"暂按字段名称比较八项与总费用，容限为{SUM_TOL}原金额单位。")
    add(d, "分项业务口径", "互斥和穷尽性待业务确认", "状态", "字典未给出分项口径及空值定义。")
    flag(d, "完整分项差额异常标记", complete & x_valid & diff.abs().gt(SUM_TOL), f"八项齐全且差额超过{SUM_TOL}单位。")
    flag(d, "缺项差额超容限标记", ~complete & x_valid & diff.abs().gt(SUM_TOL), f"分项不全且已观测差额超过{SUM_TOL}单位。")
    flag(d, "负分项费用标记", parts.lt(0).any(axis=1), "任一分项为负，保留原值待核实。")
    flag(d, "分项金额格式异常标记", (d[list(PARTS)].notna() & parts.isna()).any(axis=1), "任一非空分项无法解析为有限数值。")

    # 社保统筹报销清洗：仅 N 且原值缺失按结构性 0 处理；Y 且缺失保持留空
    no, yes = d[SOC].eq("N"), d[SOC].eq("Y")
    structural = no & d[M].isna()
    over = m.gt(x + LOGIC_TOL) & x_valid
    bad_m = m.lt(0) | over | (no & m.gt(0)) | ~(no | yes) | (d[M].notna() & m.isna())
    add(
        d,
        "社保状态与原金额组合",
        np.select(
            [~(no | yes), d[M].notna() & m.isna(), m.lt(0), structural, no & m.eq(0), no & m.gt(0), yes & d[M].isna(), yes & m.eq(0), yes & over, yes & m.gt(0)],
            ["状态未识别", "金额格式异常", "金额为负", "无社保且缺失", "无社保且为0", "无社保但为正", "有社保但缺失", "有社保但为0", "有社保且超总费用", "有社保且为正"],
            default="其他待核查",
        ),
        "状态",
        "按原始社保状态及原报销金额分类。",
    )
    flag(d, "社保结构性零值标记", structural, "无社保(N)且原统筹报销为空，在清洗字段推定为结构性0。", review=False, action="仅在清洗字段填0，保留原空值")
    for field, values, rule in (
        ("有社保报销缺失标记", yes & d[M].isna(), "有社保(Y)但缺少报销金额。"),
        ("无社保正报销标记", no & m.gt(0), "无社保(N)却存在正统筹报销。"),
        ("社保报销负值标记", m.lt(0), "原医保统筹报销金额为负。"),
        ("社保报销超总费用标记", over, "原医保统筹报销金额高于有效总费用。"),
        ("社保报销格式异常标记", d[M].notna() & m.isna(), "原医保统筹报销字段不可解析。"),
    ):
        flag(d, field, values, rule, action="保留原值，清洗后的医保金额和剩余费用留空")
    flag(d, "有社保零报销标记", yes & m.eq(0), "有社保(Y)且实际记录报销为0。", review=False, action="保留有效观测0")

    clean_m = m.mask(structural, 0).where(~bad_m)
    add(d, MC, clean_m, BASE_COST_UNIT, "有效原医保统筹金额或按规则推定的结构性0。", "清洗")
    add(
        d,
        "社保金额清洗状态",
        np.select([structural, bad_m, m.isna(), m.eq(0)], ["结构性零值", "逻辑或格式可疑，清洗值留空", "原金额缺失，清洗值留空", "保留观测0"], default="保留观测金额"),
        "状态",
        "记录原医保字段的处理方式。",
        "清洗",
    )
    residual = (d[XC] - d[MC]).where(d[MC].le(d[XC]))
    add(d, R, residual, BASE_COST_UNIT, "有效清洗总费用减有效清洗社保金额。")
    add(d, "社保后剩余可计算标记", residual.notna(), FLAG, "总费用和社保金额均有效并满足结算顺序。", "标记")

    flag(d, "历史赔付金额无效标记", h.isna() | h.lt(0), "原历史赔付缺失或为负。")
    flag(d, "历史赔付负值标记", h.lt(0), "原历史赔付金额为负。")
    flag(d, "历史赔付超总费用标记", x_valid & h.gt(x + LOGIC_TOL), "原历史实际赔付超过总费用。")
    flag(d, "历史赔付超社保后剩余标记", h.gt(residual + LOGIC_TOL), "原历史实际赔付超过可计算的社保后剩余。")
    flag(d, "社保与历史赔付合计超总费用标记", residual.notna() & (clean_m + h).gt(x + LOGIC_TOL), "有效医保与历史赔付之和超过总费用。")

    ratios = {
        "社保报销占总费用比例": clean_m.div(x.where(x.gt(0))),
        "社保后剩余占总费用比例": residual.div(x.where(x.gt(0))),
        "历史赔付占总费用比例": h.where(h.ge(0)).div(x.where(x.gt(0))),
        "历史赔付占社保后剩余比例": h.where(h.ge(0)).div(residual.where(residual.gt(0))),
        **{name + "占比": parts[name].div(x.where(x.gt(0))) for name in PARTS},
    }
    for name, values in ratios.items():
        add(d, name, values, "比例", f"辅助比例指标：{name}。")
    flag(d, "金额比例越界标记", pd.DataFrame(ratios).lt(0).any(axis=1) | pd.DataFrame(ratios).gt(1).any(axis=1), "至少一个辅助比例越界。")


def _apply_inflation(d: pd.DataFrame, defs: Definitions) -> pd.DataFrame:
    """按国家统计局医疗保健 CPI 链式折算至 2020 年统一价格水平。"""
    ordered = sorted(CPI)
    chain = pd.Series({y: 1.0 + CPI[y][0] for y in ordered}).cumprod() * 100.0
    factors = chain.at[BASE_YEAR] / chain

    add = defs.add
    add(d, "医疗保健CPI上年等于100", d[YEAR].map({y: (1 + CPI[y][0]) * 100 for y in ordered}), "指数", "国家统计局公告的年度医疗保健CPI。")
    add(d, "医疗保健CPI累计指数", d[YEAR].map(chain), "指数", f"以{ANCHOR_YEAR}年=100链乘年度CPI。")
    add(d, "医疗通胀调整因子", d[YEAR].map(factors), "倍", "基期累计医疗保健CPI除以出险年度累计CPI。")
    add(d, "价格基期", pd.Series(BASE_YEAR, index=d.index).where(d["医疗通胀调整因子"].notna()), "年", "调整后费用采用的基期年份。")
    add(d, "通胀因子来源", d[YEAR].map({y: SOURCE_NAME for y in ordered}), "来源", "国家统计局年度统计公报。")
    add(d, "通胀因子适用范围", d[YEAR].map({y: "全国年度CPI代理，赔案地区未知" for y in ordered}), "说明", "全国医疗保健类价格代理。")
    for nominal, adjusted in ((XC, XA), (MC, MA), (R, RA)):
        add(d, adjusted, d[nominal] * d["医疗通胀调整因子"], BASE_COST_ADJ_UNIT, f"{nominal}乘同年通胀折算因子。")
    defs.flag(d, "通胀因子缺失标记", d["日期有效标记"] & d["医疗通胀调整因子"].isna(), "出险年月有效但缺少对应年度CPI。", action="保留名义金额")

    rows = []
    for year in ordered:
        rate, loc, url = CPI[year]
        rows.append(("采用的代理指数", SOURCE_NAME, year, "国家统计局", "中国全国城乡", CPI_SCOPE, "上年=100", (1 + rate) * 100, "指数", rate, chain.at[year], BASE_YEAR, factors.at[year], f"统计公报{loc}全国栏。", url))
        avg, n_url = NHSA[year]
        rows.append(("未采用的候选", "城乡居民医保次均住院费用", year, "国家医疗保障局", "中国全国", "全国居民医保次均住院费用。", "无", avg, "元/住院人次", None, None, None, None, "混杂病种、利用率和政策因素。", n_url))
    for name, rate in SCENARIOS.items():
        for year in ordered:
            rows.append(("假设情景", name, year, "课程情景假设", "无指定地区", "常数年趋势敏感性假设。", "恒定年增长率", rate, "比例", rate, None, BASE_YEAR, (1 + rate) ** (BASE_YEAR - year), "仅供对照，未用于调整金额。", None))
    return pd.DataFrame(rows, columns=[
        "项目类型", "指数或情景", "统计年度", "发布机构", "地理范围", "指标定义", "原指数基期",
        "公布值或假设值", "原值单位", "同比或情景年增长率", "累计指数（2017=100）", "价格基期", "折算因子", "适用性与选择依据", "来源链接",
    ])


# =============================================================================
# 第 4 块：构造建模样本、保单年度汇总与内部一致性校验
# =============================================================================
def _mark_tail_and_samples(d: pd.DataFrame, defs: Definitions) -> None:
    flag, add = defs.flag, defs.add
    for field, label in ((X, "原始费用"), (H, "历史赔付")):
        amount = _numeric(d[field])
        ranked = amount.dropna().sort_values(ascending=False, kind="stable")
        k = ceil(len(ranked) * TAIL_SHARE)
        cutoff = ranked.iloc[k - 1] if k else np.nan
        add(d, label + "最高1%核查门槛", cutoff, BASE_COST_UNIT, f"降序第ceil(n×{TAIL_SHARE:.0%})笔金额。")
        add(d, label + "降序名次", amount.rank(ascending=False, method="min").astype("Int64"), "位", "按源金额降序最小名次。")
        flag(d, label + "最高1%标记", amount.ge(cutoff), f"金额进入最高{TAIL_SHARE:.0%}。", action="保留并核对账单")

    add(d, SEV, d[XC].gt(0) & ~d["确定重复副本标记"], FLAG, "总费用为正且有效，排除重复副本。", "样本")
    add(d, "通胀费用样本适用标记", d[SEV] & d[XA].notna(), FLAG, "进入费用主样本且有可用调整费用。", "样本")
    add(d, "费用备选复核标记", d[SEV] & d[["完整分项差额异常标记", "缺项差额超容限标记", "赔案序号金额冲突标记", "社保报销超总费用标记"]].any(axis=1), FLAG, "主样本内备选复核子集。", "样本")
    add(d, JOINT, d[FREQ], FLAG, "纳入保单年度正次数联合明细。", "样本")
    review = [field for field, (_, _, required) in defs.rules.items() if required]
    add(d, ISSUE, d[review].any(axis=1), FLAG, "命中任一记录级复核规则。", "标记")
    add(d, TAGS, ["、".join(field.removesuffix("标记") for field, v in zip(review, row) if v) for row in d[review].itertuples(index=False, name=None)], "说明", "待复核事项清单。")


def _make_indicators_and_summaries(d: pd.DataFrame, defs: Definitions):
    add, flag = defs.add, defs.flag
    f = d.loc[d[FREQ]].copy()
    for keys, field, definition in (
        ([P], "保单观察期赔案次数", "同一保单全观察期记录数。"),
        (POLICY_YEAR, "保单年度赔案次数", "同一保单年度记录数。"),
        (GROUP, "保单年度同病类赔案次数", "同一保单年度同疾病大类记录数。"),
        ([P, DIS], "保单观察期同病类赔案次数", "同一保单全期同疾病大类记录数。"),
        ([P, PERIOD], "保单同月赔案次数", "同一保单同月记录数。"),
    ):
        values = f.groupby(keys, dropna=False)[RID].transform("size")
        if DIS in keys:
            values = values.where(~f["疾病大类缺失标记"])
        add(d, field, values.reindex(d.index).astype("Int64"), "笔", definition)

    add(d, "保单年度疾病大类数", f.groupby(POLICY_YEAR)[DIS].transform("nunique").reindex(d.index).astype("Int64"), "类", "保单年度内不同疾病大类数。")
    add(d, "保单年度同病类追加次数", (d["保单年度同病类赔案次数"] - 1).clip(lower=0), "笔", "同保单年度同病类次数减1。")
    for field, col, rule in (
        ("保单观察期多赔案标记", "保单观察期赔案次数", "同一保单观察期有多笔赔案。"),
        ("保单同月多赔案标记", "保单同月赔案次数", "同一保单同月有多笔赔案。"),
        ("保单年度同病类多赔案标记", "保单年度同病类赔案次数", "同一保单年度同病类有多笔赔案。"),
        ("保单观察期同病类多赔案标记", "保单观察期同病类赔案次数", "同一保单全期同病类有多笔赔案。"),
    ):
        flag(d, field, d[col].gt(1), rule, review=False, action="保留并标记多赔案")

    f = d.loc[d[FREQ]].copy()

    def _summarize(keys: list[str]) -> pd.DataFrame:
        g = f.groupby(keys, dropna=False, sort=True)
        out = pd.DataFrame(index=g.size().index)
        add(out, COUNT, g.size(), "笔", "组内有效赔案记录数。")
        add(out, FULL, g[FULL].first(), FLAG, defs.fields[FULL][2], "标记")
        add(out, "完整年度频率适用标记", out[FULL] & out[COUNT].gt(0), FLAG, "完整自然年度有赔案组。", "样本")
        add(out, "保单年度疾病大类数", g["保单年度疾病大类数"].first(), "类", defs.fields["保单年度疾病大类数"][2])
        if DIS not in keys:
            add(out, "涉及疾病大类", g[DIS].agg(lambda grp: "、".join(sorted(set(grp.dropna())))), "类别清单", "年度内涉及疾病大类。")
        base_cnt = g["疾病大类缺失标记"].sum()
        additions = (out[COUNT] - 1).clip(lower=0).where(base_cnt.eq(0), 0) if DIS in keys else (out[COUNT] - base_cnt - out["保单年度疾病大类数"]).clip(lower=0)
        add(out, "同病类追加赔案件数", additions, "笔", "各病类超出首笔的追加件数。")
        add(out, "疾病未分类赔案件数", base_cnt, "笔", "无原始疾病大类赔案件数。")
        for c_field, f_name in {
            "同月多赔案记录数": "保单同月多赔案标记",
            "同病类多赔案记录数": "保单年度同病类多赔案标记",
            "重复序号记录数": "赔案序号重复标记",
            "待复核记录数": ISSUE,
            "分项完整记录数": "分项完整标记",
            "结构性零值记录数": "社保结构性零值标记",
        }.items():
            add(out, c_field, g[f_name].sum(), "笔", f"组内 {f_name} 计数。")
        out[ISSUE] = out["待复核记录数"].gt(0)
        for claim_field, annual_field in AGG_AMOUNTS.items():
            amounts = _numeric(f[claim_field]).where(lambda s: s.ge(0)) if claim_field == H else f[claim_field]
            calc = amounts.groupby([f[k] for k in keys], dropna=False, sort=True)
            unit = BASE_COST_ADJ_UNIT if claim_field in (XA, MA, RA) else BASE_COST_UNIT
            add(out, annual_field, calc.sum(min_count=1), unit, f"组内 {claim_field} 可用值合计。")
            add(out, annual_field + "可用笔数", calc.count(), "笔", f"{annual_field} 可用笔数。")
            add(out, annual_field + "完整标记", out[annual_field + "可用笔数"].eq(out[COUNT]), FLAG, f"{annual_field} 全部可用标记。", "标记")
        return out.reset_index()

    annual = _summarize(POLICY_YEAR)
    disease = _summarize(GROUP)

    legal = [IDENTITY, [FULL, STAY, PAYTYPE, GIVE], MODEL_COST, MODEL_INSURANCE, [H, "医疗通胀调整因子", "价格基期", CONSIST, *TAIL_FLAGS, ISSUE, TAGS]]
    severity = d.loc[d[SEV], sum(legal, [])].copy()
    base = f[sum(legal, []) + ["保单年度赔案次数", "保单年度同病类赔案次数", JOINT]]
    ann_fields = [*POLICY_YEAR, *AGG_AMOUNTS.values(), "年度清洗医疗总费用完整标记", "年度社保后剩余费用完整标记"]
    joint = base.merge(annual[ann_fields], on=POLICY_YEAR, how="left", validate="many_to_one")
    joint = joint.sort_values([P, YEAR, PERIOD, ROW], kind="stable").reset_index(drop=True)
    for field, caption in ((XC, "截至当月累计清洗医疗费用"), (XA, "截至当月累计调整医疗费用")):
        by_m = joint.groupby([*POLICY_YEAR, PERIOD], sort=True)[field]
        monthly = by_m.agg(available="count", records="size")
        running = by_m.sum(min_count=1).fillna(0).groupby(level=[0, 1]).cumsum()
        totals = monthly.groupby(level=[0, 1]).cumsum()
        mat = pd.MultiIndex.from_frame(joint[[*POLICY_YEAR, PERIOD]])
        add(joint, caption, running.where(totals["available"].gt(0)).reindex(mat).to_numpy(), BASE_COST_UNIT if field == XC else BASE_COST_ADJ_UNIT, f"截至出险月末累计 {field}。")
        add(joint, caption + "完整标记", totals["records"].eq(totals["available"]).reindex(mat).to_numpy(), FLAG, "截至月末各笔金额完整。", "标记")
    return annual, disease, severity, joint


def _validate_cleaning(raw, d, annual, disease, severity, joint, tail, defs, factors) -> pd.DataFrame:
    """运行清洗内部一致性断言（恒等式、通胀链、次数平衡、分组合计）。"""
    results = []

    def check(name: str, passed: bool, evidence):
        if not passed:
            raise AssertionError(f"模块 01 质量校验失败：{name} ({evidence})")
        results.append((name, "通过", str(evidence)))

    check("逐字段保留原值", d[list(raw)].equals(raw), f"{len(raw):,}行 × {len(raw.columns)}列")
    check("原始行标识唯一", d[RID].is_unique, d[RID].nunique())
    check("保单标识数量", d[P].nunique() == raw[P].nunique(), d[P].nunique())
    check(
        "有效医保金额零填适用性",
        d.loc[d["社保结构性零值标记"], MC].eq(0).all()
        and (d["社保结构性零值标记"] == (raw[SOC].eq("N") & raw[M].isna())).all()
        and d.loc[d["有社保报销缺失标记"], MC].isna().all(),
        f"结构性零值 {d['社保结构性零值标记'].sum()}，有社保缺失 {d['有社保报销缺失标记'].sum()}",
    )
    check("社保后名义金额恒等式", np.allclose(d.loc[d[R].notna(), XC], d.loc[d[R].notna(), MC] + d.loc[d[R].notna(), R], atol=VERIFY_ABS_TOL, rtol=VERIFY_REL_TOL), d[R].notna().sum())
    check("社保后调整金额恒等式", np.allclose(d.loc[d[RA].notna(), XA], d.loc[d[RA].notna(), MA] + d.loc[d[RA].notna(), RA], atol=VERIFY_ABS_TOL, rtol=VERIFY_REL_TOL), d[RA].notna().sum())
    check("频率与联合明细平衡", annual[COUNT].sum() == disease[COUNT].sum() == len(joint) == int(d[FREQ].sum()), f"{len(annual)}保单年度，{len(disease)}疾病组，{len(joint)}笔")
    check("费用样本规则", len(severity) == d[SEV].sum() and severity[XC].gt(0).all(), len(severity))
    check("最高1%并集", len(tail) == d[TAIL_FLAGS].any(axis=1).sum() and tail[RID].is_unique, f"{len(tail)}笔")
    return pd.DataFrame(results, columns=["验证项目", "结果", "验证明细"])


# =============================================================================
# 第 5 块：流式写出格式化 19 表 Excel 并回读核查
# =============================================================================
def _display_width(value) -> int:
    return sum(2 if unicodedata.east_asian_width(ch) in "FWA" else 1 for ch in str(value))


def _export_and_verify_excel(tables: dict[str, pd.DataFrame], catalog: pd.DataFrame, output: Path) -> None:
    book = Workbook(write_only=True)
    headers_font = Font(name="Microsoft YaHei", bold=True, color="FFFFFF", size=10)
    header_fill = PatternFill("solid", fgColor="24466A")
    money_fmt = '#,##0.00;[Red]-#,##0.00;0.00'
    format_units = dict(zip(catalog["字段"], catalog["单位或格式"]))
    audit_names = {"数据概况", "原始字段概况", "编码核对", "缺失值统计", "通胀因子与情景", "清洗日志", "参考版差异核查", "质量验证", "字段说明"}

    for name, frame in tables.items():
        sheet = book.create_sheet(name)
        sheet.sheet_view.showGridLines = False
        sheet.freeze_panes = "C2" if name in {"清洗后赔案明细", "联合建模明细", "费用建模样本"} else "A2"
        sheet.row_dimensions[1].height = 32
        sheet.auto_filter.ref = f"A1:{get_column_letter(len(frame.columns))}{len(frame) + 1}"

        formatted_cols = []
        for i, field in enumerate(frame.columns, 1):
            unit = format_units.get(field, "")
            width = max([_display_width(field) + 4, 14] + ([_display_width(v) + 2 for v in frame[field].dropna().head(100) if isinstance(v, str)] if name in audit_names else []))
            sheet.column_dimensions[get_column_letter(i)].width = min(72 if name in audit_names else 48, width)
            style = "0.00%" if unit == "比例" else "0.000000" if unit == "倍" else "0.0000" if unit == "指数" else money_fmt if unit in {BASE_COST_UNIT, BASE_COST_ADJ_UNIT} else None
            formatted_cols.append(style)

        header_row = []
        for field in frame.columns:
            cell = WriteOnlyCell(sheet, value=field)
            cell.font, cell.fill = headers_font, header_fill
            cell.alignment = Alignment(vertical="center", horizontal="center", wrap_text=True)
            header_row.append(cell)
        sheet.append(header_row)

        for row in frame.itertuples(index=False, name=None):
            out_row = []
            for value, fmt in zip(row, formatted_cols):
                if pd.isna(value) or (isinstance(value, str) and value == ""):
                    out_row.append(None)
                    continue
                if isinstance(value, np.generic):
                    value = value.item()
                needs_text = isinstance(value, str) and value.startswith(("=", "#"))
                if (fmt and isinstance(value, (int, float)) and not isinstance(value, bool)) or needs_text:
                    cell = WriteOnlyCell(sheet, value=value)
                    if fmt:
                        cell.number_format = fmt
                    if needs_text:
                        cell.data_type = "s"
                    out_row.append(cell)
                else:
                    out_row.append(value)
            sheet.append(out_row)

    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, suffix=".xlsx", delete=False) as tmp:
        temp_path = Path(tmp.name)
    try:
        book.save(temp_path)
        # 回读核查表名、表头与行数
        rb = load_workbook(temp_path, read_only=True, data_only=False)
        try:
            assert rb.sheetnames == list(tables), "工作表清单不匹配"
            for name, tbl in tables.items():
                stream = rb[name].iter_rows(max_col=len(tbl.columns), values_only=True)
                assert next(stream) == tuple(tbl.columns), f"{name} 表头不匹配"
                n_rows = sum(1 for _ in stream)
                assert n_rows == len(tbl), f"{name} 行数不匹配: {n_rows} / {len(tbl)}"
        finally:
            rb.close()
        temp_path.replace(output)
    finally:
        temp_path.unlink(missing_ok=True)


# =============================================================================
# 第 6 块：对外主入口 run_cleaning()
# =============================================================================
def run_cleaning(
    raw_path: Path = RAW_DATA_FILE,
    output_path: Path = CLEAN_EXCEL_FILE,
    dict_path: Path | None = None,
) -> dict:
    """从原始赔案 Excel 执行全套清洗与通胀调整，输出 19 表工作簿与核查摘要 JSON。"""
    ensure_directories()
    raw, sheet, row_numbers, types, digest = read_source_workbook(raw_path)
    metadata, dict_name = load_dictionary(dict_path)
    defs = Definitions()

    d = _clean_basics(raw, sheet, row_numbers, defs)
    _audit_attributes(d, defs)
    _audit_costs(d, defs)
    factors = _apply_inflation(d, defs)
    _mark_tail_and_samples(d, defs)
    annual, disease, severity, joint = _make_indicators_and_summaries(d, defs)
    tail = d.loc[d[TAIL_FLAGS].any(axis=1)].sort_values([X0, H, ROW], ascending=[False, False, True])
    checks = _validate_cleaning(raw, d, annual, disease, severity, joint, tail, defs, factors)

    # 汇总表与辅助诊断表
    cov_rows = []
    for yr, grp in d.groupby(YEAR, dropna=False, sort=True):
        obs_m = sorted(grp[MONTH].dropna().unique())
        cov_rows.append((
            yr, "、".join(f"{m:02d}" for m in obs_m), len(obs_m), len(obs_m) == 12,
            len(grp), grp[P].nunique(), len(annual.loc[annual[YEAR].eq(yr)]),
            len(disease.loc[disease[YEAR].eq(yr)]), int(grp[SEV].sum()),
            grp[X0].sum(min_count=1), grp[XA].sum(min_count=1),
        ))
    coverage = pd.DataFrame(cov_rows, columns=[
        YEAR, "观测月份", "覆盖月数", FULL, "原始赔案记录数", "不同保单数",
        "保单年度组数", "保单年度疾病组数", "费用主样本记录数", "年度原始费用合计", "年度调整费用合计",
    ])

    start, end = d[PERIOD].min(), d[PERIOD].max()
    observed = d[PERIOD].nunique()
    summary_df = pd.DataFrame([
        ("原始文件", raw_path.name), ("原始工作表", sheet), ("源文件SHA-256", digest),
        ("字段说明来源", dict_name), ("原始字段数量", len(raw.columns)),
        ("原始记录数", len(raw)), ("不同保单数", raw[P].nunique()), ("不同赔案序号数", raw[C].nunique()),
        ("首个观测月", start), ("最后观测月", end), ("实际观测月数", observed),
        ("金额单位", BASE_COST_UNIT), ("价格基期", f"{BASE_YEAR}年价格（全国医疗保健CPI）"),
    ], columns=["项目", "取值"])

    coding_rows = []
    for field, mapping in ((SEX, SEX_CODES), (SOC, SOC_CODES), (GIVE, GIVE_CODES), (PAYTYPE, {}), (DIS, {})):
        for val, cnt in d[field].value_counts(dropna=False).items():
            coding_rows.append((field, val, mapping.get(val, "保留原标签"), cnt, metadata.get(field), "已核查"))
    coding_df = pd.DataFrame(coding_rows, columns=["字段", "观测编码或标签", "解释", "记录数", "字典原文", "核查结论"])

    miss_rows = [
        ("全表", "全部", f, {M: MC, DATE: PERIOD, X: XC}.get(f, f), len(raw), int(raw[f].isna().sum()), float(raw[f].isna().mean()), int(d[{M: MC, DATE: PERIOD, X: XC}.get(f, f)].isna().sum()), float(d[{M: MC, DATE: PERIOD, X: XC}.get(f, f)].isna().mean()), "保留原值，仅无社保报销缺失推定为0")
        for f in raw.columns
    ]
    missing_df = pd.DataFrame(miss_rows, columns=["分组", "组别", "原始字段", "清洗后对应字段", "记录数", "原始缺失数", "原始缺失比例", "清洗后缺失数", "清洗后缺失比例", "处理口径"])
    logs_df = pd.DataFrame([(name, int(d[name].sum()), rule, act) for name, (rule, act, _) in defs.rules.items()], columns=["检查项目", "涉及记录数", "识别或处理规则", "处理结果"])
    ref_df = pd.DataFrame([("独立运行", None, None, 0, 0, 0, 0, 0, "未指定外部教师参考表")], columns=["比较层级", "独立字段", "参考字段", "对齐数", "相同数", "差异数", "仅独立版有", "仅参考版有", "说明"])

    tables = {
        "年度覆盖": coverage,
        "频率建模样本": annual[FREQUENCY_FIELDS],
        "费用建模样本": severity,
        "联合建模明细": joint,
        "保单年度汇总": annual,
        "保单年度疾病汇总": disease,
        "清洗后赔案明细": d[[RID, ROW, *[c for c in d if c not in (RID, ROW)]]],
        "异常待核查明细": d.loc[d[ISSUE], [*IDENTITY, TAGS, X, H, M, MC, R, STAY, CONSIST, *[n for n, (_, _, rev) in defs.rules.items() if rev]]],
        "最高1%赔案核查": tail[[*IDENTITY, X, H, *TAIL_FLAGS, "原始费用降序名次", "历史赔付降序名次", STAY, PAYTYPE, GIVE, SOC, M, MC, R, CONSIST, TAGS]],
        "通胀因子与情景": factors,
        "数据概况": summary_df,
        "原始字段概况": _audit_structure(raw, types),
        "编码核对": coding_df,
        "缺失值统计": missing_df,
        "清洗日志": logs_df,
        "质量验证": checks,
        "参考版差异核查": ref_df,
        "原始数据": raw,
    }

    # 生成字段说明表
    cat_rows = []
    seen_fields: dict[str, list[str]] = {}
    for tname, tbl in tables.items():
        for col in tbl.columns:
            seen_fields.setdefault(col, []).append(tname)
    for col, uses in seen_fields.items():
        if col in defs.fields:
            kind, unit, desc = defs.fields[col]
        elif col in raw.columns:
            kind, unit, desc = "原始", BASE_COST_UNIT if col in (X, M, H, *PARTS) else "原始", metadata.get(col, "原始字段")
        else:
            kind, unit, desc = "核查元数据", "说明", col
        cat_rows.append(("、".join(uses), col, kind, unit, desc))
    catalog = pd.DataFrame(cat_rows, columns=["工作表", "字段", "类型", "单位或格式", "定义及使用说明"])
    tables["字段说明"] = catalog

    _export_and_verify_excel(tables, catalog, output_path)

    # 输出轻量核查摘要 JSON
    clean_summary = {
        "raw_file": raw_path.name,
        "raw_sha256": digest,
        "n_claims": int(len(raw)),
        "n_policies": int(raw[P].nunique()),
        "n_policy_years_all": int(len(annual)),
        "n_policy_years_full": int(annual["完整年度频率适用标记"].sum()),
        "n_disease_groups_full": int(disease["完整年度频率适用标记"].sum()),
        "n_severity_claims": int(len(severity)),
        "n_structural_zero_medicare": int(d["社保结构性零值标记"].sum()),
        "n_missing_medicare_with_social": int(d["有社保报销缺失标记"].sum()),
        "total_nominal_cost": float(d[XC].sum()),
        "total_adjusted_cost_2020": float(d[XA].sum()),
        "total_clean_medicare": float(d[MC].sum()),
        "total_nominal_residual": float(d[R].sum()),
        "total_adjusted_residual_2020": float(d[RA].sum()),
        "total_historical_paid": float(_numeric(d[H]).sum()),
        "price_base_year": BASE_YEAR,
        "sheet_counts": {k: int(len(v)) for k, v in tables.items()},
    }
    CLEAN_SUMMARY_JSON.write_text(json.dumps(clean_summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[01 清洗完成] 共 {clean_summary['n_claims']:,} 笔赔案 / {clean_summary['n_policies']:,} 张保单，完整年度 {clean_summary['n_policy_years_full']:,} 组 -> {output_path.name}")
    return clean_summary


if __name__ == "__main__":
    run_cleaning()
