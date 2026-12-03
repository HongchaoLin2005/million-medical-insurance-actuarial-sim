"""
===============================================================================
百万医疗保险精算模拟与三方费用分摊 · 全流程一键运行入口 (run_all.py)
===============================================================================
用法示例：
  1) 一键全量重跑（原始数据 -> 01清洗 -> 02建模 -> 03模拟结算 -> 04定价敏感性 -> 05尾部与设计）：
     python run_all.py

  2) 仅运行指定步骤（例如跳过已生成的 01 清洗表）：
     python run_all.py --steps 02 03 04 05
===============================================================================
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

# 确保无论从哪个目录执行都能正确导入 src.*
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.s01_data_cleaning import run_cleaning
from src.s02_severity_model import run_modeling
from src.s03_simulation_settlement import run_simulation_module
from src.s04_pricing_sensitivity import run_pricing_module
from src.s05_tail_risk_design import run_tail_risk_module


ALL_STEPS = ("01", "02", "03", "04", "05")

STEP_REGISTRY = {
    "01": ("模块 01：原始赔案独立清洗与 2020 通胀调整", run_cleaning),
    "02": ("模块 02：三类疾病频率与费用分布建模", run_modeling),
    "03": ("模块 03：10,000 人年度模拟与三方结算", run_simulation_module),
    "04": ("模块 04：纯保费估计、20 次稳定性与 14 套条款敏感性", run_pricing_module),
    "05": ("模块 05：2,000 批尾部风险、压力测试与产品设计权衡", run_tail_risk_module),
}


def main() -> None:
    parser = argparse.ArgumentParser(description="百万医疗保险精算模拟整合代码库 · 全流程一键运行")
    parser.add_argument(
        "--steps",
        nargs="+",
        choices=ALL_STEPS,
        default=list(ALL_STEPS),
        help="选择要执行的步骤（默认按顺序执行全部步骤）",
    )
    args = parser.parse_args()

    t_total = time.time()
    print("=" * 88)
    print("百万医疗保险精算模拟整合代码库 · 启动执行")
    print(f"执行步骤：{' -> '.join(args.steps)}")
    print("=" * 88)

    for step in args.steps:
        title, fn = STEP_REGISTRY[step]
        print(f"\n>>> [{step}] {title}", flush=True)
        t0 = time.time()
        fn()
        print(f"    完成，耗时 {time.time() - t0:.2f}s", flush=True)

    print("\n" + "=" * 88)
    print(f"全部指定步骤执行完毕！总耗时 {time.time() - t_total:.2f}s")
    print("=" * 88)


if __name__ == "__main__":
    main()
