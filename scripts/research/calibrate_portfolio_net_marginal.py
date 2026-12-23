"""组合净边际默认值校准入口。

功能:
    读取真实候选池、因子仓库与共享 A 股行情，在 ADMISSION_CUTOFF_DATE 前
    执行时间分块审计，并复用生产组合评估实现输出 JSON/Markdown 摘要。
入参:
    命令行可选覆盖仓库、候选池、warehouse、qlib_data 与报告路径。
出参:
    生成精简 JSON 与 Markdown 校准报告；样本不足时 fail-closed 保持默认。
边界:
    所有真实数据只读，不写候选池、warehouse、Qlib 数据或缓存。
异常:
    数据读取失败时记录为 data_unavailable 并按保守策略保持默认值。
注意:
    默认成本档位固定 25/50bp，网格额外报告 75bp 压力敏感性。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from qlworks.evaluation.portfolio_calibration import (  # noqa: E402
    run_calibration,
    write_calibration_reports,
)
from qlworks.pipeline_config import (  # noqa: E402
    ADMISSION_CUTOFF_DATE,
    INSTRUMENTS,
)


def _parse_args() -> argparse.Namespace:
    """解析校准命令行参数。

    入参: 无。
    出参: argparse.Namespace。
    边界: 路径默认指向仓库标准只读数据与 docs/reports 输出目录。
    异常: 非法参数由 argparse 抛出 SystemExit。
    注意: 不提供写入真实数据目录的默认值。
    """
    parser = argparse.ArgumentParser(
        description="基于真实候选池校准组合净边际默认阈值与覆盖率下限"
    )
    parser.add_argument("--repo-root", default=str(PROJECT_ROOT))
    parser.add_argument("--qlib-data-dir", default=None)
    parser.add_argument("--candidate-pool", default=None)
    parser.add_argument("--warehouse-root", default=None)
    parser.add_argument("--instruments", default=INSTRUMENTS)
    parser.add_argument("--cutoff-date", default=ADMISSION_CUTOFF_DATE)
    parser.add_argument("--json-out", default=None)
    parser.add_argument("--markdown-out", default=None)
    return parser.parse_args()


def main() -> int:
    """执行校准并写出摘要报告。

    入参: 无，读取命令行参数。
    出参: 进程退出码；成功写出报告返回 0。
    边界: 样本不足或数据缺失属于正常保守结论，不因门控拒绝而返回失败。
    异常: 报告路径不可写等环境错误向上抛出。
    注意: 不向真实数据目录写入任何文件。
    """
    args = _parse_args()
    repo_root = Path(args.repo_root).resolve()
    qlib_data_dir = (
        Path(args.qlib_data_dir).resolve()
        if args.qlib_data_dir
        else repo_root / "qlib_data"
    )
    pool_path = (
        Path(args.candidate_pool).resolve()
        if args.candidate_pool
        else repo_root / "factor_data" / "registry" / "candidate_pool.json"
    )
    warehouse_root = (
        Path(args.warehouse_root).resolve()
        if args.warehouse_root
        else repo_root / "factor_data" / "warehouse"
    )
    json_out = (
        Path(args.json_out).resolve()
        if args.json_out
        else repo_root / "docs" / "reports" / "portfolio_net_marginal_calibration.json"
    )
    md_out = (
        Path(args.markdown_out).resolve()
        if args.markdown_out
        else repo_root / "docs" / "reports" / "portfolio_net_marginal_calibration.md"
    )
    report = run_calibration(
        repo_root=repo_root,
        qlib_data_dir=qlib_data_dir,
        instruments=args.instruments,
        cutoff_date=args.cutoff_date,
        pool_path=pool_path,
        warehouse_root=warehouse_root,
    )
    json_path, md_path = write_calibration_reports(
        report,
        json_path=json_out,
        markdown_path=md_out,
    )
    decision = report.get("decision") or {}
    print(f"[校准] 决策={decision.get('decision')} 证据={decision.get('evidence_status')}")
    print(f"[校准] JSON: {json_path}")
    print(f"[校准] Markdown: {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
