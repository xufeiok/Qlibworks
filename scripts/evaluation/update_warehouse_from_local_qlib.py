#!/usr/bin/env python3
"""
基于本地 Qlib 的 warehouse 增量更新脚本。

用途：
- 在 ClickHouse 不可写、但本地 Qlib 已更新到最新收盘日时
- 将 YAML 因子库中的因子增量续算到 factor_data/warehouse
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from qlworks.evaluation import DEFAULT_CONFIG, FactorStore
from qlworks.evaluation.warehouse_sync import load_factor_definitions, resolve_append_start_date
from qlworks.pipeline_config import INSTRUMENTS, resolve_instrument_codes


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("update_warehouse_from_local_qlib")


def parse_args():
    parser = argparse.ArgumentParser(description="基于本地 Qlib 增量更新 warehouse")
    # [五大类归档 2026-10-08] 默认策略改为 momentum_price_factors（原 price_volume 已合并入档）
    parser.add_argument("--strategy", type=str, default="momentum_price_factors", help="因子 YAML 文件名，不含 .yaml")
    parser.add_argument("--repo-path", type=str, default=None, help="因子库目录，默认项目 factor_data/factor_library")
    parser.add_argument("--start-date", type=str, default=None, help="显式起始日期；默认按各因子 meta 推断")
    parser.add_argument("--factor", nargs="*", default=None, help="只更新指定因子名，可多个")
    parser.add_argument("--skip-meta", action="store_true", help="跳过向 warehouse 注入 YAML 元数据")
    parser.add_argument("--pool", type=str, default=INSTRUMENTS,
                        help="股票池名称（默认 main_board）；传 all 使用全市场")
    parser.add_argument("--backend", type=str, default="auto", choices=["auto", "duckdb", "qlib"],
                        help="计算后端；纯本地更新建议 qlib（避免 DuckDB 文件锁与 ClickHouse 超时）")
    return parser.parse_args()


def main():
    args = parse_args()
    store = FactorStore(DEFAULT_CONFIG)
    factor_defs = load_factor_definitions(strategy_name=args.strategy, repo_path=args.repo_path)

    # [口径统一 2026-11-18] 显式传入股票池，避免 DuckDB 路径因 stocks=None 退化为全市场口径，
    # 与 Qlib 路径默认主板产生分裂（横截面 Rank 因子对股票池敏感）。
    stocks = None if args.pool.lower() == "all" else resolve_instrument_codes(args.pool)

    if args.factor:
        requested = set(args.factor)
        factor_defs = [item for item in factor_defs if item["name"] in requested]

    if not factor_defs:
        logger.warning("没有找到可更新的因子定义。")
        return

    logger.info("策略=%s | 因子数=%d", args.strategy, len(factor_defs))

    success = 0
    failed = 0
    total_rows = 0
    for idx, item in enumerate(factor_defs, 1):
        name = item["name"]
        expr = item["qlib_expr"]
        meta = store.get_warehouse_meta(name)
        start_date = args.start_date or resolve_append_start_date(meta=meta, default_start_date=store.config.start_time)

        try:
            logger.info("[%d/%d] %s | start=%s", idx, len(factor_defs), name, start_date)
            appended = store.append_to_warehouse(
                name=name,
                expr=expr,
                start_date=start_date,
                stocks=stocks,
                duckdb_expr=item["duckdb_expr"],
                compute_backend=args.backend,
            )
            if not args.skip_meta:
                store.inject_warehouse_meta(name, item["meta"])
            total_rows += appended
            success += 1
        except Exception as exc:
            failed += 1
            logger.error("[%d/%d] %s 失败: %s", idx, len(factor_defs), name, exc)

    logger.info("完成：成功=%d | 失败=%d | 新增行数=%d", success, failed, total_rows)


if __name__ == "__main__":
    main()
