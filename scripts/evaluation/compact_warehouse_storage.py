"""收敛 warehouse 存储：只保留已准入/训练集合/风控资产的数据文件。

用法:
    python scripts/evaluation/compact_warehouse_storage.py
    python scripts/evaluation/compact_warehouse_storage.py --apply
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from qlworks.asset_catalog import FactorAssetCatalog  # noqa: E402
from qlworks.evaluation import DEFAULT_CONFIG  # noqa: E402
from qlworks.evaluation.factor_store import FactorStore  # noqa: E402


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="收敛非正式因子的 warehouse 数据")
    parser.add_argument("--pattern", default="M_*")
    parser.add_argument("--keep", action="append", default=[],
                        help="额外保留的因子名，可重复")
    parser.add_argument("--apply", action="store_true",
                        help="实际删除非正式 factor 的 data.parquet")
    parser.add_argument("--scratch-ttl-days", type=float, default=14.0)
    parser.add_argument("--skip-scratch", action="store_true")
    args = parser.parse_args(argv)

    with FactorAssetCatalog(root=ROOT) as catalog:
        protected = {
            a["name"] for a in catalog.list_assets(
                statuses=("admitted", "selected", "risk_staged")
            )
        }
    protected.update(args.keep or [])
    store = FactorStore(DEFAULT_CONFIG)
    result = {
        "warehouse": store.compact_warehouse_storage(
            protected, pattern=args.pattern, apply=bool(args.apply)
        )
    }
    if not args.skip_scratch:
        result["scratch"] = store.cleanup_scratch(
            max_age_days=max(args.scratch_ttl_days, 0.0),
            dry_run=not args.apply,
        )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
