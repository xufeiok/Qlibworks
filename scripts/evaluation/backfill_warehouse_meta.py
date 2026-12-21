"""从挖掘账本回填 warehouse meta.json 的表达式与血缘字段。

用法:
    python scripts/evaluation/backfill_warehouse_meta.py
    python scripts/evaluation/backfill_warehouse_meta.py --apply
    python scripts/evaluation/backfill_warehouse_meta.py --pattern "M_*" --apply
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from qlworks.evaluation import DEFAULT_CONFIG  # noqa: E402
from qlworks.evaluation.factor_store import FactorStore  # noqa: E402


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="回填 warehouse 因子元数据")
    parser.add_argument("--pattern", default="M_*", help="warehouse 目录匹配模式")
    parser.add_argument("--apply", action="store_true", help="实际写入；缺省只检查")
    args = parser.parse_args(argv)

    store = FactorStore(DEFAULT_CONFIG)
    stats = store.backfill_warehouse_meta(args.pattern, apply=bool(args.apply))
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    return 1 if stats.get("errors") else 0


if __name__ == "__main__":
    raise SystemExit(main())
