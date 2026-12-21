"""清理因子挖掘缓存中的旧签名/旧命名文件。

用法:
    python scripts/mining/cleanup_cache.py
    python scripts/mining/cleanup_cache.py --apply
    python scripts/mining/cleanup_cache.py --apply --min-age-hours 24
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from qlworks.mining.lite_eval import cleanup_stale_cache  # noqa: E402


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="清理因子挖掘旧缓存")
    parser.add_argument(
        "--cache-dir",
        default=str(ROOT / "factor_data" / "mining" / "cache"),
        help="缓存目录（默认 factor_data/mining/cache）",
    )
    parser.add_argument(
        "--min-age-hours",
        type=float,
        default=0.0,
        help="只清理修改时间超过该小时数的旧文件（默认 0）",
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="实际删除；缺省只做 dry-run 统计",
    )
    parser.add_argument(
        "--scratch-ttl-days",
        type=float,
        default=14.0,
        help="深评临时数据保留天数（默认 14 天）",
    )
    parser.add_argument(
        "--skip-scratch",
        action="store_true",
        help="不清理深评 scratch 临时数据",
    )
    args = parser.parse_args(argv)
    result = cleanup_stale_cache(
        args.cache_dir,
        dry_run=not args.apply,
        min_age_seconds=max(args.min_age_hours, 0.0) * 3600.0,
    )
    if not args.skip_scratch:
        from qlworks.evaluation import DEFAULT_CONFIG
        from qlworks.evaluation.factor_store import FactorStore

        result["scratch_cleanup"] = FactorStore(DEFAULT_CONFIG).cleanup_scratch(
            max_age_days=max(args.scratch_ttl_days, 0.0),
            dry_run=not args.apply,
        )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if not args.apply and result["stale"]:
        print("以上为 dry-run；确认后加 --apply 实际删除。")
    return 0 if not result["errors"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
