"""统一因子资产目录运维脚本。

用法:
    python scripts/mining/sync_asset_catalog.py --bootstrap
    python scripts/mining/sync_asset_catalog.py --sync-projections
    python scripts/mining/sync_asset_catalog.py --verify
    python scripts/mining/sync_asset_catalog.py --lineage M_D9D1045C
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from qlworks.asset_catalog import FactorAssetCatalog  # noqa: E402


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="统一因子资产目录迁移、投影与核验")
    parser.add_argument("--bootstrap", action="store_true", help="从旧 JSON/YAML 建立目录（已完成则跳过）")
    parser.add_argument("--force-bootstrap", action="store_true", help="强制重新导入旧 JSON/YAML")
    parser.add_argument("--sync-projections", action="store_true", help="从目录重建兼容 JSON/YAML")
    parser.add_argument("--verify", action="store_true", help="核对目录汇总与投影一致性")
    parser.add_argument("--lineage", default="", help="输出指定因子的版本与血缘")
    parser.add_argument("--catalog-db", default=None, help="可选自定义 SQLite 路径")
    args = parser.parse_args(argv)

    try:
        with FactorAssetCatalog(db_path=args.catalog_db, root=ROOT) as catalog:
            if args.bootstrap or args.force_bootstrap:
                counts = catalog.bootstrap_from_legacy(
                    ROOT, force=bool(args.force_bootstrap)
                )
                print(json.dumps({"bootstrap": counts}, ensure_ascii=False, indent=2))
            else:
                catalog.ensure_bootstrapped(ROOT)

            if args.sync_projections:
                hashes = catalog.sync_projections(ROOT)
                print(json.dumps({"projection_hashes": hashes}, ensure_ascii=False, indent=2))

            if args.lineage:
                print(json.dumps(catalog.get_lineage(args.lineage), ensure_ascii=False, indent=2))
                return 0

            if args.verify or not args.bootstrap:
                summary = catalog.summary()
                print(json.dumps(summary, ensure_ascii=False, indent=2))
                if args.verify:
                    bad = [p for p in summary["projections"] if not p.get("in_sync")]
                    return 1 if bad else 0
    except Exception as exc:
        raise RuntimeError(
            f"统一资产目录操作失败（拒绝静默降级）: {exc}"
        ) from exc
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
