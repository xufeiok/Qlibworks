"""按因子适用周期导出入池（admitted）因子集合文件。

事实源: factor_data/mining/trials.db -> factor_assets(status='admitted')
输出:   factor_data/factor_sets/mining_admitted_h<horizon>.json
        - 同周期因子放同一个文件；仅含 admitted 因子
        - 入池状态变化时由 FactorAssetCatalog.sync_candidate_pool / sync_projections 自动刷新
        - 兼容 qlworks.factors.registry.resolve_factor_set / 训练脚本 --factor-set

        factor_data/factor_library/mining_admitted_active.yaml（--active-archive 时生成）
        - 归档兼容投影的 active 版：只含 status=admitted，不含 retired 定义
        - 与 mining_admitted.yaml（含 retired 的归档全量投影）职责分离；
          训练路径仍只读上面的按周期干净清单

用法:
    python scripts/mining/export_admitted_factor_set.py
    python scripts/mining/export_admitted_factor_set.py --active-archive
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from qlworks.asset_catalog import FactorAssetCatalog  # noqa: E402


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="按周期导出入池（admitted）因子集合")
    parser.add_argument(
        "--root",
        default=str(ROOT),
        help="项目根目录（默认仓库根）",
    )
    parser.add_argument(
        "--active-archive",
        action="store_true",
        help="同时生成只含 admitted 的归档投影 "
             "factor_data/factor_library/mining_admitted_active.yaml",
    )
    args = parser.parse_args(argv)

    base = Path(args.root).resolve()
    with FactorAssetCatalog(root=base) as catalog:
        written = catalog.export_admitted_factor_sets(base)
        active_count = 0
        if args.active_archive:
            active_doc = catalog.export_admitted_archive(active_only=True)
            active_path = base / "factor_data" / "factor_library" / "mining_admitted_active.yaml"
            active_path.parent.mkdir(parents=True, exist_ok=True)
            active_path.write_text(
                yaml.safe_dump(active_doc, allow_unicode=True, sort_keys=False),
                encoding="utf-8",
            )
            active_count = len(active_doc.get("factors") or [])
            print(f"[导出] {active_path.name}: {active_count} 个 admitted 因子（不含 retired）")

    if not written:
        print("[导出] 没有 admitted 因子")
        return 0
    out_dir = base / "factor_data" / "factor_sets"
    for name in sorted(written):
        payload = json.loads((out_dir / name).read_text(encoding="utf-8"))
        factors = payload.get("factors", [])
        print(f"[导出] {name}: {len(factors)} 个因子 (horizon={payload['_meta'].get('horizon')})")
        for f in factors:
            print(f"  {f['name']:12s} {f['category']:15s} dir={f['direction']} "
                  f"icir_nw={f['latest_icir']} | {f['expression']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
