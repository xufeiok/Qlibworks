"""监控候选池与训练因子集合成员的当前阶段有效性（最近 12~24 个月）。

标准路径下从统一资产目录读取因子，并把监控报告/快照写回目录；
监控只更新 monitor_view，不修改候选池的历史准入状态。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from qlworks.mining.bridge import atomic_write_text  # noqa: E402
from qlworks.pipeline_config import END_TIME, INSTRUMENTS  # noqa: E402
from qlworks.evaluation.current_stage import evaluate_current_stage  # noqa: E402
from qlworks.evaluation.factor_stats import (  # noqa: E402
    _resolve_factor_horizon,
    load_label_frame,
)
from qlworks.evaluation.deep_eval import build_label_spec  # noqa: E402
from qlworks.factors.registry import resolve_factor_set  # noqa: E402
from qlworks.asset_catalog import FactorAssetCatalog  # noqa: E402
from qlworks.runtime_manifest import collect_runtime_manifest  # noqa: E402


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="监控候选池与训练因子集合的当前阶段有效性")
    parser.add_argument(
        "--candidate-pool",
        default=str(ROOT / "factor_data" / "registry" / "candidate_pool.json"),
    )
    parser.add_argument(
        "--warehouse", default=str(ROOT / "factor_data" / "warehouse")
    )
    parser.add_argument("--instruments", default=INSTRUMENTS)
    parser.add_argument("--end-time", default=END_TIME)
    parser.add_argument("--window-months", type=int, default=24)
    parser.add_argument(
        "--output",
        default=str(ROOT / "factor_data" / "mining" / "current_stage_monitor.json"),
    )
    parser.add_argument(
        "--catalog-db",
        default=None,
        help="统一资产目录 SQLite；缺省为标准路径时复用 factor_data/mining/trials.db",
    )
    parser.add_argument(
        "--factor-set",
        action="append",
        default=[],
        help="额外监控的训练因子集合，可重复；缺省自动扫描 factor_data/factor_sets/*.json",
    )
    parser.add_argument(
        "--no-factor-sets",
        action="store_true",
        help="只监控候选池 admitted 因子，不扫描训练 factor set",
    )
    args = parser.parse_args(argv)

    pool_path = Path(args.candidate_pool)
    default_pool = ROOT / "factor_data" / "registry" / "candidate_pool.json"
    use_catalog = bool(args.catalog_db) or pool_path.resolve() == default_pool.resolve()
    catalog = None
    if use_catalog:
        catalog = FactorAssetCatalog(
            db_path=args.catalog_db, root=ROOT
        )
        catalog.ensure_bootstrapped(ROOT)
        pool = catalog.export_candidate_pool()
    elif pool_path.exists():
        pool = json.loads(pool_path.read_text(encoding="utf-8"))
    else:
        pool = {"factors": []}
    factors = [
        f for f in (pool.get("factors") or [])
        if isinstance(f, dict) and f.get("status", "admitted") == "admitted"
    ]
    factor_set_specs = list(args.factor_set or [])
    if not args.no_factor_sets and not factor_set_specs:
        fs_dir = ROOT / "factor_data" / "factor_sets"
        factor_set_specs = [
            str(p) for p in sorted(fs_dir.glob("*.json")) if p.is_file()
        ]
    selected_members: list[dict] = []
    for spec in factor_set_specs:
        try:
            fs = resolve_factor_set(spec, monitor_policy={"enabled": False})
        except Exception as exc:
            print(f"[警告] 因子集合解析失败，已跳过 {spec}: {exc}")
            continue
        if fs is not None:
            selected_members.extend(dict(m) for m in fs.members)

    # 候选池因子与训练 factor set 成员合并监控，按名称去重；selected 只表示
    # 训练集合成员，不会进入 Alpha 候选池投影。
    monitor_entries = {
        str(f.get("name")): dict(f) for f in factors if f.get("name")
    }
    for member in selected_members:
        name = str(member.get("name") or "")
        if name and name not in monitor_entries:
            item = dict(member)
            item["status"] = "selected"
            monitor_entries[name] = item
    if catalog is not None:
        for item in monitor_entries.values():
            asset = catalog.get_asset(name=str(item.get("name") or ""))
            if asset is None:
                continue
            if not item.get("label_horizon") and asset.get("label_horizon"):
                item["label_horizon"] = asset["label_horizon"]
            if not item.get("direction") and asset.get("direction"):
                item["direction"] = asset["direction"]
            if not item.get("category") and asset.get("family"):
                item["category"] = asset["family"]
    monitor_factors = list(monitor_entries.values())

    manifest = None
    run_id = ""
    if catalog is not None:
        manifest = collect_runtime_manifest(data_cutoff=args.end_time)
        run_id = catalog.record_run(
            "current_stage_monitor",
            manifest=manifest,
            inputs={
                "window": {"months": int(args.window_months), "end": args.end_time},
                "instruments": args.instruments,
                "warehouse": args.warehouse,
                "candidate_pool": args.candidate_pool,
                "factor_sets": factor_set_specs,
                "factors": [f["name"] for f in monitor_factors],
            },
            status="running",
        )
        catalog.sync_factor_members(
            selected_members,
            change_reason="current_stage_monitor",
            run_id=run_id,
            manifest=manifest,
        )
    end_ts = pd.Timestamp(args.end_time)
    start_ts = end_ts - pd.DateOffset(months=max(int(args.window_months), 1)) + pd.Timedelta(days=1)
    start_text = start_ts.strftime("%Y-%m-%d")
    end_text = end_ts.strftime("%Y-%m-%d")

    labels = {}
    if monitor_factors:
        from qlworks.config import QLIB_DATA_DIR

        horizons = sorted({
            _resolve_factor_horizon(f, f.get("label_horizon")) for f in monitor_factors
        })
        for h in horizons:
            lexpr, lname = build_label_spec(h)
            labels[h] = load_label_frame(
                lexpr, lname, args.instruments, QLIB_DATA_DIR,
                start_text, end_text, horizon=h,
            )

    report = evaluate_current_stage(
        {"factors": monitor_factors}, Path(args.warehouse), labels,
        start=start_text, end=end_text,
        statuses=("admitted", "selected"),
    )
    out = Path(args.output)
    if catalog is not None:
        try:
            report["catalog_run_id"] = run_id
            catalog.record_monitor_report(report, run_id=run_id, manifest=manifest)
            catalog.record_run(
                "current_stage_monitor",
                run_id=run_id,
                manifest=manifest,
                inputs={
                    "window": {"start": start_text, "end": end_text},
                    "instruments": args.instruments,
                    "warehouse": args.warehouse,
                    "factor_sets": factor_set_specs,
                },
                outputs={"counts": report.get("counts") or {}, "output": str(out)},
                status="completed",
            )
            atomic_write_text(out, json.dumps(report, ensure_ascii=False, indent=2))
            catalog.record_projection("current_stage_monitor", out)
        except Exception as exc:
            print(f"[资产目录] 监控快照登记失败（{exc}），仍写报告文件")
            atomic_write_text(out, json.dumps(report, ensure_ascii=False, indent=2))
        finally:
            catalog.close()
    else:
        atomic_write_text(out, json.dumps(report, ensure_ascii=False, indent=2))
    print(f"当前阶段监控: {out}")
    print(f"窗口: {start_text} ~ {end_text}  汇总: {report['counts']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
