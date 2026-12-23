"""当前阶段监控接入训练因子选择的回归测试。"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pandas as pd
import pytest


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))


def _write_factor_set(root: Path, names: list[str]) -> Path:
    path = root / "factor_data" / "factor_sets" / "test_combo.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({
        "_meta": {"set_version": "test_v1"},
        "factors": [
            {"name": name, "category": "quality", "status": "admitted"}
            for name in names
        ],
    }, ensure_ascii=False), encoding="utf-8")
    return path


def _monitor_report(window_end: str, rows: list[dict]) -> dict:
    return {
        "window": {"start": "2024-01-01", "end": window_end},
        "counts": {
            "active": sum(1 for r in rows if r["status"] == "active"),
            "watch": sum(1 for r in rows if r["status"] == "watch"),
            "insufficient_data": 0,
        },
        "total": len(rows),
        "factors": rows,
    }


def test_catalog_monitor_statuses_are_point_in_time(tmp_path):
    """训练读取监控状态时必须按 as_of 取历史快照，不能返回未来快照。"""
    from qlworks.asset_catalog import FactorAssetCatalog

    with FactorAssetCatalog(root=tmp_path) as catalog:
        catalog.sync_candidate_pool({
            "_meta": {"version": "2.0", "set_version": "v1"},
            "factors": [
                {"name": "F_A", "category": "quality", "status": "admitted",
                 "direction": "positive", "expected_direction": "positive",
                 "direction_source": "unknown_backfill"},
                {"name": "F_W", "category": "quality", "status": "admitted",
                 "direction": "positive", "expected_direction": "positive",
                 "direction_source": "unknown_backfill"},
            ],
            "watchlist": [], "rejected": [], "retired": [],
        })
        r1 = catalog.record_run("monitor_1")
        catalog.record_monitor_report(_monitor_report("2024-12-31", [
            {"name": "F_A", "status": "active", "ic_mean": 0.03, "icir_nw": 0.8},
            {"name": "F_W", "status": "watch", "ic_mean": 0.01, "icir_nw": 0.2},
        ]), run_id=r1)
        r2 = catalog.record_run("monitor_2")
        catalog.record_monitor_report(_monitor_report("2025-12-31", [
            {"name": "F_A", "status": "watch", "ic_mean": 0.01, "icir_nw": 0.1},
            {"name": "F_W", "status": "active", "ic_mean": 0.03, "icir_nw": 0.7},
        ]), run_id=r2)

        early = catalog.get_monitor_statuses(
            ["F_A", "F_W"], as_of="2024-12-31"
        )
        late = catalog.get_monitor_statuses(
            ["F_A", "F_W"], as_of="2025-12-31"
        )
        before = catalog.get_monitor_statuses(
            ["F_A", "F_W"], as_of="2023-12-31"
        )
        assert early["F_A"]["status"] == "active"
        assert early["F_W"]["status"] == "watch"
        assert late["F_A"]["status"] == "watch"
        assert late["F_W"]["status"] == "active"
        assert before == {}


def test_resolve_factor_set_applies_active_watch_policy(tmp_path):
    """默认 active_only 保留 active/未监控，排除 watch，并支持优先排序模式。"""
    from qlworks.asset_catalog import FactorAssetCatalog
    from qlworks.factors import registry

    fs_path = _write_factor_set(tmp_path, ["F_ACTIVE", "F_WATCH", "F_UNMON"])
    with FactorAssetCatalog(root=tmp_path) as catalog:
        catalog.sync_candidate_pool({
            "_meta": {"version": "2.0", "set_version": "v1"},
            "factors": [
                {"name": "F_ACTIVE", "category": "quality", "status": "admitted",
                 "direction": "positive", "expected_direction": "positive",
                 "direction_source": "unknown_backfill"},
                {"name": "F_WATCH", "category": "quality", "status": "admitted",
                 "direction": "positive", "expected_direction": "positive",
                 "direction_source": "unknown_backfill"},
            ],
            "watchlist": [], "rejected": [], "retired": [],
        })
        run_id = catalog.record_run("monitor")
        catalog.record_monitor_report(_monitor_report("2024-12-31", [
            {"name": "F_ACTIVE", "status": "active", "ic_mean": 0.03, "icir_nw": 0.8},
            {"name": "F_WATCH", "status": "watch", "ic_mean": 0.01, "icir_nw": 0.2},
        ]), run_id=run_id)

    active_only = registry.resolve_factor_set(
        fs_path,
        monitor_policy={"enabled": True, "mode": "active_only", "keep_unmonitored": True},
        as_of="2024-12-31",
        catalog_root=tmp_path,
    )
    assert active_only.names == ["F_ACTIVE", "F_UNMON"]
    assert active_only.members[0]["monitor_status"] == "active"
    assert active_only.members[1]["monitor_status"] == "unmonitored"
    assert active_only.source_count == 3

    must_active = registry.resolve_factor_set(
        fs_path,
        monitor_policy={"enabled": True, "mode": "active_only", "keep_unmonitored": False},
        as_of="2024-12-31",
        catalog_root=tmp_path,
    )
    assert must_active.names == ["F_ACTIVE"]

    preferred = registry.resolve_factor_set(
        fs_path,
        monitor_policy={"enabled": True, "mode": "prefer_active"},
        as_of="2024-12-31",
        catalog_root=tmp_path,
    )
    assert preferred.names == ["F_ACTIVE", "F_UNMON", "F_WATCH"]

    before_monitor = registry.resolve_factor_set(
        fs_path,
        monitor_policy={"enabled": True, "mode": "active_only", "keep_unmonitored": True},
        as_of="2023-12-31",
        catalog_root=tmp_path,
    )
    assert before_monitor.names == ["F_ACTIVE", "F_WATCH", "F_UNMON"]
    assert all(m["monitor_status"] == "unmonitored" for m in before_monitor.members)

    with pytest.raises(ValueError, match="过滤后无可用因子"):
        registry.resolve_factor_set(
            fs_path,
            monitor_policy={"enabled": True, "mode": "active_only", "keep_unmonitored": False},
            as_of="2023-12-31",
            catalog_root=tmp_path,
        )


def test_current_stage_monitor_registers_factor_set_members(tmp_path, monkeypatch):
    """监控脚本应发现 factor set 成员并写入 selected 资产和监控快照。"""
    script = ROOT / "scripts" / "evaluation" / "current_stage_monitor.py"
    spec = importlib.util.spec_from_file_location("test_current_stage_monitor", script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    fs_path = _write_factor_set(tmp_path, ["F_SET1"])
    monkeypatch.setattr(mod, "ROOT", tmp_path)
    monkeypatch.setattr(mod, "load_label_frame", lambda *a, **k: pd.Series(dtype=float))
    monkeypatch.setattr(
        mod,
        "evaluate_current_stage",
        lambda pool, *a, **k: {
            "window": {"start": "2024-01-01", "end": "2025-12-31"},
            "counts": {"active": 1, "watch": 0, "insufficient_data": 0},
            "total": 1,
            "factors": [{
                "name": "F_SET1", "status": "active",
                "ic_mean": 0.03, "icir_nw": 0.8, "n_obs": 200,
                "direction_ok": True, "threshold_ok": True,
            }],
        },
    )
    out = tmp_path / "monitor.json"
    rc = mod.main([
        "--candidate-pool", str(tmp_path / "factor_data" / "registry" / "candidate_pool.json"),
        "--factor-set", str(fs_path),
        "--catalog-db", str(tmp_path / "factor_data" / "mining" / "trials.db"),
        "--output", str(out),
        "--end-time", "2025-12-31",
    ])
    assert rc == 0
    assert out.exists()

    from qlworks.asset_catalog import FactorAssetCatalog

    with FactorAssetCatalog(
        db_path=tmp_path / "factor_data" / "mining" / "trials.db",
        root=tmp_path,
    ) as catalog:
        asset = catalog.get_asset("F_SET1")
        assert asset is not None
        assert asset["status"] == "selected"
        assert asset["monitor"]["status"] == "active"
        assert catalog.summary()["monitor_snapshots"] == 1
