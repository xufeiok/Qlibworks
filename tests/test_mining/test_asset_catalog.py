"""统一因子资产目录回归测试。

覆盖旧 JSON/YAML 一次性迁移、资产状态优先级、版本幂等、试次与运行血缘、
监控快照、兼容投影重建和默认路径路由。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))


def _write_legacy(root: Path) -> tuple[Path, Path, Path]:
    registry = root / "factor_data" / "registry"
    library = root / "factor_data" / "factor_library"
    mining = root / "factor_data" / "mining"
    registry.mkdir(parents=True)
    library.mkdir(parents=True)
    mining.mkdir(parents=True)

    pool = {
        "updated_at": "2026-12-19T14:32:33",
        "version": "v11_cleared",
        "factors": [
            {
                "name": "F_ADMIT",
                "tier": "satellite",
                "category": "quality",
                "status": "admitted",
                "direction": "positive",
                "expected_direction": "positive",
                "direction_source": "unknown_backfill",
                "latest_icir": 1.2,
                "_metrics": {"ic_mean": 0.03, "icir_nw": 1.2},
            }
        ],
        "watchlist": [
            {
                "name": "F_WATCH",
                "tier": "satellite",
                "category": "quality",
                "corr_check": {"passed": True},
                "marginal_check": {"passed": False},
            }
        ],
        "rejected": [
            {
                "name": "F_REJECT",
                "category": "value",
                "corr_check": {"passed": False},
                "marginal_check": {"passed": True},
            }
        ],
        "retired": [
            {
                "name": "F_RETIRED",
                "category": "momentum_price",
                "retired_reason": "测试退役",
            },
            {
                "name": "M_D9D1045C",
                "category": "risk",
                "retired_reason": "迁移到风控池",
            },
        ],
        "_meta": {"version": "2.0", "set_version": "v5", "updated_at": "2026-12-19T14:32:33"},
        "stats": {},
    }
    risk = {
        "updated_at": "2026-12-19T14:32:33",
        "factors": [{
            "name": "M_D9D1045C",
            "expression": "Corr((Slope($amount, 5) + ($high * $volume)), $total_mv, 10)",
            "family": "risk",
            "ic_mean": -0.038,
            "icir_nw": -5.7,
            "label_horizon": 5,
        }],
    }
    archive = {
        "strategy_name": "mining_admitted",
        "factors": [
            {
                "name": "M_D9D1045C",
                "expression": {"qlib": risk["factors"][0]["expression"]},
                "category": "自动挖掘-risk",
                "meaning": "风险测试",
                "mining_meta": {
                    "fingerprint": "d9d1045c1b83f266",
                    "family_inferred": "risk",
                    "label_horizon": 5,
                    "deep_evidence": {"tier": "satellite", "ic_mean": -0.038, "icir_nw": -5.7},
                },
                "status": "retired",
            },
            {
                "name": "F_ADMIT",
                "expression": {"qlib": "Mean($close, 5)"},
                "category": "quality",
                "logic": {"expected_direction": "positive"},
                "expected_direction": "positive",
                "direction_source": "unknown_backfill",
                "mining_meta": {"fingerprint": "aaaaaaaaaaaaaaaa", "label_horizon": 5},
                "status": "admitted",
            },
        ],
    }
    pool_path = registry / "candidate_pool.json"
    risk_path = registry / "mining_risk_candidates.json"
    admit_path = library / "mining_admitted.yaml"
    pool_path.write_text(json.dumps(pool, ensure_ascii=False, indent=2), encoding="utf-8")
    risk_path.write_text(json.dumps(risk, ensure_ascii=False, indent=2), encoding="utf-8")
    admit_path.write_text(
        yaml.safe_dump(archive, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    return pool_path, risk_path, admit_path


def test_bootstrap_preserves_sections_and_builds_lineage(tmp_path):
    """旧三份文件迁移后应保持状态优先级，并挂接试次与父表达式血缘。"""
    from qlworks.asset_catalog import FactorAssetCatalog
    from qlworks.mining.ledger import Ledger, TrialRecord

    _write_legacy(tmp_path)
    ledger = Ledger(str(tmp_path / "factor_data" / "mining" / "trials.db"))
    ledger.record(TrialRecord(
        fingerprint="d9d1045c1b83f266",
        expr_qlib="Corr((Slope($amount, 5) + ($high * $volume)), $total_mv, 10)",
        family="risk",
        horizon=5,
        panel_version="panel_v1",
        label_version="LABEL_5D",
        parent_ids="parentfp12345678",
        verdict="risk_stash",
    ))
    ledger.close()

    with FactorAssetCatalog(root=tmp_path) as catalog:
        run_id = catalog.record_run(
            "mine_factors",
            manifest={
                "git_rev": "abc1234",
                "data_cutoff": "2023-01-01",
                "panel_version": "panel_v1",
                "label_version": "LABEL_5D",
                "data_snapshot_id": "snap001",
            },
            panel_version="panel_v1",
            label_version="LABEL_5D",
            trial_fingerprints=["d9d1045c1b83f266"],
        )
        catalog.bootstrap_from_legacy(tmp_path)
        assets = {a["name"]: a for a in catalog.list_assets()}
        assert assets["M_D9D1045C"]["status"] == "risk_staged"
        assert assets["F_ADMIT"]["status"] == "admitted"
        assert assets["F_WATCH"]["status"] == "watch"
        assert assets["F_REJECT"]["status"] == "rejected"
        assert assets["F_RETIRED"]["status"] == "retired"

        pool = catalog.export_candidate_pool()
        assert [f["name"] for f in pool["factors"]] == ["F_ADMIT"]
        assert [f["name"] for f in pool["watchlist"]] == ["F_WATCH"]
        assert [f["name"] for f in pool["rejected"]] == ["F_REJECT"]
        assert {f["name"] for f in pool["retired"]} == {"F_RETIRED", "M_D9D1045C"}
        assert pool["version"] == "v11_cleared"
        assert pool["_meta"]["set_version"] == "v5"

        risk = catalog.export_risk_candidates()
        assert [f["name"] for f in risk["factors"]] == ["M_D9D1045C"]
        archive = catalog.export_admitted_archive()
        assert {f["name"] for f in archive["factors"]} == {"M_D9D1045C", "F_ADMIT"}

        lineage = catalog.get_lineage("M_D9D1045C")
        rels = {e["relation_type"] for e in lineage["lineage"]}
        assert "source_trial" in rels
        assert "parent_expression" in rels
        trial_edge = next(e for e in lineage["lineage"] if e["relation_type"] == "source_trial")
        assert trial_edge["panel_version"] == "panel_v1"
        assert trial_edge["label_version"] == "LABEL_5D"
        assert any(v["source_fingerprint"] == "d9d1045c1b83f266" for v in lineage["versions"])
        assert any(v["run_id"] == run_id and v["git_rev"] == "abc1234" for v in lineage["versions"])
        version_count = catalog.summary()["versions"]
        catalog.bootstrap_from_legacy(tmp_path)
        assert catalog.summary()["versions"] == version_count


def test_asset_versions_are_idempotent_and_monotonic(tmp_path):
    """相同语义重复同步不造版本，指标或状态变化才递增版本。"""
    from qlworks.asset_catalog import FactorAssetCatalog

    with FactorAssetCatalog(root=tmp_path) as catalog:
        entry = {
            "name": "F1",
            "category": "quality",
            "status": "admitted",
            "direction": "positive",
            "expected_direction": "positive",
            "direction_source": "pre_evaluation_metadata",
            "tier": "satellite",
            "latest_icir": 0.8,
            "_metrics": {"ic_mean": 0.02, "icir_nw": 0.8},
        }
        pool = {
            "_meta": {"version": "2.0", "set_version": "v1"},
            "factors": [entry], "watchlist": [], "rejected": [], "retired": [],
        }
        catalog.sync_candidate_pool(pool, change_reason="first")
        catalog.sync_candidate_pool(pool, change_reason="same")
        got = catalog.get_asset("F1")
        assert got["current_version"] == 1
        assert catalog.summary()["versions"] == 1

        changed = dict(entry)
        changed["latest_icir"] = 1.1
        changed["_metrics"] = {"ic_mean": 0.03, "icir_nw": 1.1}
        pool["factors"] = [changed]
        catalog.sync_candidate_pool(pool, change_reason="metrics_update")
        got = catalog.get_asset("F1")
        assert got["current_version"] == 2
        lineage = catalog.get_lineage("F1")
        assert [v["version"] for v in lineage["versions"]] == [1, 2]
        assert lineage["versions"][-1]["change_reason"] == "metrics_update"


def test_monitor_snapshot_does_not_change_admission_status(tmp_path):
    """监控只更新监控视图和快照，不得修改资产准入状态。"""
    from qlworks.asset_catalog import FactorAssetCatalog

    with FactorAssetCatalog(root=tmp_path) as catalog:
        catalog.sync_candidate_pool({
            "_meta": {"version": "2.0", "set_version": "v1"},
            "factors": [{
                "name": "F1",
                "category": "quality",
                "status": "admitted",
                "direction": "positive",
                "expected_direction": "positive",
                "direction_source": "pre_evaluation_metadata",
            }],
            "watchlist": [], "rejected": [], "retired": [],
        })
        run_id = catalog.record_run(
            "current_stage_monitor",
            manifest={"git_rev": "testrev", "data_cutoff": "2026-12-19"},
        )
        report = {
            "window": {"start": "2025-01-01", "end": "2026-12-19"},
            "counts": {"active": 0, "watch": 1, "insufficient_data": 0},
            "total": 1,
            "factors": [{
                "name": "F1", "status": "watch", "ic_mean": 0.01,
                "icir_nw": 0.2, "n_obs": 120, "direction_ok": True,
                "threshold_ok": False, "reason": "ICIR below floor",
            }],
        }
        catalog.record_monitor_report(report, run_id=run_id)
        asset = catalog.get_asset("F1")
        assert asset["status"] == "admitted"
        assert asset["monitor"]["status"] == "watch"
        lineage = catalog.get_lineage("F1")
        assert len(lineage["monitor_snapshots"]) == 1
        assert lineage["monitor_snapshots"][0]["run_id"] == run_id
        assert catalog.summary()["monitor_snapshots"] == 1


def test_standard_paths_route_through_catalog_and_detect_drift(tmp_path):
    """标准候选池路径应读写统一目录，并检测兼容投影被手工改动。"""
    from qlworks.asset_catalog import FactorAssetCatalog
    from qlworks.evaluation.factor_stats import load_candidate_pool, save_candidate_pool

    pool_path = tmp_path / "factor_data" / "registry" / "candidate_pool.json"
    pool_path.parent.mkdir(parents=True)
    pool_path.write_text(json.dumps({
        "_meta": {"version": "2.0", "set_version": "v1"},
        "factors": [{
            "name": "F1",
            "category": "quality",
            "status": "admitted",
            "direction": "positive",
            "expected_direction": "positive",
            "direction_source": "unknown_backfill",
        }],
        "watchlist": [], "rejected": [], "retired": [],
    }, ensure_ascii=False), encoding="utf-8")

    loaded = load_candidate_pool(pool_path, {})
    assert [f["name"] for f in loaded["factors"]] == ["F1"]
    assert (tmp_path / "factor_data" / "mining" / "trials.db").exists()

    loaded["watchlist"].append({"name": "F2", "category": "quality"})
    loaded["_meta"]["set_version"] = "v2"
    save_candidate_pool(loaded, pool_path)
    reloaded = load_candidate_pool(pool_path, {})
    assert {f["name"] for f in reloaded["factors"] + reloaded["watchlist"]} == {"F1", "F2"}

    with FactorAssetCatalog(root=tmp_path) as catalog:
        catalog.sync_projections(tmp_path)
        status = {p["kind"]: p["in_sync"] for p in catalog.projection_status(tmp_path)}
        assert status["candidate_pool"] is True
        pool_path.write_text(pool_path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
        status = {p["kind"]: p["in_sync"] for p in catalog.projection_status(tmp_path)}
        assert status["candidate_pool"] is False


def test_bridge_admitted_standard_path_uses_catalog(tmp_path):
    """默认结构的 mining_admitted.yaml 应由目录生成并幂等更新。"""
    from qlworks.asset_catalog import FactorAssetCatalog
    from qlworks.mining import bridge, grammar as G

    with FactorAssetCatalog(root=tmp_path) as catalog:
        catalog.sync_candidate_pool({
            "_meta": {"version": "2.0", "set_version": "v1"},
            "factors": [], "rejected": [], "retired": [],
            "watchlist": [{
                "name": "M_WATCH01",
                "category": "quality",
                "status": "watch",
            }],
        })
        catalog.sync_admitted_archive({
            "strategy_name": "mining_admitted",
            "factors": [{
                "name": "M_WATCH01",
                "expression": {"qlib": "Mean($close, 5)"},
                "mining_meta": {"fingerprint": "watch00000000001", "label_horizon": 5},
                "status": "retired",
            }],
        })
        assert catalog.get_asset("M_WATCH01")["status"] == "watch"

    node = G.parse("Mean($close, 20)")
    fp = G.fingerprint(node)
    entry = bridge.build_entries(
        [{
            "fingerprint": fp,
            "node": node,
            "ic": 0.02,
            "icir": 0.8,
            "horizon": 5,
            "expected_direction": "positive",
        }],
        family="momentum_price", engine="test",
    )[0]
    path = tmp_path / "factor_data" / "factor_library" / "mining_admitted.yaml"
    bridge.upsert_admitted([entry], path=str(path), evidence={fp: {"tier": "satellite"}})
    bridge.upsert_admitted([entry], path=str(path), evidence={fp: {"tier": "satellite"}})
    loaded = bridge.load_admitted(str(path))
    names = [x["name"] for x in loaded["factors"]]
    assert names.count(entry["name"]) == 1
    assert "M_WATCH01" in names

    with FactorAssetCatalog(root=tmp_path) as catalog:
        asset = catalog.get_asset(entry["name"])
        assert asset is not None
        assert asset["current_version"] == 1
        assert asset["status"] == "admitted"
        assert catalog.get_asset("M_WATCH01")["status"] == "watch"
