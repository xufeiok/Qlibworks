"""周期策略、当前阶段监控和运行清单回归测试。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))


def _synthetic_panel(seed: int = 7):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-02", periods=80)
    stocks = [f"sh{i:06d}" for i in range(40)]
    idx = pd.MultiIndex.from_product(
        [stocks, dates], names=["instrument", "datetime"]
    )
    score = np.linspace(-1.0, 1.0, len(stocks))
    factor = np.tile(score, len(dates)) + 0.01 * rng.standard_normal(len(idx))
    label_5d = rng.standard_normal(len(idx))
    label_20d = np.tile(score, len(dates)) + 0.15 * rng.standard_normal(len(idx))
    return (
        pd.Series(factor, index=idx),
        pd.Series(label_5d, index=idx),
        pd.Series(label_20d, index=idx),
        "2020-01-02",
        str(dates[-1].date()),
    )


def test_shared_horizon_and_window_policy():
    from qlworks.pipeline_config import (
        FAMILY_CORE_THRESHOLDS,
        FAMILY_DEFAULT_HORIZON,
        HORIZON_SCAN,
        admission_window_years_for_horizon,
    )

    assert FAMILY_DEFAULT_HORIZON["quality"] == 20
    assert FAMILY_DEFAULT_HORIZON["value"] == 20
    assert FAMILY_DEFAULT_HORIZON["momentum_price"] == 5
    assert HORIZON_SCAN == (5, 10, 20, 40, 60)
    assert admission_window_years_for_horizon(5) == 3
    assert admission_window_years_for_horizon(20) == 5
    assert FAMILY_CORE_THRESHOLDS["quality"]["ic_min"] == 0.015


def test_horizon_profile_selects_stable_direction(monkeypatch):
    from qlworks.evaluation import factor_stats as fs

    factor, label5, label20, start, end = _synthetic_panel()
    monkeypatch.setattr(fs, "load_warehouse_series", lambda *a, **k: factor)
    profile = fs.build_factor_horizon_profile(
        Path("."),
        "f_test",
        {5: label5, 10: None, 20: label20},
        horizons=(5, 10, 20),
        start=start,
        end=end,
        direction="positive",
    )
    assert profile["status"] == "ok"
    assert profile["best_horizon"] == 20
    assert profile["suggested_rebalance_days"] == 20
    assert profile["suggested_holding_days"] == 20
    assert profile["selection_method"] == "diagnostic_profile"
    statuses = {r["horizon"]: r["status"] for r in profile["evaluated"]}
    assert statuses[10] == "missing_label"


def test_residual_contribution_removes_existing_linear_exposure():
    from qlworks.evaluation.factor_stats import _cross_sectional_residual

    factor, _, _, _, _ = _synthetic_panel()
    base = pd.DataFrame({"old": factor})
    residual = _cross_sectional_residual(factor, base)
    finite = residual.dropna()
    assert len(finite) > 0
    assert float(finite.abs().max()) < 1e-8


def test_current_stage_monitor_active_and_missing(monkeypatch):
    from qlworks.evaluation import current_stage as cs

    factor, _, label20, start, end = _synthetic_panel(seed=11)

    def fake_load(root, name, s, e):
        return None if name == "missing" else factor

    monkeypatch.setattr(cs, "load_warehouse_series", fake_load)
    pool = {
        "factors": [
            {
                "name": "active_factor",
                "category": "quality",
                "label_horizon": 20,
                "direction": "positive",
                "status": "admitted",
                "suggested_rebalance_days": 20,
            },
            {
                "name": "missing",
                "category": "quality",
                "label_horizon": 20,
                "direction": "positive",
                "status": "admitted",
            },
        ]
    }
    report = cs.evaluate_current_stage(
        pool, Path("."), {20: label20}, start=start, end=end
    )
    assert report["total"] == 2
    assert report["counts"]["active"] == 1
    assert report["counts"]["insufficient_data"] == 1
    active = next(r for r in report["factors"] if r["name"] == "active_factor")
    assert active["suggested_rebalance_days"] == 20


def test_bridge_build_entries_persists_horizon_profile():
    from qlworks.mining import bridge, grammar as G

    node = G.parse("Mean($close, 20)")
    fp = G.fingerprint(node)
    profile = {
        "best_horizon": 20,
        "suggested_rebalance_days": 20,
        "selection_method": "diagnostic_profile",
    }
    entries = bridge.build_entries(
        [{
            "fingerprint": fp,
            "node": node,
            "ic": 0.02,
            "icir": 0.5,
            "horizon": 20,
            "horizon_profile": profile,
        }],
        family="quality",
        engine="test",
    )
    entry = entries[0]
    assert entry["parameters"]["label_horizon"] == 20
    assert entry["parameters"]["suggested_rebalance_days"] == 20
    assert entry["mining_meta"]["horizon_profile"] == profile


def test_runtime_manifest_contains_reproducibility_fields():
    from qlworks.asset_catalog import CATALOG_SCHEMA_VERSION
    from qlworks.runtime_manifest import collect_runtime_manifest

    manifest = collect_runtime_manifest("2025-12-31")
    assert manifest["data_cutoff"] == "2025-12-31"
    assert "git_rev" in manifest
    assert "field_registry_sha1" in manifest
    assert "sample_algo_version" in manifest
    assert "qlib_calendar_last_date" in manifest
    # 必须是目录的真实 schema 版本，不能再硬编码：加列后清单要能反映迁移
    assert manifest["catalog_schema_version"] == CATALOG_SCHEMA_VERSION
    assert len(manifest["data_snapshot_id"]) == 16
