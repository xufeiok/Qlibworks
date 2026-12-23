"""P0 账本/投影口径回归测试。

覆盖：
  1) 候选池 stats 的 rejected_corr 只统计确有 corr 判定失败的条目（skipped 不计）；
  2) registry.json meta 的计数与更新时间按实际 factor_assets 刷新；
  3) mining_admitted.yaml 归档投影的 active_only 选项；
  4) run_daily 的 Alpha 入池统计排除 risk 家族 / risk_staged 资产。
"""

from __future__ import annotations

import importlib.util
import json
import sqlite3
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))


def _load_run_daily():
    """按文件路径加载 run_daily.py（scripts 目录不是包）。"""
    path = ROOT / "scripts" / "mining" / "run_daily.py"
    spec = importlib.util.spec_from_file_location("run_daily_p0", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def promote_mod():
    """加载 promote_pending.py，用于积压排序轮询测试。"""
    path = ROOT / "scripts" / "mining" / "promote_pending.py"
    spec = importlib.util.spec_from_file_location("promote_pending_p1", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _pool_payload() -> dict:
    return {
        "_meta": {"version": "2.0", "set_version": "v1"},
        "factors": [
            {"name": "F_ADMIT", "category": "quality", "status": "admitted",
             "direction": "positive",
             "expected_direction": "positive",
             "direction_source": "pre_evaluation_metadata",
             "corr_check": {"passed": True}, "marginal_check": {"passed": True},
             "direction_check": {"passed": True}},
        ],
        "watchlist": [
            {"name": "F_WATCH", "category": "quality",
             "corr_check": {"passed": True}, "marginal_check": {"passed": False}},
        ],
        "rejected": [
            # 真实的 corr 判定失败
            {"name": "F_CORR1", "category": "momentum_price",
             "corr_check": {"passed": False, "high_corr_factors": ["X(0.9)"]},
             "marginal_check": {"passed": True}, "direction_check": {"passed": True}},
            {"name": "F_CORR2", "category": "momentum_price",
             "corr_check": {"passed": False}, "marginal_check": {"passed": True},
             "direction_check": {"passed": True}},
            # 多关同败：按 corr > marginal > direction 取确定性主失败原因，不得重复计数
            {"name": "F_MULTI1", "category": "momentum_price",
             "corr_check": {"passed": False}, "marginal_check": {"passed": False},
             "direction_check": {"passed": False}},
            {"name": "F_MULTI2", "category": "quality",
             "corr_check": {"passed": True}, "marginal_check": {"passed": False},
             "direction_check": {"passed": False}},
            {"name": "F_DIR1", "category": "value",
             "corr_check": {"passed": True}, "marginal_check": {"passed": True},
             "direction_check": {"passed": False}},
            # 多重检验门拦截：三关均 skipped，不得计入 rejected_corr
            {"name": "F_SKIPPED1", "category": "quality",
             "corr_check": {"passed": True, "skipped": True},
             "marginal_check": {"passed": True, "skipped": True},
             "direction_check": {"passed": True, "skipped": True}},
            # 旧口径遗留清池：无检查记录
            {"name": "F_SKIPPED2", "category": "momentum_price"},
        ],
        "retired": [],
    }


def test_candidate_pool_stats_exclude_skipped_rejections(tmp_path):
    """rejected 按主失败原因互斥分区，多关同败不重复计数且四项之和等于 total。"""
    from qlworks.asset_catalog import FactorAssetCatalog

    with FactorAssetCatalog(root=tmp_path) as catalog:
        catalog.sync_candidate_pool(_pool_payload())
        pool = catalog.export_candidate_pool({})

    stats = pool["stats"]
    # 3 corr（F_CORR1/F_CORR2/F_MULTI1）+ 1 marginal（F_MULTI2）+ 1 direction（F_DIR1）+ 2 other
    assert stats["rejected_corr"] == 3
    assert stats["rejected_marginal"] == 1
    assert stats["rejected_direction"] == 1
    assert stats["rejected_total"] == len(pool["rejected"]) == 7
    assert stats["rejected_other"] == 2
    # 四项互斥分区之和必须等于 rejected 列表条数，杜绝多关同败或口径漂移
    assert (
        stats["rejected_corr"] + stats["rejected_marginal"]
        + stats["rejected_direction"] + stats["rejected_other"]
    ) == stats["rejected_total"]


def test_registry_meta_refresh_counts_assets(tmp_path):
    """registry.json meta 计数按 factor_assets，更新时间随同步刷新。"""
    from qlworks.asset_catalog import FactorAssetCatalog
    from qlworks.core.factor_registry import refresh_registry_meta

    # 纯函数口径：资产家族分布直接决定计数
    registry = {
        "meta": {"description": "旧", "updated_at": "2026-11-20 02:21:25", "warehouse_factor_count": 0},
        "family_map": {},
        "factors": [],
    }
    meta = refresh_registry_meta(
        registry,
        asset_families={"A": "quality", "B": "quality", "C": "risk", "D": None},
    )
    assert meta["warehouse_factor_count"] == 4
    assert meta["family_count"] == {"quality": 2, "risk": 1, "unknown": 1}
    assert meta["count_source"] == "factor_assets"
    assert meta["updated_at"] != "2026-11-20 02:21:25"

    # 目录链路：sync_projections 会按 factor_assets 重建 registry.json factors/family_map/meta
    with FactorAssetCatalog(root=tmp_path) as catalog:
        catalog.sync_candidate_pool(_pool_payload())
        reg_path = tmp_path / "factor_data" / "registry" / "registry.json"
        reg_path.parent.mkdir(parents=True, exist_ok=True)
        reg_path.write_text(json.dumps({
            "meta": {"updated_at": "2026-11-20 02:21:25", "warehouse_factor_count": 0},
            "family_map": {"legacy": ["LEGACY_NOT_ASSET"]},
            "factors": [
                {"name": "F_ADMIT", "tier": "satellite", "version_history": [{"tier": "watch"}]},
                {"name": "LEGACY_NOT_ASSET", "tier": "watch"},
            ],
        }, ensure_ascii=False), encoding="utf-8")
        catalog.sync_projections(tmp_path)

    written = json.loads(reg_path.read_text(encoding="utf-8"))
    assert written["meta"]["warehouse_factor_count"] > 0
    assert written["meta"]["count_source"] == "factor_assets"
    assert written["meta"]["updated_at"] != "2026-11-20 02:21:25"
    # meta / factors / family_map 必须同源一致
    factor_names = [e["name"] for e in written["factors"]]
    assert len(factor_names) == written["meta"]["warehouse_factor_count"]
    assert len(set(factor_names)) == len(factor_names)
    assert "LEGACY_NOT_ASSET" not in factor_names  # 非资产目录历史条目被清理
    assert all(e.get("family") for e in written["factors"])
    by_family = {}
    for e in written["factors"]:
        by_family[e["family"]] = by_family.get(e["family"], 0) + 1
    assert by_family == written["meta"]["family_count"]
    assert {f: sorted(v) for f, v in written["family_map"].items()} == {
        f: sorted(e["name"] for e in written["factors"] if e["family"] == f)
        for f in by_family
    }
    assert sum(len(v) for v in written["family_map"].values()) == len(factor_names)
    # 既有评测字段保留，家族由资产目录覆盖
    admit = next(e for e in written["factors"] if e["name"] == "F_ADMIT")
    assert admit["tier"] == "satellite" and admit["version_history"] == [{"tier": "watch"}]
    assert admit["family"] == "quality"


def test_reconcile_registry_entries_pure_function(tmp_path):
    """reconcile_registry_entries 以资产家族映射重建三项口径且保留既有字段。"""
    from qlworks.core.factor_registry import reconcile_registry_entries

    registry = {
        "meta": {"description": "旧"},
        "family_map": {},
        "factors": [
            {"name": "A", "tier": "satellite", "version_history": [1]},
            {"name": "STALE", "tier": "watch"},
        ],
    }
    reconcile_registry_entries(registry, {"A": "quality", "B": None})
    assert [e["name"] for e in registry["factors"]] == ["A", "B"]
    assert registry["factors"][0]["tier"] == "satellite"
    assert registry["factors"][0]["version_history"] == [1]
    assert {e["name"]: e["family"] for e in registry["factors"]} == {
        "A": "quality", "B": "unknown",
    }
    assert registry["family_map"] == {"quality": ["A"], "unknown": ["B"]}
    assert registry["meta"]["warehouse_factor_count"] == 2
    assert registry["meta"]["family_count"] == {"quality": 1, "unknown": 1}


def test_admitted_archive_active_only_excludes_retired(tmp_path):
    """active 版归档投影只含 admitted，全量版保留 retired 定义。"""
    from qlworks.asset_catalog import FactorAssetCatalog

    archive = {
        "strategy_name": "mining_admitted",
        "factors": [
            {"name": "M_ACTIVE01", "expression": {"qlib": "Mean($close, 5)"},
             "logic": {"expected_direction": "positive"},
             "mining_meta": {"fingerprint": "active0000000001", "label_horizon": 5},
             "status": "admitted"},
            {"name": "M_RETIRE01", "expression": {"qlib": "Std($high, 5)"},
             "mining_meta": {"fingerprint": "retire0000000001", "label_horizon": 5},
             "status": "retired"},
        ],
    }
    with FactorAssetCatalog(root=tmp_path) as catalog:
        catalog.sync_admitted_archive(archive)
        catalog.sync_admitted_archive(
            {"strategy_name": "mining_admitted", "factors": [
                {"name": "M_RETIRE01", "expression": {"qlib": "Std($high, 5)"},
                 "mining_meta": {"fingerprint": "retire0000000001"},
                 "status": "retired"},
            ]},
        )
        full = catalog.export_admitted_archive()
        active = catalog.export_admitted_archive(active_only=True)

    full_status = {f["name"]: f["status"] for f in full["factors"]}
    assert full_status["M_ACTIVE01"] == "admitted"
    assert full_status["M_RETIRE01"] == "retired"
    assert active["active_only"] is True
    assert [f["name"] for f in active["factors"]] == ["M_ACTIVE01"]
    # 头部必须声明为归档兼容投影，不能自称训练清单
    assert "归档兼容投影" in full["description"]


def test_alpha_admit_stats_excludes_risk_family(tmp_path, monkeypatch):
    """账本 admit 中的 risk 家族 / risk_staged 资产不计入 Alpha 入池数。"""
    run_daily = _load_run_daily()
    db = tmp_path / "trials.db"
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE trials (fingerprint TEXT, family TEXT, verdict TEXT)")
    conn.execute(
        "CREATE TABLE factor_assets (name TEXT, fingerprint TEXT, status TEXT)"
    )
    conn.executemany(
        "INSERT INTO trials VALUES (?, ?, ?)",
        [
            ("fp_alpha1", "momentum_price", "admit"),
            ("fp_alpha2", "value", "admit"),
            ("fp_risk1", "risk", "admit"),
            ("fp_risk2", "risk", "admit"),
            ("fp_computed", "quality", "computed"),
        ],
    )
    conn.executemany(
        "INSERT INTO factor_assets VALUES (?, ?, ?)",
        [
            ("M_ALPHA1", "fp_alpha1", "admitted"),
            ("M_ALPHA2", "fp_alpha2", "admitted"),
            ("M_RISK1", "fp_risk1", "risk_staged"),
            ("M_RISK2", "fp_risk2", "admitted"),  # 家族 risk 仍要排除
        ],
    )
    conn.commit()
    conn.close()
    monkeypatch.setattr(run_daily, "LEDGER_DB", db)

    stats = run_daily._alpha_admit_stats()
    assert stats["admit_raw"] == 4
    assert stats["alpha_admit"] == 2
    assert sorted(stats["excluded_risk"]) == ["M_RISK1", "M_RISK2"]


def test_resolve_promote_limit_explicit_wins_and_default_kept():
    """显式 --promote-limit 优先，默认批量仍为 6。"""
    run_daily = _load_run_daily()
    limit, reason = run_daily.resolve_promote_limit(9, adaptive=True, depths={"deferred": 999, "computed": 999})
    assert limit == 9 and "显式" in reason
    limit, reason = run_daily.resolve_promote_limit(None, adaptive=False, depths={"deferred": 999, "computed": 999})
    assert limit == run_daily.DEFAULT_PROMOTE_LIMIT == 6
    assert "默认批量" in reason


def test_resolve_promote_limit_adaptive_scales_with_backlog():
    """积压达到阈值后放大到 12~20，越深越大，且不超过上限。"""
    run_daily = _load_run_daily()
    # 未达阈值 → 默认
    limit, _ = run_daily.resolve_promote_limit(None, adaptive=True, depths={"deferred": 199, "computed": 49})
    assert limit == 6
    # deferred 刚达阈值（severity=1.0）→ 下限 12
    limit, _ = run_daily.resolve_promote_limit(None, adaptive=True, depths={"deferred": 200, "computed": 0})
    assert limit == 12
    # computed 达 2 倍阈值（severity=2.0）→ 上限 20
    limit, _ = run_daily.resolve_promote_limit(None, adaptive=True, depths={"deferred": 0, "computed": 100})
    assert limit == 20
    # 积压极深也封顶 20
    limit, _ = run_daily.resolve_promote_limit(None, adaptive=True, depths={"deferred": 5000, "computed": 5000})
    assert limit == 20
    # 自定义上限生效
    limit, _ = run_daily.resolve_promote_limit(
        None, adaptive=True, depths={"deferred": 400, "computed": 0}, max_limit=16
    )
    assert limit == 16


def test_rank_queue_rows_round_robins_families_and_horizons(promote_mod):
    """积压排序按家族轮询，同族内再按周期轮询，避免单一家族/周期吃满名额。"""
    rows = [
        {"trial_id": 1, "fingerprint": "mp_h5_a", "family": "momentum_price", "horizon": 5,
         "ic_mean": 0.05, "icir": 1.0, "win_rate": 0.6, "coverage": 0.9, "gate_json": "{}"},
        {"trial_id": 2, "fingerprint": "mp_h5_b", "family": "momentum_price", "horizon": 5,
         "ic_mean": 0.04, "icir": 0.9, "win_rate": 0.6, "coverage": 0.9, "gate_json": "{}"},
        {"trial_id": 3, "fingerprint": "mp_h20", "family": "momentum_price", "horizon": 20,
         "ic_mean": 0.03, "icir": 0.8, "win_rate": 0.6, "coverage": 0.9, "gate_json": "{}"},
        {"trial_id": 4, "fingerprint": "quality_h5", "family": "quality", "horizon": 5,
         "ic_mean": 0.02, "icir": 0.7, "win_rate": 0.6, "coverage": 0.9, "gate_json": "{}"},
        {"trial_id": 5, "fingerprint": "value_h20", "family": "value", "horizon": 20,
         "ic_mean": 0.01, "icir": 0.6, "win_rate": 0.6, "coverage": 0.9, "gate_json": "{}"},
    ]

    ranked = [r["fingerprint"] for r in promote_mod._rank_queue_rows(rows)]
    # quality 优先于 value，value 优先于 momentum_price；mp 内部 5d/20d 轮询交替
    assert ranked[:3] == ["quality_h5", "value_h20", "mp_h5_a"]
    assert ranked[3:] == ["mp_h20", "mp_h5_b"]
