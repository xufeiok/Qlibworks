"""入池因子导出过滤与审计增量缓存的回归测试。

覆盖：
  1) export_admitted_factor_sets 在存在审计登记档时只导出 pre_cutoff_gate_pass=True 的因子，
     未审计 / 门未过的因子写入 _meta.audit_skipped；
  2) 审计增量缓存签名（暴露/OOS）随表达式、周期、区间变化而失效。
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))


@pytest.fixture(scope="module")
def audit_mod():
    """加载 audit_admitted_factors.py（scripts 目录不是包）。"""
    path = ROOT / "scripts" / "mining" / "audit_admitted_factors.py"
    spec = importlib.util.spec_from_file_location("audit_admitted_p2", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _seed_admitted(tmp_path: Path, names: tuple[str, ...]) -> None:
    """写入 admitted 因子（h5）到统一资产目录，供导出过滤测试使用。"""
    from qlworks.asset_catalog import FactorAssetCatalog

    archive = {
        "strategy_name": "mining_admitted",
        "factors": [
            {
                "name": name,
                "expression": {"qlib": f"Mean($close, {5 + i})"},
                "category": "momentum_price",
                "logic": {"expected_direction": "positive"},
                "mining_meta": {"fingerprint": f"{name.lower()}fp".ljust(16, "0"),
                                "label_horizon": 5},
                "status": "admitted",
            }
            for i, name in enumerate(names)
        ],
    }
    with FactorAssetCatalog(root=tmp_path) as catalog:
        catalog.sync_admitted_archive(archive)


def test_export_admitted_factor_sets_filters_unaudited_and_failed(tmp_path):
    """导出只含审计通过因子；未审计/未过门因子进 audit_skipped。"""
    from qlworks.asset_catalog import FactorAssetCatalog

    _seed_admitted(tmp_path, ("M_PASS001", "M_FAIL001", "M_NOAUDIT1"))
    audit_dir = tmp_path / "factor_data" / "reports" / "admitted_audit"
    audit_dir.mkdir(parents=True, exist_ok=True)
    (audit_dir / "factor_audit_registry.json").write_text(json.dumps({
        "_meta": {"updated_at": "2026-12-21T00:00:00", "oos_end": "2026-12-11"},
        "factors": {
            "M_PASS001": {
                "pre_cutoff_gate_pass": True,
                "exposure": {"price_fail": False, "price_r2": 0.05, "resid_keep": 0.9,
                             "indmv_fail": False, "indmv_keep": 0.8},
                "homogeneity": {"level": "ok", "max_abs_corr": 0.2},
                "oos": {"status": "通过", "ic_oos": 0.03, "icir_nw_oos": 1.5, "t_nw_oos": 2.5},
                "verdict": {"status": "通过", "red_flags": [], "warn_flags": []},
                "audited_at": "2026-12-21T00:00:00",
            },
            "M_FAIL001": {
                "pre_cutoff_gate_pass": False,
                "exposure": {"price_fail": True, "price_r2": 0.42, "indmv_keep": 0.3},
                "homogeneity": {"level": "red", "max_abs_corr": 0.81},
                "verdict": {"status": "需处理", "red_flags": ["价格暴露门未过"]},
            },
        },
    }, ensure_ascii=False), encoding="utf-8")

    with FactorAssetCatalog(root=tmp_path) as catalog:
        written = catalog.export_admitted_factor_sets(tmp_path)

    payload = json.loads(
        (tmp_path / "factor_data" / "factor_sets" / "mining_admitted_h5.json").read_text(encoding="utf-8")
    )
    assert written and payload["_meta"]["audited_only"] is True
    assert [f["name"] for f in payload["factors"]] == ["M_PASS001"]
    # 审计摘要随因子写入，供训练端查看监测字段
    audit = payload["factors"][0]["audit"]
    assert audit["pre_cutoff_gate_pass"] is True
    assert audit["oos_status"] == "通过"

    skipped = {x["name"]: x["reason"] for x in payload["_meta"]["audit_skipped"]}
    assert "未审计" in skipped["M_NOAUDIT1"]
    assert "审计门未通过" in skipped["M_FAIL001"]
    # 未过门因子附诊断字段，便于排查
    fail = next(x for x in payload["_meta"]["audit_skipped"] if x["name"] == "M_FAIL001")
    assert fail["price_r2"] == 0.42 and fail["max_abs_corr"] == 0.81


def test_export_admitted_factor_sets_without_registry_exports_all(tmp_path):
    """无审计登记档时保持旧口径全量导出并标注 audited_only=False。"""
    from qlworks.asset_catalog import FactorAssetCatalog

    _seed_admitted(tmp_path, ("M_ANY0001", "M_ANY0002"))
    with FactorAssetCatalog(root=tmp_path) as catalog:
        catalog.export_admitted_factor_sets(tmp_path)

    payload = json.loads(
        (tmp_path / "factor_data" / "factor_sets" / "mining_admitted_h5.json").read_text(encoding="utf-8")
    )
    assert payload["_meta"]["audited_only"] is False
    assert {f["name"] for f in payload["factors"]} == {"M_ANY0001", "M_ANY0002"}
    assert all("audit" not in f for f in payload["factors"])


def test_exposure_cache_signature_invalidates_on_change(audit_mod):
    """暴露缓存签名随表达式/周期/样本量变化；一致时复用、不一致时重算。"""
    base = audit_mod._exposure_sig("Mean($close, 5)", 5, 800)
    assert base == audit_mod._exposure_sig("Mean($close, 5)", 5, 800)
    assert base != audit_mod._exposure_sig("Mean($close, 10)", 5, 800)
    assert base != audit_mod._exposure_sig("Mean($close, 5)", 20, 800)
    assert base != audit_mod._exposure_sig("Mean($close, 5)", 5, 500)
    # 股票池与数据源签名必须参与缓存键（P2-1：换池/重物化数据后旧结果不得复用）
    assert base != audit_mod._exposure_sig("Mean($close, 5)", 5, 800,
                                          instruments="all_stock", source_sig="src-a")
    assert audit_mod._exposure_sig("Mean($close, 5)", 5, 800, instruments="main_board",
                                   source_sig="src-a") != \
        audit_mod._exposure_sig("Mean($close, 5)", 5, 800, instruments="main_board",
                                source_sig="src-b")
    assert base.startswith("exp_v2|")

    groups = {5: [{"name": "M_ABC", "expression": "Mean($close, 5)", "category": "momentum_price"}]}
    # 用真实数据源签名构造缓存命中记录（run_exposure_audit 内部按同一口径计算）
    real_sig = audit_mod._audit_source_sig(audit_mod.QLIB_DATA_DIR, "main_board")
    hit = {"M_ABC": {"exposure": {
        "_exposure_sig": audit_mod._exposure_sig("Mean($close, 5)", 5, audit_mod.LITE_N,
                                                 instruments="main_board", source_sig=real_sig),
        "price_r2": 0.1,
    }}}

    class _NoLiteEval:
        def __init__(self, *args, **kwargs):
            raise RuntimeError("缓存命中时不应重建 LiteEval 面板")

    import pytest as _pytest

    original = audit_mod.LiteEval
    audit_mod.LiteEval = _NoLiteEval
    try:
        # 签名一致 → 全命中，直接返回缓存，不构造面板
        out = audit_mod.run_exposure_audit(groups, cached=hit, instruments="main_board",
                                           qlib_data_dir=audit_mod.QLIB_DATA_DIR)
        assert out["cached"] == 1
        assert out["records"]["M_ABC"]["price_r2"] == 0.1
        # 表达式变化 → 签名失效，必须重算（此处用哨兵异常证明走到了 LiteEval）
        stale_groups = {5: [{"name": "M_ABC", "expression": "Mean($close, 9)",
                             "category": "momentum_price"}]}
        with _pytest.raises(RuntimeError, match="不应重建"):
            audit_mod.run_exposure_audit(stale_groups, cached=hit, instruments="main_board",
                                         qlib_data_dir=audit_mod.QLIB_DATA_DIR)
        # 股票池变化 → 缓存失效（自定义池不得复用默认池结果）
        with _pytest.raises(RuntimeError, match="不应重建"):
            audit_mod.run_exposure_audit(groups, cached=hit, instruments="all_stock",
                                         qlib_data_dir=audit_mod.QLIB_DATA_DIR)
    finally:
        audit_mod.LiteEval = original


def test_audit_source_signature_tracks_data_source(audit_mod, tmp_path):
    """审计数据源签名随 qlib 数据内容变化（股票池文件/字段 bin 更新即失效）。"""
    from qlworks.config import QLIB_DATA_DIR

    base = audit_mod._audit_source_sig(QLIB_DATA_DIR, "main_board")
    assert base == audit_mod._audit_source_sig(QLIB_DATA_DIR, "main_board")
    assert base != audit_mod._audit_source_sig(QLIB_DATA_DIR, "all_stock")

    # 构造最小 qlib 数据目录：先无池文件，再补池文件 → 签名必须变化
    qdir = tmp_path / "qlib_data"
    (qdir / "instruments").mkdir(parents=True)
    (qdir / "calendars").mkdir(parents=True)
    (qdir / "calendars" / "day.txt").write_text("2020-01-02\n", encoding="utf-8")
    empty_sig = audit_mod._audit_source_sig(qdir, "main_board")
    (qdir / "instruments" / "main_board.txt").write_text("SH600000\t2020-01-02\t9999-12-31\n",
                                                        encoding="utf-8")
    filled_sig = audit_mod._audit_source_sig(qdir, "main_board")
    assert empty_sig != filled_sig


def test_oos_cache_signature_invalidates_on_change(audit_mod):
    """OOS 缓存签名随区间终点/表达式/周期/股票池/数据源变化。"""
    base = audit_mod._oos_sig("Mean($close, 5)", 5, "2026-12-11")
    assert base == audit_mod._oos_sig("Mean($close, 5)", 5, "2026-12-11")
    assert base != audit_mod._oos_sig("Mean($close, 5)", 5, "2026-12-18")
    assert base != audit_mod._oos_sig("Std($close, 5)", 5, "2026-12-11")
    assert base != audit_mod._oos_sig("Mean($close, 5)", 20, "2026-12-11")
    assert base != audit_mod._oos_sig("Mean($close, 5)", 5, "2026-12-11",
                                      instruments="all_stock", source_sig="src-a")
    assert base.startswith("oos_v2|")
