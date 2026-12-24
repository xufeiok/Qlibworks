"""warehouse meta 统一 schema 与账本回填测试。"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))


def _store(tmp_path: Path):
    from qlworks.evaluation.factor_store import FactorStore

    base = tmp_path / "factor_data"
    return FactorStore(SimpleNamespace(
        warehouse_dir=str(base / "warehouse"),
        factors_dir=str(base / "qualified_factors"),
        cache_dir=str(base / "cache"),
    ))


def test_compute_to_warehouse_writes_unified_meta(tmp_path, monkeypatch):
    """新计算因子必须自动写入表达式、血缘和统一 schema 版本。"""
    store = _store(tmp_path)
    dates = pd.bdate_range("2020-01-02", periods=5)
    idx = pd.MultiIndex.from_product(
        [["000001.SZ"], dates], names=["instrument", "datetime"]
    )
    df = pd.DataFrame({"value": np.arange(len(idx), dtype="float32")}, index=idx)
    monkeypatch.setattr(store, "_compute", lambda *_a, **_k: df.copy())

    expr = "Std(Log(Log($amount)), 5)"
    store.compute_to_warehouse(
        "M_ABCDEF12",
        expr,
        "2020-01-02",
        "2020-01-10",
        semantic_meta={
            "fingerprint": "abcdef1212345678",
            "family": "risk",
            "label_horizon": 5,
            "meaning": "自动生成表达式",
            "mining_meta": {"engine": "random", "label_horizon": 5},
        },
    )
    meta = store.get_warehouse_meta("M_ABCDEF12")
    assert meta is not None
    assert meta["meta_schema_version"] == "1.0"
    assert meta["expression"]["qlib"] == expr
    assert meta["fingerprint"] == "abcdef1212345678"
    assert meta["family"] == "risk"
    assert meta["label_horizon"] == 5
    assert meta["data_range"]["total_records"] == len(idx)
    assert meta["mining_meta"]["engine"] == "random"


def test_duckdb_financial_skips_unsupported_comparison_ops():
    """Gt 等比较算子在 DuckDB 财务路径应回退 Qlib，而不是生成错误 SQL。"""
    from qlworks.evaluation.factor_store import FactorStore

    expr = "Abs(Sum(Gt($dt_netprofit_yoy, $current_ratio), 60))"
    assert FactorStore._qlib_to_duckdb(expr) is None
    assert FactorStore._qlib_to_duckdb("Gt($roe, $roa)") is None


def test_duckdb_skips_ema_and_mixed_price_financial_expressions():
    """EMA 和量价+财务混合表达式应整体回退 Qlib，避免分别进入错误的 DuckDB 表。"""
    from qlworks.evaluation.factor_store import FactorStore

    assert FactorStore._qlib_to_duckdb("EMA($dv_ttm, 120)") is None
    assert FactorStore._qlib_to_duckdb("$open / Ref($roe, 20)") is None
    assert FactorStore._qlib_to_duckdb(
        "$close / Abs(Min(($grossprofit_margin * $roa), 10))"
    ) is None
    store = FactorStore.__new__(FactorStore)
    assert store._try_duckdb(
        "M_EMA", "EMA($dv_ttm, 120)", "2020-01-01", "2020-12-31"
    ) is None
    assert store._try_duckdb_financial(
        "M_MIXED", "$close / $roe", "2020-01-01", "2020-12-31"
    ) is None


def test_duckdb_skips_nested_window_and_financial_rolling_expressions():
    """嵌套滚动窗口与财务滚动表达式应直接回退 Qlib，不生成非法 SQL。"""
    from qlworks.evaluation.factor_store import FactorStore

    # 嵌套窗口：外层 Qlib 算子无法翻译，残留 Min(Sum(...)) 会触发窗口嵌套错误
    assert FactorStore._qlib_to_duckdb("Min(Sum(Std($close, 250), 250), 20)") is None
    assert FactorStore._qlib_to_duckdb("Max(Mean($close, 5), 20)") is None
    # 财务字段 + 滚动算子：forward-fill 的 arg_max / WHERE 无法求值窗口函数
    assert FactorStore._qlib_to_duckdb("Max($dt_netprofit_yoy, 5)") is None
    assert FactorStore._qlib_to_duckdb("Min($dt_netprofit_yoy, 10)") is None
    assert FactorStore._qlib_to_duckdb("Ref($roe, 20)") is None
    # 正常单层窗口表达式仍应翻译成功
    assert FactorStore._qlib_to_duckdb("Max($close, 5)") is not None
    assert FactorStore._qlib_to_duckdb("$close / Mean($close, 5)") is not None

    store = FactorStore.__new__(FactorStore)
    # 显式 duckdb_expr 传入嵌套窗口 / 财务窗口同样拦截
    assert store._try_duckdb(
        "M_NEST", "", "2020-01-01", "2020-12-31",
        duckdb_expr=(
            "MIN(SUM(STDDEV(close) OVER (PARTITION BY ts_code ORDER BY trade_date)) "
            "OVER (PARTITION BY ts_code ORDER BY trade_date))"
        ),
    ) is None
    assert store._try_duckdb_financial(
        "M_FINWIN", "Max($dt_netprofit_yoy, 5)", "2020-01-01", "2020-12-31"
    ) is None
    assert store._try_duckdb_financial(
        "M_FINWIN2", "roe", "2020-01-01", "2020-12-31",
        duckdb_expr="MAX(dt_netprofit_yoy) OVER (PARTITION BY ts_code ORDER BY trade_date)",
    ) is None
    # 纯财务简单表达式：日频路径直接跳过，交给财务 forward-fill 路径
    assert store._try_duckdb("M_FIN", "roe", "2020-01-02", "2020-12-31") is None


def test_pledge_stat_uses_existing_end_date_column():
    """ClickHouse pledge_stat 无 ann_date，财务路径应使用真实存在的 end_date。"""
    from qlworks.evaluation.factor_store import EXTRA_FINANCIAL_TABLES

    assert EXTRA_FINANCIAL_TABLES["pledge_ratio"] == (
        "pledge_stat",
        "pledge_ratio",
        "end_date",
    )


def test_backfill_warehouse_meta_recovers_expression_from_ledger(tmp_path):
    """旧最小 meta 应从 trials.db 回填表达式、状态和统一字段。"""
    from qlworks.mining.ledger import Ledger, TrialRecord

    base = tmp_path / "factor_data"
    wh = base / "warehouse" / "M_ABCDEF12"
    wh.mkdir(parents=True)
    (base / "mining").mkdir(parents=True)
    old_meta = {
        "factor_name": "M_ABCDEF12",
        "data_version": "3.0",
        "updated_at": "2020-01-01 00:00:00",
        "data_range": {
            "years": [2020],
            "first_date": "2020-01-02",
            "last_date": "2020-01-10",
            "total_records": 5,
            "unique_stocks": 1,
        },
    }
    (wh / "meta.json").write_text(
        json.dumps(old_meta, ensure_ascii=False), encoding="utf-8"
    )
    led = Ledger(str(base / "mining" / "trials.db"))
    led.record(TrialRecord(
        fingerprint="abcdef1212345678",
        expr_qlib="Std(Log(Log($amount)), 5)",
        family="risk",
        horizon=5,
        verdict="computed",
        extra={"deep_tier": "watch"},
    ))
    led.close()

    store = _store(tmp_path)
    stats = store.backfill_warehouse_meta("M_*", apply=True)
    assert stats["scanned"] == 1
    assert stats["expression_found"] == 1
    assert stats["updated"] == 1
    meta = store.get_warehouse_meta("M_ABCDEF12")
    assert meta["expression"]["qlib"] == "Std(Log(Log($amount)), 5)"
    assert meta["fingerprint"] == "abcdef1212345678"
    assert meta["family"] == "risk"
    assert meta["label_horizon"] == 5
    assert meta["verdict"] == "computed"
    assert meta["evaluation_tier"] == "watch"
    assert meta["meta_schema_version"] == "1.0"
    assert meta["data_range"] == old_meta["data_range"]


def _tiny_frame(start="2020-01-02", periods=5):
    dates = pd.bdate_range(start, periods=periods)
    idx = pd.MultiIndex.from_product(
        [["000001.SZ"], dates], names=["instrument", "datetime"]
    )
    return pd.DataFrame({"value": np.arange(len(idx), dtype="float32")}, index=idx)


def test_scratch_compute_keeps_warehouse_clean_and_materializes_later(
    tmp_path, monkeypatch
):
    """深评计算应先写 scratch，通过后再物化正式 warehouse 并删除临时区。"""
    store = _store(tmp_path)
    monkeypatch.setattr(store, "_compute", lambda *_a, **_k: _tiny_frame())
    store.compute_to_scratch(
        "M_SCRATCH",
        "Mean($close, 5)",
        "2020-01-02",
        "2020-01-08",
        semantic_meta={"fingerprint": "scratch0000000001", "family": "momentum_price"},
    )
    assert store._scratch_data_path("M_SCRATCH").exists()
    assert not store._warehouse_data_path("M_SCRATCH").exists()
    assert store.get_scratch_meta("M_SCRATCH")["storage_state"] == "scratch"
    assert store.load_from_scratch("M_SCRATCH", "2020-01-02", "2020-01-08") is not None

    result = store.materialize_from_scratch(
        "M_SCRATCH",
        "Mean($close, 5)",
        full_start="2020-01-02",
        full_end="2020-01-08",
        semantic_meta={"fingerprint": "scratch0000000001", "family": "momentum_price"},
    )
    assert result["materialized_rows"] > 0
    assert result["scratch_removed"] is True
    assert store._warehouse_data_path("M_SCRATCH").exists()
    meta = store.get_warehouse_meta("M_SCRATCH")
    assert meta["storage_state"] == "warehouse"
    assert meta["data_retained"] is True
    assert meta["expression"]["qlib"] == "Mean($close, 5)"


def test_compact_warehouse_only_keeps_protected_data(tmp_path):
    """存储收敛只删除非正式资产的数据，meta 与血缘字段保留。"""
    store = _store(tmp_path)
    df = _tiny_frame()
    store.save_warehouse_frame("M_KEEP", df)
    store.save_warehouse_frame("M_DROP", df)
    status_path = tmp_path / "factor_data" / "warehouse_status.json"
    status_path.write_text(
        json.dumps({"M_DROP": {"status": "ok"}, "M_KEEP": {"status": "ok"}}),
        encoding="utf-8",
    )
    stats = store.compact_warehouse_storage({"M_KEEP"}, pattern="M_*", apply=True)
    assert stats["candidates"] == 1
    assert stats["removed"] == 1
    assert store._warehouse_data_path("M_KEEP").exists()
    assert not store._warehouse_data_path("M_DROP").exists()
    meta = store.get_warehouse_meta("M_DROP")
    assert meta["storage_state"] == "metadata_only"
    assert meta["data_retained"] is False
    assert store.get_warehouse_years("M_DROP") == []
    assert "M_DROP" not in store.list_warehouse_factors()
    status_map = json.loads(status_path.read_text(encoding="utf-8"))
    assert status_map["M_DROP"]["status"] == "metadata_only"
    assert status_map["M_DROP"]["data_retained"] is False


def test_reconcile_warehouse_status_covers_all_warehouse_dirs(tmp_path):
    """仓库状态快照应覆盖所有因子目录，并保留已有统计字段。"""
    store = _store(tmp_path)
    store.save_warehouse_frame("M_DATA", _tiny_frame())
    status_path = tmp_path / "factor_data" / "warehouse_status.json"
    status_path.write_text(
        json.dumps({
            "M_DATA": {
                "status": "ok",
                "null_count": 1,
                "zero_count": 2,
                "valid_count": 7,
            }
        }),
        encoding="utf-8",
    )

    meta_dir = store.warehouse_dir / "AlphaMETA"
    meta_dir.mkdir()
    (meta_dir / "meta.json").write_text(
        json.dumps({
            "storage_state": "metadata_only",
            "data_retained": False,
            "data_range": {
                "years": [2020],
                "first_date": "2020-01-02",
                "last_date": "2020-01-08",
                "total_records": 5,
            },
            "archived_data_bytes": 1234,
            "data_removed_at": "2026-12-19 20:21:00",
        }),
        encoding="utf-8",
    )
    (store.warehouse_dir / "M_EMPTY").mkdir()

    store.reconcile_warehouse_status(write=True)

    status_map = json.loads(status_path.read_text(encoding="utf-8"))
    assert sorted(status_map) == ["AlphaMETA", "M_DATA", "M_EMPTY"]
    assert status_map["M_DATA"]["status"] == "ok"
    assert status_map["M_DATA"]["data_retained"] is True
    assert status_map["M_DATA"]["years"] == [2020]
    assert status_map["M_DATA"]["total_records"] == 5
    assert status_map["M_DATA"]["null_count"] == 1
    assert status_map["AlphaMETA"]["status"] == "metadata_only"
    assert status_map["AlphaMETA"]["data_retained"] is False
    assert status_map["AlphaMETA"]["archived_data_bytes"] == 1234
    assert status_map["AlphaMETA"]["archived_at"] == "2026-12-19 20:21:00"
    assert status_map["M_EMPTY"]["status"] == "empty"
    assert status_map["M_EMPTY"]["data_retained"] is False


def test_save_warehouse_frame_updates_warehouse_status(tmp_path):
    """新写入 warehouse 的因子应同步出现在状态快照中。"""
    store = _store(tmp_path)

    store.save_warehouse_frame("M_NEW", _tiny_frame())

    status_path = tmp_path / "factor_data" / "warehouse_status.json"
    assert status_path.exists()
    status_map = json.loads(status_path.read_text(encoding="utf-8"))
    assert status_map["M_NEW"]["status"] == "ok"
    assert status_map["M_NEW"]["data_retained"] is True
    assert status_map["M_NEW"]["total_records"] == 5


def test_scratch_ttl_cleanup(tmp_path, monkeypatch):
    """超过 TTL 的深评临时数据应可被清理。"""
    store = _store(tmp_path)
    monkeypatch.setattr(store, "_compute", lambda *_a, **_k: _tiny_frame())
    store.compute_to_scratch(
        "M_TTL",
        "Mean($close, 5)",
        "2020-01-02",
        "2020-01-08",
        ttl_days=0,
    )
    meta_path = store._scratch_meta_path("M_TTL")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["expires_at"] = "2020-01-01 00:00:00"
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    result = store.cleanup_scratch(max_age_days=0, dry_run=False)
    assert result["deleted"] == 1
    assert not store._scratch_dir("M_TTL").exists()


def test_training_scratch_cache_reuses_and_refreshes_ttl(tmp_path):
    """训练回退缓存应校验表达式/区间/股票池，并在命中后续期 TTL。"""
    store = _store(tmp_path)
    df = _tiny_frame()
    expr = "Mean($close, 5)"
    store.save_training_cache_frame(
        "M_HOT",
        df,
        expr,
        "2020-01-01",
        "2020-01-08",
        instruments=["000001.SZ"],
        ttl_days=1,
    )
    meta_before = store.get_scratch_meta("M_HOT")
    assert meta_before["cache_kind"] == "training_fallback"
    assert meta_before["cache_hits"] == 0
    assert not store._warehouse_data_path("M_HOT").exists()

    cached = store.load_training_cache(
        "M_HOT",
        expr,
        "2020-01-02",
        "2020-01-08",
        instruments=["000001.SZ"],
        ttl_days=7,
    )
    assert cached is not None and not cached.empty
    meta_after = store.get_scratch_meta("M_HOT")
    assert meta_after["cache_hits"] == 1
    assert meta_after["expires_at"] > meta_before["expires_at"]

    assert store.load_training_cache(
        "M_HOT", "Mean($close, 6)", "2020-01-02", "2020-01-08",
        instruments=["000001.SZ"],
    ) is None
    assert store.load_training_cache(
        "M_HOT", expr, "2020-01-02", "2020-01-09",
        instruments=["000001.SZ"],
    ) is None
    assert store.load_training_cache(
        "M_HOT", expr, "2020-01-02", "2020-01-08",
        instruments=["000002.SZ"],
    ) is None


def test_deep_eval_does_not_reuse_subset_training_scratch(tmp_path):
    """训练子股票池缓存不得被全市场深评误复用。"""
    store = _store(tmp_path)
    expr = "Mean($close, 5)"
    store.save_training_cache_frame(
        "M_SCOPE",
        _tiny_frame(),
        expr,
        "2020-01-01",
        "2020-01-08",
        instruments=["000001.SZ"],
    )
    calls = {"compute": 0}

    def fake_compute(*_args, **_kwargs):
        calls["compute"] += 1
        return _tiny_frame()

    store._compute = fake_compute
    store.compute_to_scratch("M_SCOPE", expr, "2020-01-02", "2020-01-08")
    assert calls["compute"] == 1
    assert store.get_scratch_meta("M_SCOPE")["cache_kind"] == "deep_eval"


def test_deep_eval_uses_scratch_when_warehouse_missing(tmp_path, monkeypatch):
    """深评缺正式仓库时应走 scratch，不在评估前提前写入 warehouse。"""
    from types import SimpleNamespace

    from qlworks.evaluation import deep_eval

    dates = pd.bdate_range("2020-01-02", periods=5)
    idx = pd.MultiIndex.from_product(
        [["000001.SZ"], dates], names=["instrument", "datetime"]
    )
    factor_df = pd.DataFrame({"value": np.arange(len(idx), dtype=float)}, index=idx)
    label_df = pd.DataFrame({"LABEL_5D": np.linspace(-0.1, 0.1, len(idx))}, index=idx)
    aux_df = pd.DataFrame({
        "circ_mv": 1e10, "sw_l1": "银行",
        "volume": 1e6, "change_pct": 0.0,
    }, index=idx)
    calls = {"scratch": 0, "warehouse": 0, "scratch_meta": 0}

    class FakeStore:
        def get_warehouse_meta(self, name):
            return None

        def has_warehouse_data(self, name, start, end):
            return False

        def compute_to_scratch(self, name, expr, start, end, **kwargs):
            calls["scratch"] += 1
            return {2020: len(idx)}

        def load_from_scratch(self, name, start, end):
            return factor_df.copy()

        def inject_scratch_meta(self, name, patch):
            calls["scratch_meta"] += 1

        def get_scratch_meta(self, name):
            return {"data_range": {"total_records": len(idx), "last_date": "2020-01-08"}}

        def compute_to_warehouse(self, *args, **kwargs):
            calls["warehouse"] += 1
            raise AssertionError("深评阶段不应直接写正式 warehouse")

    class FakeEvaluator:
        def __init__(self, config):
            self.config = config

        def _load_labels(self, start, end):
            return label_df.copy()

        def evaluate(self, name, df, category="satellite", report_extras=True,
                     factor_expr=None, **_kwargs):
            return {
                "qual_result": {"tier": "watch", "composite_score": 60.0},
                "ic_stats": {"ic_mean": 0.02, "icir": 0.8, "icir_nw": 0.7},
            }

    def fake_load_aux(index, start, end, qlib_dir, log=None):
        return aux_df

    monkeypatch.setattr("qlworks.evaluation.FactorStore", FakeStore)
    monkeypatch.setattr("qlworks.evaluation.runner.FactorEvaluator", FakeEvaluator)
    monkeypatch.setattr("qlworks.pipeline_config.FILTER_LIMIT_UPDOWN", False)
    monkeypatch.setattr(deep_eval, "_load_aux_frame", fake_load_aux)
    monkeypatch.setattr(deep_eval, "_condition_cache_key", lambda **_k: "testkey")
    monkeypatch.setattr(deep_eval, "_read_cache_frame", lambda *_a, **_k: None)
    monkeypatch.setattr(deep_eval, "_write_cache_frame", lambda *_a, **_k: None)
    monkeypatch.setattr(
        deep_eval,
        "_cache_file",
        lambda kind, horizon, key: tmp_path / f"{kind}_{horizon}.parquet",
    )

    inst_dir = tmp_path / "instruments"
    inst_dir.mkdir()
    (inst_dir / "main_board.txt").write_text(
        "000001.SZ 2010-01-01 9999-12-31\n", encoding="utf-8"
    )
    results = deep_eval.evaluate_factor_list(
        [{
            "name": "M_SCRATCH",
            "expr": "Mean($close, 5)",
            "category": "momentum_price",
            "label_horizon": 5,
        }],
        start_time="2020-01-02",
        end_time="2020-01-08",
        pool="main_board",
        qlib_data_dir=tmp_path,
        instruments_dir=inst_dir,
        report_extras=False,
        apply_eligibility_filter=False,
    )
    assert calls == {"scratch": 1, "warehouse": 0, "scratch_meta": 1}
    assert results[0]["storage_source"] == "scratch"
    assert results[0]["tier"] == "watch"
