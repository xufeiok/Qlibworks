"""账本、PIT 与统计准入可信度底座回归测试。

覆盖历史账本迁移、多重检验基数、DSR 带符号离散度、horizon 隔离、
可交易性过滤、股票池 PIT 裁剪和准入 fail-closed。
"""

from __future__ import annotations

import importlib.util
import json
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))


def _load_script(module_name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(module_name, ROOT / rel_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def mine_factors_mod():
    return _load_script("test_credibility_mine_factors", "scripts/mining/mine_factors.py")


@pytest.fixture(scope="module")
def promote_mod():
    return _load_script("test_credibility_promote", "scripts/mining/promote_pending.py")


def test_ledger_migrates_legacy_versions_and_keeps_history_baseline(tmp_path):
    """旧账本缺版本列时必须迁移，并让新面板校正继续包含历史试次。"""
    from qlworks.mining.ledger import (
        LEGACY_5D_LABEL_VERSION,
        LEGACY_PANEL_VERSION,
        Ledger,
        TrialRecord,
    )

    db_path = tmp_path / "trials.db"
    conn = sqlite3.connect(db_path)
    conn.executescript(
        """
        CREATE TABLE trials (
            trial_id INTEGER PRIMARY KEY AUTOINCREMENT,
            fingerprint TEXT NOT NULL UNIQUE,
            expr_qlib TEXT NOT NULL,
            engine TEXT DEFAULT 'template',
            family TEXT DEFAULT 'other',
            seed INTEGER DEFAULT 0,
            gen_params TEXT DEFAULT '',
            split TEXT DEFAULT 'mine',
            sample_cfg TEXT DEFAULT '',
            coverage REAL,
            ic_mean REAL,
            ic_std REAL,
            icir REAL,
            icir_nw REAL,
            win_rate REAL,
            n_weeks INTEGER,
            ic_weekly BLOB,
            max_corr_inlib REAL,
            max_corr_name TEXT DEFAULT '',
            gate_json TEXT DEFAULT '',
            verdict TEXT DEFAULT 'invalid',
            parent_ids TEXT DEFAULT '',
            cost_seconds REAL,
            created_at TEXT,
            updated_at TEXT
        );
        """
    )
    rng = np.random.default_rng(7)
    for i in range(25):
        blob = np.asarray(rng.normal(size=30), dtype=np.float32).tobytes()
        conn.execute(
            "INSERT INTO trials (fingerprint, expr_qlib, family, icir, ic_weekly, verdict) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (f"legacy_{i:02d}", "$close", "momentum_price", 0.2, blob, "deferred"),
        )
    conn.commit()
    conn.close()

    led = Ledger(str(db_path))
    migrated = led.conn.execute(
        "SELECT horizon, label_version, panel_version FROM trials LIMIT 1"
    ).fetchone()
    assert migrated["horizon"] == 5
    assert migrated["label_version"] == LEGACY_5D_LABEL_VERSION
    assert migrated["panel_version"] == LEGACY_PANEL_VERSION

    for i in range(2):
        led.record(
            TrialRecord(
                fingerprint=f"new_{i}",
                expr_qlib="$close",
                family="momentum_price",
                horizon=5,
                label_version="LABEL_5D",
                panel_version="new_panel",
                icir=0.3,
                ic_weekly=rng.normal(size=30),
                verdict="deferred",
            ),
            commit=False,
        )
    led.flush()

    assert len(led._load_ic_matrix(panel_version="new_panel")) == 2
    assert len(
        led._load_ic_matrix(panel_version="new_panel", include_legacy_panel=True)
    ) == 27
    corr = led.correction_level(horizon=5, panel_version="new_panel")
    assert corr["n_raw"] == 27
    assert corr["n_eff"] > 1.0
    assert corr["t_crit"] > 1.96
    assert corr["panel_scope"] == "current+legacy"
    led.close()


def test_ledger_icir_history_preserves_sign(tmp_path):
    """DSR 先验离散度必须使用带符号 ICIR，不能提前折叠为绝对值。"""
    from qlworks.mining.ledger import Ledger, TrialRecord

    led = Ledger(str(tmp_path / "trials.db"))
    led.record(
        TrialRecord(
            fingerprint="neg", expr_qlib="$close", family="momentum_price",
            horizon=5, panel_version="p1", icir=-0.5, verdict="deferred",
        ),
        commit=False,
    )
    led.record(
        TrialRecord(
            fingerprint="pos", expr_qlib="$close", family="momentum_price",
            horizon=5, panel_version="p1", icir=0.25, verdict="deferred",
        ),
        commit=True,
    )
    values = led.icir_history(panel_version="p1", horizon=5)
    assert sorted(values) == [-0.5, 0.25]
    led.close()


def test_sr_std_signed_distribution_not_abs_folded(mine_factors_mod):
    """带符号分布的标准差应高于折叠后的绝对值分布。"""
    signed = [-0.5, 0.5] * 50
    folded = [abs(v) for v in signed]
    signed_std = mine_factors_mod._sr_std_from_signed_history(signed, 10000)
    folded_std = mine_factors_mod._sr_std_from_signed_history(folded, 10000)
    assert signed_std > folded_std
    assert signed_std >= 0.5


def test_pbo_overlap_resample_step(mine_factors_mod):
    assert mine_factors_mod._overlap_resample_step(5) == 1
    assert mine_factors_mod._overlap_resample_step(20) == 4


def test_dedup_passing_isolates_horizon_and_risk(mine_factors_mod):
    """批内去重不得跨 5/20 日比较，risk 因子不参与 alpha 去重。"""
    series = pd.Series(np.linspace(-1, 1, 80))
    passing = [
        ("fp5a", 0.03, 0.5),
        ("fp5b", 0.02, 0.4),
        ("fp20", 0.04, 0.8),
        ("fprisk", 0.01, 0.01),
    ]
    wk_of = {fp: series for fp, _, _ in passing}
    h_of = {"fp5a": 5, "fp5b": 5, "fp20": 20, "fprisk": 5}
    fam = {"fp5a": "momentum_price", "fp5b": "momentum_price",
           "fp20": "quality", "fprisk": "risk"}
    kept, dups = mine_factors_mod._dedup_passing(
        passing, wk_of, h_of, fam, threshold=0.8
    )
    kept_fps = {x[0] for x in kept}
    assert kept_fps == {"fp5a", "fp20", "fprisk"}
    assert [fp for fp, _ in dups] == ["fp5b"]


def test_promote_effective_horizon_prefers_trial_column(promote_mod):
    assert promote_mod._effective_horizon({"horizon": 20}, {"horizon": 5}) == 20
    assert promote_mod._effective_horizon({"horizon": None}, {"horizon": 20}) == 20
    assert promote_mod._effective_horizon({}, {}) == 5


def test_admission_reads_scratch_series_cache_without_warehouse(tmp_path, monkeypatch):
    """深评 scratch 序列应能驱动方向和强度准入，无需提前写正式 warehouse。"""
    from qlworks.evaluation.factor_stats import (
        admit_factor,
        prime_series_cache_from_frame,
    )

    monkeypatch.setattr(
        "qlworks.pipeline_config.filter_df_by_instrument_periods",
        lambda df, **_kwargs: df,
    )
    codes = [f"000{i:03d}.sz" for i in range(1, 21)]
    dates = pd.bdate_range("2020-01-01", periods=80)
    idx = pd.MultiIndex.from_product([codes, dates], names=["instrument", "datetime"])
    base = np.linspace(-1.0, 1.0, len(codes))
    rng = np.random.default_rng(7)
    factor_values = np.repeat(base, len(dates)) + rng.normal(0, 0.5, len(idx))
    label_values = np.repeat(base, len(dates)) + rng.normal(0, 0.5, len(idx))
    factor_df = pd.DataFrame({"value": factor_values}, index=idx)
    label = pd.Series(label_values, index=idx, name="LABEL_5D")
    start, end = str(dates[0].date()), str(dates[-1].date())
    sub_periods = [
        ("P1", str(dates[0].date()), str(dates[26].date())),
        ("P2", str(dates[27].date()), str(dates[53].date())),
        ("P3", str(dates[54].date()), str(dates[-1].date())),
    ]
    warehouse_root = tmp_path / "warehouse"
    cache = {}
    prime_series_cache_from_frame(
        warehouse_root, "M_SCRATCH_ADMIT", start, end, factor_df, series_cache=cache
    )

    result = admit_factor(
        "M_SCRATCH_ADMIT",
        {"_tier": "satellite", "category": "quality"},
        [],
        pd.DataFrame(),
        label,
        {"max_correlation_existing": 0.7, "icir_improve_min": 0.0, "min_oos_icir": 0.5},
        sub_periods,
        start,
        end,
        warehouse_root=warehouse_root,
        horizon=5,
        series_cache=cache,
        allow_legacy_cost_gate=True,
    )

    assert result["direction_check"]["passed"] is True
    assert result["strength_check"]["passed"] is True
    assert result["admitted"] is True
    assert not (warehouse_root / "M_SCRATCH_ADMIT" / "data.parquet").exists()


def test_bridge_extract_factor_expression_supports_both_shapes():
    from qlworks.mining import bridge

    assert bridge.extract_factor_expression({"expr": " $close "}) == "$close"
    assert bridge.extract_factor_expression(
        {"expression": {"qlib": "Mean($close, 20)"}}
    ) == "Mean($close, 20)"
    assert bridge.extract_factor_expression({}) == ""


def test_filter_untradeable_labels_uses_horizon_and_is_fail_closed(monkeypatch):
    """20 日标签检查 T+20 停牌；过滤异常必须抛出 RuntimeError。"""
    from qlworks.factors import filter_utils as fu

    idx = pd.MultiIndex.from_tuples(
        [("000001.SZ", pd.Timestamp("2020-01-02"))],
        names=["instrument", "datetime"],
    )
    label_df = pd.DataFrame({"LABEL_20D": [0.1]}, index=idx)
    expressions = []

    class FakeD:
        @staticmethod
        def features(instruments, exprs, start_time, end_time, freq="day"):
            expressions.append(list(exprs))
            return pd.DataFrame({exprs[0]: [False]}, index=idx)

    monkeypatch.setattr(fu, "_HAS_QLIB", True)
    monkeypatch.setattr(fu, "D", FakeD, raising=False)
    out = fu.filter_untradeable_labels(
        label_df, ["000001.SZ"], "2020-01-01", "2020-02-01", horizon=20
    )
    assert len(out) == 1
    assert any("Ref($volume, -20) == 0" in e[0] for e in expressions)
    assert not any("Ref($volume, -5)" in e[0] for e in expressions)

    class BrokenD:
        @staticmethod
        def features(*_args, **_kwargs):
            raise RuntimeError("qlib down")

    monkeypatch.setattr(fu, "D", BrokenD, raising=False)
    with pytest.raises(RuntimeError):
        fu.filter_untradeable_labels(
            label_df, ["000001.SZ"], "2020-01-01", "2020-02-01", horizon=20
        )


def test_filter_new_stocks_uses_calendar_and_placeholder_rule(tmp_path):
    """次新股按交易日计数；2010 起点占位不作为真实 IPO 日。"""
    from qlworks.factors import filter_utils as fu

    (tmp_path / "instruments").mkdir(parents=True)
    (tmp_path / "calendars").mkdir(parents=True)
    cal = pd.bdate_range("2020-01-02", "2020-12-31")
    (tmp_path / "calendars" / "day.txt").write_text(
        "\n".join(d.strftime("%Y-%m-%d") for d in cal), encoding="utf-8"
    )
    (tmp_path / "instruments" / "all.txt").write_text(
        "OLD.SZ 2020-01-02 9999-12-31\n"
        "NEW.SZ 2020-06-01 9999-12-31\n"
        "DEAD.SZ 2020-01-02 2020-05-01\n",
        encoding="utf-8",
    )
    fu._load_stock_name_map.cache_clear()
    fu._load_calendar_dates.cache_clear()

    kept = fu._filter_new_stocks(
        ["OLD.SZ", "NEW.SZ", "DEAD.SZ"],
        "2020-07-01",
        min_days=100,
        data_dir=tmp_path,
    )
    assert kept == ["OLD.SZ"]
    fu._load_stock_name_map.cache_clear()
    fu._load_calendar_dates.cache_clear()


def test_st_periods_missing_fails_closed(tmp_path, monkeypatch):
    """ST 历史状态缺失时不能静默退化为不做 ST 过滤。"""
    from qlworks.factors import filter_utils as fu

    monkeypatch.delenv("TUSHARE_TOKEN", raising=False)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    fu._load_st_periods.cache_clear()
    with pytest.raises(RuntimeError, match="ST 历史状态"):
        fu._load_st_periods(tmp_path)
    fu._load_st_periods.cache_clear()


def test_filter_df_by_instrument_periods():
    from qlworks.pipeline_config import filter_df_by_instrument_periods

    idx = pd.MultiIndex.from_tuples(
        [
            ("A", pd.Timestamp("2020-01-10")),
            ("A", pd.Timestamp("2020-02-01")),
            ("B", pd.Timestamp("2020-02-01")),
        ],
        names=["instrument", "datetime"],
    )
    df = pd.DataFrame({"value": [1, 2, 3]}, index=idx)
    out = filter_df_by_instrument_periods(
        df, periods=[("A", "2020-01-15", "2020-02-15")]
    )
    assert out["value"].tolist() == [2]


def test_factor_store_pit_industry_and_pledge_end_date():
    from qlworks.evaluation.factor_store import FactorStore, EXTRA_FINANCIAL_TABLES

    sql = FactorStore.__new__(FactorStore)._build_adj_sql(
        "2020-01-01", "2020-12-31"
    )
    assert "toDate(sw.in_date) <= toDate(p.trade_date)" in sql
    assert "toDate(sw.out_date) >= toDate(p.trade_date)" in sql
    assert "GROUP BY ts_code) sw" not in sql
    assert EXTRA_FINANCIAL_TABLES["pledge_ratio"][2] == "end_date"


def test_newey_west_min_lags_supports_overlapping_20d_labels():
    from qlworks.evaluation.ic_analysis import calc_newey_west_tstat

    series = pd.Series(np.random.default_rng(3).normal(size=120))
    result = calc_newey_west_tstat(series, min_lags=19)
    assert result["nw_lags"] >= 19


def test_dk_label_strict_exposures_fails_closed():
    from qlworks.evaluation.label_pipeline import build_dk_label

    df = pd.DataFrame(
        {
            "datetime": pd.to_datetime(["2020-01-02"] * 30),
            "LABEL_5D": np.linspace(-0.1, 0.1, 30),
            "sw_l1": [1] * 30,
        }
    )
    with pytest.raises(ValueError, match="市值暴露"):
        build_dk_label(
            df, "LABEL_5D", "sw_l1", "circ_mv", strict_exposures=True
        )


def test_admission_gates_fail_closed():
    from qlworks.evaluation import factor_stats as fs

    passed, reasons = fs.check_correlation(
        "new", [{"name": "old"}], pd.DataFrame(), threshold=0.7
    )
    assert passed is False
    assert reasons

    passed, _ = fs.check_marginal_contribution(
        "new", [{"name": "old"}], None, pd.DataFrame(),
        "2020-01-01", "2022-12-31", [("2020", "2020-01-01", "2020-12-31")],
        warehouse_root=Path("."), allow_legacy_compatibility=True,
    )
    assert passed is False

    passed, _ = fs.check_direction_consistency(
        "new", None, "2020-01-01", "2022-12-31",
        [("2020", "2020-01-01", "2020-12-31")],
        warehouse_root=Path("."),
    )
    assert passed is False

    passed, _ = fs.check_oos_strength(
        "new", None, "2020-01-01", "2022-12-31",
        min_icir=0.5, warehouse_root=Path("."),
    )
    assert passed is False


def test_marginal_contribution_isolates_horizon():
    """边际贡献只与同标签周期的候选池因子比较。"""
    from qlworks.evaluation import factor_stats as fs

    passed, detail = fs.check_marginal_contribution(
        "new5",
        [{"name": "old20", "label_horizon": 20}],
        None,
        None,
        "2020-01-01",
        "2022-12-31",
        [("2020", "2020-01-01", "2020-12-31")],
        warehouse_root=None,
        horizon=5,
        allow_legacy_compatibility=True,
    )
    assert passed is False
    assert "标签缺失" in detail

    passed2, detail2 = fs.check_marginal_contribution(
        "new20",
        [{"name": "old20", "label_horizon": 20}],
        None,
        None,
        "2020-01-01",
        "2022-12-31",
        [("2020", "2020-01-01", "2020-12-31")],
        warehouse_root=None,
        horizon=20,
        allow_legacy_compatibility=True,
    )
    assert passed2 is False
    assert "标签缺失" in detail2


def test_candidate_pool_atomic_write(tmp_path):
    from qlworks.evaluation.factor_stats import save_candidate_pool

    path = tmp_path / "candidate_pool.json"
    pool = {"factors": [], "watchlist": [], "rejected": [], "_meta": {}, "stats": {}}
    save_candidate_pool(pool, path)
    assert json.loads(path.read_text(encoding="utf-8"))["factors"] == []
    assert not list(tmp_path.glob("*.tmp"))


def test_admit_entry_persists_label_horizon():
    from qlworks.evaluation.factor_stats import admit_entry

    entry = admit_entry(
        "M_TEST0001",
        {
            "category": "quality",
            "label_horizon": 20,
            "logic": {"expected_direction": "positive"},
        },
        {},
        "satellite",
        0.02,
        1.2,
    )
    assert entry is not None
    assert entry["label_horizon"] == 20


def test_reference_cache_path_includes_sample_and_fields_sig(tmp_path, monkeypatch):
    from qlworks.mining.lite_eval import LiteEval

    ev = LiteEval(n_instruments=20, cache_dir=str(tmp_path))
    monkeypatch.setattr(ev, "_sample_sig", lambda: "abc12345")
    monkeypatch.setattr(ev, "_fields_sig", lambda: "def67890")
    path = ev._reference_cache_path(20)
    name = path.name
    assert name.startswith("ref_v2_h20_")
    assert "abc12345" in name
    assert "def67890" in name
