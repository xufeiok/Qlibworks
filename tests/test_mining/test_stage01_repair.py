"""阶段 0/1 可信度修复回归测试。

覆盖研究协议、数值稳定、相关性分母、成本后边际、ST 资格、
Walk-Forward 硬门与 OOS 访问账本；全部使用合成数据，不依赖外部行情。
"""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_SRC = Path(__file__).resolve().parents[2] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))


def test_research_protocol_freezes_boundaries():
    """阶段窗口必须有序，且 2023+ 标记为已访问验证集。"""
    from qlworks.pipeline_config import RESEARCH_PROTOCOL

    assert RESEARCH_PROTOCOL.mining_start < RESEARCH_PROTOCOL.mining_end
    assert RESEARCH_PROTOCOL.mining_end < RESEARCH_PROTOCOL.admission_start
    assert RESEARCH_PROTOCOL.admission_start < RESEARCH_PROTOCOL.admission_cutoff
    assert RESEARCH_PROTOCOL.validation_start == RESEARCH_PROTOCOL.admission_cutoff
    assert RESEARCH_PROTOCOL.validation_status == "touched_validation"
    assert RESEARCH_PROTOCOL.purge_days(20) >= 20
    assert replace(
        RESEARCH_PROTOCOL, validation_status="sealed"
    ).version() != RESEARCH_PROTOCOL.version()


def _centered_ols_reference(vals: np.ndarray, w: int):
    """用中心化后的显式公式生成 resid/r2/slope 参考值。"""
    n = len(vals)
    resi = np.full(n, np.nan, dtype=float)
    rsq = np.full(n, np.nan, dtype=float)
    slope = np.full(n, np.nan, dtype=float)
    for i in range(1, n):
        y = vals[max(0, i - w + 1):i + 1]
        x = np.arange(len(y), dtype=float)
        x_mean = x.mean()
        yc = y - y[0]
        ym = yc.mean()
        denom = ((x - x_mean) ** 2).sum()
        b = float(((x - x_mean) * (yc - ym)).sum() / denom)
        a = float(ym - b * x_mean)
        pred = a + b * x
        resi[i] = yc[-1] - pred[-1]
        slope[i] = b
        ss_tot = float(((yc - ym) ** 2).sum())
        if ss_tot > 1e-24:
            rsq[i] = float(1.0 - ((yc - pred) ** 2).sum() / ss_tot)
    return resi, rsq, slope


def test_rolling_ols_large_scale_and_inf_recovery():
    """大数量级不产生相消误差，单点 inf 不永久污染后续窗口。"""
    from qlworks.mining import grammar as G

    rng = np.random.default_rng(7)
    idx = pd.date_range("2020-01-01", periods=60, freq="B")
    for scale in (1e8, 1e11):
        vals = scale + rng.normal(size=60)
        df = pd.DataFrame(vals[:, None], index=idx, columns=["A"])
        ref_resi, ref_rsq, ref_slope = _centered_ols_reference(vals, 20)
        np.testing.assert_allclose(
            G._rolling_resi(df, 20).iloc[:, 0].to_numpy(float),
            ref_resi, rtol=0, atol=1e-8, equal_nan=True,
        )
        np.testing.assert_allclose(
            G._rolling_rsquare(df, 20).iloc[:, 0].to_numpy(float),
            ref_rsq, rtol=0, atol=1e-8, equal_nan=True,
        )
        np.testing.assert_allclose(
            G._rolling_slope(df, 20).iloc[:, 0].to_numpy(float),
            ref_slope, rtol=0, atol=1e-8, equal_nan=True,
        )

    vals = np.arange(1.0, 21.0)
    vals[5] = np.inf
    df = pd.DataFrame(vals[:, None], index=pd.date_range("2020-01-01", periods=20),
                      columns=["A"])
    for fn in (G._rolling_wma, G._rolling_resi, G._rolling_rsquare, G._rolling_slope):
        out = fn(df, 3)["A"].to_numpy(float)
        assert np.isfinite(out[8:]).all(), fn.__name__


def test_pbo_drops_degenerate_columns_before_cscv():
    """混合退化列时只对有效列做 CSCV，避免维度错配。"""
    from qlworks.mining.overfit import pbo

    rng = np.random.default_rng(8)
    mat = rng.normal(size=(32, 4))
    mat[:, 0] = np.nan
    mat[:, 1] = 1.0
    result = pbo(mat)
    assert np.isfinite(result["pbo"])
    assert result["n_factors"] == 2


def test_correlation_matrix_uses_pairwise_valid_dates(monkeypatch):
    """不可计算配对不得按 0 计入相关均值。"""
    from qlworks.evaluation import factor_stats as fs

    dates = pd.bdate_range("2020-01-02", periods=10)
    codes = [f"S{i:02d}" for i in range(60)]
    index = pd.MultiIndex.from_product([codes, dates], names=["instrument", "datetime"])
    a = pd.Series(np.tile(np.arange(60, dtype=float), len(dates)), index=index, name="a")
    b_vals = []
    for di in range(len(dates)):
        if di < 5:
            b_vals.extend(np.arange(60, dtype=float))
        else:
            b_vals.extend([np.nan] * 60)
    b = pd.Series(b_vals, index=index, name="b")
    values = {"a": a, "b": b}
    monkeypatch.setattr(
        fs, "_load_series_cached",
        lambda root, name, start, end, series_cache=None: values.get(name),
    )
    corr = fs.compute_correlation_matrix(Path("."), ["a", "b"], "2020-01-01", "2020-01-31")
    assert corr.loc["a", "b"] == pytest.approx(1.0)


def _synthetic_factor_and_label(n_dates: int = 40, n_stocks: int = 60):
    dates = pd.bdate_range("2020-01-02", periods=n_dates)
    codes = [f"S{i:02d}" for i in range(n_stocks)]
    index = pd.MultiIndex.from_product([codes, dates], names=["instrument", "datetime"])
    rank = np.tile(np.arange(n_stocks, dtype=float), n_dates)
    factor = pd.Series(rank, index=index, name="f_new")
    label = pd.Series(0.01 * rank, index=index, name="LABEL_5D")
    return dates, factor, label


def test_cost_gate_uses_two_leg_round_trip_and_empty_pool_absolute_gate(monkeypatch):
    """冷启动必须有绝对成本门；两腿合计按 2t 单腿往返成本扣费。"""
    from qlworks.evaluation import factor_stats as fs

    dates, factor, label = _synthetic_factor_and_label()
    start, end = str(dates[0].date()), str(dates[-1].date())
    sub_periods = [("P1", start, end)]
    monkeypatch.setattr(
        fs, "_load_series_cached",
        lambda root, name, s, e, series_cache=None: (
            factor if name == "f_new" else None
        ),
    )
    gross, turn = fs._long_short_gross_turnover(
        factor, label, horizon=5, quantile=0.2
    )
    assert np.isfinite(gross) and np.isfinite(turn) and gross > 0
    fee = 0.01
    threshold = gross - 3.0 * turn * fee
    passed, detail = fs.check_marginal_contribution(
        "f_new", [], label, None, start, end, sub_periods,
        warehouse_root=Path("."), horizon=5, cost_bps=(100.0,),
        min_net_long_short=threshold, return_frame=label,
        allow_legacy_compatibility=True,
    )
    # 正确口径为 gross - 2*t*fee；若回归为 4t 会被该阈值拦住。
    assert passed is True
    assert "成本后" in detail

    passed2, detail2 = fs.check_marginal_contribution(
        "f_new", [], label, None, start, end, sub_periods,
        warehouse_root=Path("."), horizon=5, cost_bps=(1.0,),
        min_net_long_short=-1.0, return_frame=label,
        allow_legacy_compatibility=True,
    )
    assert passed2 is True
    assert "绝对成本门" in detail2


def test_filter_untradeable_labels_uses_st_specific_limit(monkeypatch):
    """ST 股票按更严格的 5% 涨跌停阈值识别。"""
    from qlworks.factors import filter_utils as fu

    idx = pd.MultiIndex.from_tuples(
        [
            ("000001.SZ", pd.Timestamp("2020-01-02")),
            ("000002.SZ", pd.Timestamp("2020-01-02")),
        ],
        names=["instrument", "datetime"],
    )
    label_df = pd.DataFrame({"LABEL_5D": [0.1, 0.2]}, index=idx)
    class FakeD:
        @staticmethod
        def features(instruments, exprs, start_time, end_time, freq="day"):
            expr = exprs[0]
            if "entry_gap" in str(expr) or "Ref($open, -1)" in str(expr):
                vals = [0.06, 0.06]
            else:
                vals = [False, False]
            return pd.DataFrame({expr: vals}, index=idx)

    monkeypatch.setattr(fu, "_HAS_QLIB", True)
    monkeypatch.setattr(fu, "D", FakeD, raising=False)
    monkeypatch.setattr(
        fu, "_load_st_periods",
        lambda data_dir=None: {"000001": [("20200101", "20200131")]},
    )
    out = fu.filter_untradeable_labels(
        label_df, ["000001.SZ", "000002.SZ"],
        "2020-01-01", "2020-02-01", horizon=5, filter_st=True,
    )
    assert np.isnan(out.loc[("000001.SZ", pd.Timestamp("2020-01-02")), "LABEL_5D"])
    assert out.loc[("000002.SZ", pd.Timestamp("2020-01-02")), "LABEL_5D"] == 0.2


def test_filter_untradeable_labels_uses_board_specific_limit_thresholds(monkeypatch):
    """创业板 20% 涨跌停不得被主板 9.5% 阈值误杀，主板仍按 9.5% 识别。"""
    from qlworks.factors import filter_utils as fu

    idx = pd.MultiIndex.from_tuples(
        [
            ("300001.SZ", pd.Timestamp("2020-01-02")),
            ("600001.SH", pd.Timestamp("2020-01-02")),
        ],
        names=["instrument", "datetime"],
    )
    label_df = pd.DataFrame({"LABEL_5D": [0.2, 0.3]}, index=idx)

    class FakeD:
        @staticmethod
        def features(instruments, exprs, start_time, end_time, freq="day"):
            expr = exprs[0]
            if "Ref($open, -1)" in str(expr):
                vals = [0.12, 0.12]
            else:
                vals = [False, False]
            return pd.DataFrame({expr: vals}, index=idx)

    monkeypatch.setattr(fu, "_HAS_QLIB", True)
    monkeypatch.setattr(fu, "D", FakeD, raising=False)
    monkeypatch.setattr(fu, "_load_st_periods", lambda data_dir=None: {})
    out = fu.filter_untradeable_labels(
        label_df,
        ["300001.SZ", "600001.SH"],
        "2020-01-01",
        "2020-02-01",
        horizon=5,
        filter_st=True,
    )
    assert out.loc[("300001.SZ", pd.Timestamp("2020-01-02")), "LABEL_5D"] == 0.2
    assert np.isnan(out.loc[("600001.SH", pd.Timestamp("2020-01-02")), "LABEL_5D"])


def test_shared_ashare_mask_fails_closed_when_all_txt_missing(tmp_path):
    """IPO 250 日与退市来源缺失时不得静默放行。"""
    from qlworks.factors import filter_utils as fu

    idx = pd.MultiIndex.from_tuples(
        [("600001.SH", pd.Timestamp("2020-07-01"))],
        names=["instrument", "datetime"],
    )
    panel = pd.DataFrame(
        {"volume": [1e7], "change_pct": [0.0]},
        index=idx,
    )
    fu._load_stock_name_map.cache_clear()
    try:
        with pytest.raises(RuntimeError, match="all.txt"):
            fu.build_ashare_mask(
                panel,
                filter_st=False,
                filter_new_stocks=True,
                data_dir=tmp_path,
            )
    finally:
        fu._load_stock_name_map.cache_clear()


def test_shared_ashare_mask_keeps_file_st_when_explicit_false(tmp_path):
    """qlib_data_dir 的 ST 状态不得被显式 is_st=False 覆盖，仍按 5% 识别跌停。"""
    from qlworks.factors import filter_utils as fu

    (tmp_path / "instruments").mkdir(parents=True)
    (tmp_path / "instruments" / "st_periods.csv").write_text(
        "code,start_date,end_date\n600001,20200101,20201231\n",
        encoding="utf-8",
    )
    idx = pd.MultiIndex.from_tuples(
        [("600001.SH", pd.Timestamp("2020-07-01"))],
        names=["instrument", "datetime"],
    )
    panel = pd.DataFrame(
        {"is_st": [False], "volume": [1e7], "change_pct": [-0.052]},
        index=idx,
    )
    fu._load_stock_name_map.cache_clear()
    fu._load_st_periods.cache_clear()
    try:
        mask = fu.build_ashare_mask(
            panel,
            filter_st=True,
            filter_new_stocks=False,
            data_dir=tmp_path,
        )
    finally:
        fu._load_stock_name_map.cache_clear()
        fu._load_st_periods.cache_clear()
    assert bool(mask.loc[idx[0], "is_st"]) is True
    assert bool(mask.loc[idx[0], "limit_down"]) is True


def test_shared_tradeable_mask_masks_labels_and_fails_closed(monkeypatch):
    """共享资格掩码只置空标签，数据异常时向上抛出。"""
    from qlworks.factors import filter_utils as fu

    monkeypatch.setattr(
        fu, "filter_codes_post",
        lambda codes, date, **_k: ["000001.sz"],
    )
    dates = [pd.Timestamp("2020-01-02")]
    mask = fu.build_tradeable_mask(
        ["000001.SZ", "000002.SZ"], dates,
        filter_new_stocks=True, filter_st=True,
    )
    idx = pd.MultiIndex.from_product(
        [["000001.SZ", "000002.SZ"], dates],
        names=["instrument", "datetime"],
    )
    frame = pd.DataFrame({"LABEL_5D": [0.1, 0.2]}, index=idx)
    out = fu.mask_label_frame_by_tradeable_mask(frame, mask, "LABEL_5D")
    assert out.loc[("000001.SZ", dates[0]), "LABEL_5D"] == 0.1
    assert np.isnan(out.loc[("000002.SZ", dates[0]), "LABEL_5D"])

    def _broken(*_args, **_kwargs):
        raise RuntimeError("st data missing")

    monkeypatch.setattr(fu, "filter_codes_post", _broken)
    with pytest.raises(RuntimeError, match="st data missing"):
        fu.build_tradeable_mask(["000001.SZ"], dates)


def test_walk_forward_gate_and_ledger_oos_access(tmp_path):
    """WF 结果必须形成门槛；OOS 访问必须可追溯。"""
    from qlworks.evaluation.factor_stats import check_walk_forward_gate
    from qlworks.mining.ledger import Ledger

    assert check_walk_forward_gate(None)[0] is False
    assert check_walk_forward_gate(
        {"n_evaluated": 1, "wf_icir": 1.0, "direction_match_ratio": 0.9}
    )[0] is False
    assert check_walk_forward_gate(
        {"n_evaluated": 3, "wf_icir": 0.8, "direction_match_ratio": 0.7}
    )[0] is True

    led = Ledger(str(tmp_path / "trials.db"))
    assert led.oos_access_count() == 0
    led.record_oos_access("test", "2023-01-01", "2024-12-31", n_factors=2)
    assert led.oos_access_count() == 1
    led.close()


def test_ledger_fingerprint_scope_is_panel_version_aware(tmp_path):
    """新面板版本不得被旧 fingerprint 永久跳过。"""
    from qlworks.mining.ledger import Ledger, TrialRecord

    led = Ledger(str(tmp_path / "trials.db"))
    led.record(TrialRecord(
        fingerprint="same_fp", expr_qlib="$close", family="quality",
        panel_version="panel_v1", verdict="deferred",
    ))
    assert "same_fp" in led.fingerprints(panel_version="panel_v1")
    assert "same_fp" not in led.fingerprints(panel_version="panel_v2")
    rec = TrialRecord(
        fingerprint="same_fp", expr_qlib="$close", family="quality",
        panel_version="panel_v2", verdict="deferred",
    )
    assert led.record(rec) is False
    led.refresh(rec)
    assert led.seen("same_fp")["panel_version"] == "panel_v2"
    led.close()


def test_admit_factor_requires_walk_forward_when_enabled(monkeypatch):
    """准入主路径缺少 WF 结果时必须拒绝，提供有效结果才可入池。"""
    from qlworks.evaluation import factor_stats as fs

    dates, factor, label = _synthetic_factor_and_label()
    start, end = str(dates[0].date()), str(dates[-1].date())
    sub_periods = [
        ("P1", start, str(dates[19].date())),
        ("P2", str(dates[20].date()), end),
    ]
    monkeypatch.setattr(
        fs, "_load_series_cached",
        lambda root, name, s, e, series_cache=None: (
            factor if name == "f_new" else None
        ),
    )
    thresholds = {
        "require_walk_forward": True,
        "cost_bps": (1.0,),
        "min_net_long_short": -1.0,
        "icir_improve_min": -10.0,
        "min_oos_icir": 0.0,
    }
    base = fs.admit_factor(
        "f_new", {"category": "quality"}, [], None, label,
        thresholds, sub_periods, start, end,
        warehouse_root=Path("."), horizon=5,
        return_frame=label, walk_forward=None,
        allow_legacy_cost_gate=True,
    )
    assert base["admitted"] is False
    assert base["walk_forward_check"]["passed"] is False

    ok = fs.admit_factor(
        "f_new", {"category": "quality"}, [], None, label,
        thresholds, sub_periods, start, end,
        warehouse_root=Path("."), horizon=5,
        return_frame=label,
        walk_forward={
            "n_evaluated": 3,
            "wf_icir": 0.8,
            "direction_match_ratio": 0.7,
        },
        allow_legacy_cost_gate=True,
    )
    assert ok["admitted"] is True
    assert ok["walk_forward_check"]["passed"] is True
