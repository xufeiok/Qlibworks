"""因子挖掘性能优化回归测试。

覆盖标签/暴露持久化缓存、warehouse 列裁剪与日期下推、PyArrow 读取、
向量化 IC/相关性、Ridge 中性化数值一致性、标签 memmap 和准入懒画像。
"""

from __future__ import annotations

import sys
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))


def _empty_pool() -> dict:
    return {
        "_meta": {"version": "2.0", "set_version": "v1"},
        "factors": [],
        "rejected": [],
        "watchlist": [],
        "stats": {},
    }


def test_daily_ic_vectorized_matches_groupby_reference():
    """向量化逐日 IC 必须与旧 groupby 实现保持数值和缺失掩码一致。"""
    from qlworks.evaluation.ic_analysis import (
        _calc_daily_ic_groupby,
        calc_daily_ic,
    )

    rng = np.random.default_rng(7)
    dates = pd.bdate_range("2020-01-02", periods=16)
    inst = [f"S{i:03d}" for i in range(45)]
    df = pd.DataFrame(
        [(d, c) for d in dates for c in inst],
        columns=["datetime", "instrument"],
    )
    df["f"] = rng.normal(size=len(df))
    df["y"] = 0.35 * df["f"] + rng.normal(size=len(df))
    df.iloc[rng.choice(len(df), 220, replace=False), df.columns.get_loc("f")] = np.nan
    df.iloc[rng.choice(len(df), 180, replace=False), df.columns.get_loc("y")] = np.nan

    got = calc_daily_ic(df, "f", "y", method="spearman", min_obs=10)
    ref = _calc_daily_ic_groupby(df, "f", "y", method="spearman", min_obs=10)
    assert got.index.equals(ref.index)
    assert np.array_equal(np.isnan(got.to_numpy()), np.isnan(ref.to_numpy()))
    assert np.allclose(got.to_numpy(), ref.to_numpy(), rtol=0, atol=1e-12, equal_nan=True)


def test_compute_correlation_matrix_matches_reference(tmp_path):
    """缓存加载与矩阵加速路径必须与旧逐日相关矩阵结果一致。"""
    from qlworks.evaluation.factor_stats import (
        compute_correlation_matrix,
        load_warehouse_series,
    )

    rng = np.random.default_rng(11)
    root = tmp_path / "warehouse"
    dates = pd.bdate_range("2020-01-02", periods=12)
    from qlworks.pipeline_config import load_instrument_periods

    inst = [
        code for code, start, end in load_instrument_periods("main_board")
        if str(start)[:10] <= "2020-01-02" and str(end)[:10] >= "2020-02-01"
    ][:80]
    assert len(inst) == 80
    idx = pd.MultiIndex.from_product(
        [inst, dates], names=["instrument", "datetime"]
    )
    frames = {}
    for k in range(3):
        values = pd.Series(rng.normal(size=len(idx)), index=idx)
        values.iloc[rng.choice(len(idx), 260, replace=False)] = np.nan
        path = root / f"f{k}" / "data.parquet"
        path.parent.mkdir(parents=True)
        values.rename("value").to_frame().to_parquet(path)
        frames[f"f{k}"] = values.rename("value").to_frame()

    merged = pd.concat(frames.values(), axis=1, keys=frames.keys())
    merged.columns = merged.columns.get_level_values(0)
    old_daily = []
    for _, group in merged.groupby(level="datetime"):
        valid = group.dropna(how="all")
        if len(valid) >= 50:
            old_daily.append(valid.rank(pct=True).corr(method="spearman"))
    expected = sum(c.fillna(0) for c in old_daily) / len(old_daily)

    got = compute_correlation_matrix(
        root, ["f0", "f1", "f2"], "2020-01-01", "2020-12-31"
    )
    assert got.shape == (3, 3)
    assert np.allclose(got.to_numpy(), expected.to_numpy(), atol=1e-12)

    series = load_warehouse_series(root, "f0", "2020-01-02", "2020-01-10")
    assert series is not None and not series.empty
    assert str(series.index.get_level_values("datetime").min().date()) >= "2020-01-02"


def test_read_warehouse_parquet_pushdown_matches_full_read(tmp_path):
    """列裁剪和日期过滤下推后结果应与整表读取再过滤一致。"""
    from qlworks.evaluation.factor_store import read_warehouse_parquet

    dates = pd.bdate_range("2021-01-04", periods=20)
    inst = ["A", "B", "C"]
    idx = pd.MultiIndex.from_product([inst, dates], names=["instrument", "datetime"])
    df = pd.DataFrame({"value": np.arange(len(idx), dtype=float)}, index=idx)
    path = tmp_path / "data.parquet"
    df.to_parquet(path)

    got = read_warehouse_parquet(
        path, "2021-01-08", "2021-01-20", columns=["value"]
    )
    full = pd.read_parquet(path)
    dt = full.index.get_level_values("datetime")
    expected = full.loc[(dt >= pd.Timestamp("2021-01-08")) & (dt <= pd.Timestamp("2021-01-20"))]
    assert got.equals(expected)


def test_label_pipeline_ridge_matches_sklearn_reference():
    """NumPy 中心化 Ridge 与旧 sklearn Ridge 口径一致。"""
    Ridge = pytest.importorskip("sklearn.linear_model").Ridge
    from qlworks.evaluation.label_pipeline import neutralize_label_cross_sectional

    rng = np.random.default_rng(13)
    dates = pd.bdate_range("2020-01-02", periods=5)
    rows = [(i, d) for d in dates for i in range(60)]
    df = pd.DataFrame(rows, columns=["instrument", "datetime"])
    df["label"] = rng.normal(size=len(df))
    df["sw_l1"] = rng.integers(0, 8, len(df)).astype(str)
    df["circ_mv"] = np.exp(20 + rng.normal(size=len(df)))

    got = neutralize_label_cross_sectional(
        df, "label", "sw_l1", "circ_mv", strict_exposures=True
    )
    expected = pd.Series(np.nan, index=df.index, dtype=float)
    for _, group in df.groupby("datetime", sort=False):
        x = np.column_stack([
            np.log(group["circ_mv"].to_numpy(dtype=float)),
            pd.get_dummies(group["sw_l1"], drop_first=False).to_numpy(dtype=float),
        ])
        y = group["label"].to_numpy(dtype=float)
        model = Ridge(alpha=1e-5, fit_intercept=True).fit(x, y)
        expected.loc[group.index] = y - model.predict(x)
    assert np.allclose(got.to_numpy(), expected.to_numpy(), atol=1e-12)


def test_preprocessor_neutralize_matches_sklearn_reference():
    """预处理阶段 NumPy Ridge 与原 sklearn 残差口径一致。"""
    Ridge = pytest.importorskip("sklearn.linear_model").Ridge
    from qlworks.evaluation.preprocessor import neutralize

    rng = np.random.default_rng(19)
    n = 120
    factor = pd.Series(rng.normal(size=n))
    industry = pd.Series(rng.integers(0, 7, n).astype(str))
    mkt_cap = pd.Series(np.exp(20 + rng.normal(size=n)))

    got = neutralize(factor, industry, mkt_cap, "industry_market")
    x = pd.concat([
        pd.get_dummies(industry, prefix="ind", drop_first=False),
        np.log(mkt_cap.where(mkt_cap > 0)).rename("log_mkt"),
    ], axis=1)
    valid = factor.notna() & x.notna().all(axis=1)
    expected = pd.Series(np.nan, index=factor.index, dtype=float)
    model = Ridge(alpha=1e-5, fit_intercept=True).fit(x[valid], factor[valid])
    expected[valid] = factor[valid] - model.predict(x[valid])
    assert np.allclose(got.to_numpy(), expected.to_numpy(), atol=1e-12, equal_nan=True)


def test_quantile_returns_vectorized_matches_reference():
    """向量化分层收益应与旧逐日 Pandas 实现逐列一致。"""
    from qlworks.evaluation.group_analysis import quantile_returns, safe_quantile_assign

    rng = np.random.default_rng(23)
    dates = pd.bdate_range("2020-01-02", periods=8)
    inst = [f"S{i:03d}" for i in range(53)]
    df = pd.DataFrame(
        [(d, i) for d in dates for i in inst],
        columns=["datetime", "instrument"],
    )
    df["f"] = rng.normal(size=len(df))
    df["y"] = rng.normal(size=len(df))
    df.iloc[rng.choice(len(df), 80, replace=False), df.columns.get_loc("f")] = np.nan
    df.iloc[rng.choice(len(df), 60, replace=False), df.columns.get_loc("y")] = np.nan

    got = quantile_returns(df, "f", "y", 5, need_instruments=True)
    rows = []
    for dt, group in df.groupby("datetime"):
        valid = group["f"].notna() & group["y"].notna()
        if valid.sum() < 10:
            continue
        q = pd.Series(index=group.index, dtype="Int64")
        q[valid] = safe_quantile_assign(group.loc[valid, "f"], 5)
        result = pd.DataFrame({
            "quantile": q, "return": group["y"], "instrument": group["instrument"]
        })
        stats = result.groupby("quantile")["return"].agg(["mean", "count"]).reset_index()
        stats["instruments"] = result.groupby("quantile")["instrument"].apply(list).values
        stats["datetime"] = dt
        rows.append(stats[["quantile", "mean", "count", "datetime", "instruments"]])
    expected = pd.concat(rows, ignore_index=True)

    assert got["quantile"].tolist() == expected["quantile"].tolist()
    assert np.allclose(got["mean"], expected["mean"], atol=1e-12)
    assert got["count"].tolist() == expected["count"].tolist()
    assert got["datetime"].tolist() == expected["datetime"].tolist()
    assert [list(x) for x in got["instruments"]] == [list(x) for x in expected["instruments"]]


def test_label_wide_memmap_roundtrip_and_cache_recognition(tmp_path):
    """标签宽表 memmap 可跨实例读取，且会被视为当前签名缓存。"""
    from qlworks.mining.lite_eval import LiteEval, cleanup_stale_cache

    ev = LiteEval(n_instruments=4, cache_dir=str(tmp_path))
    dates = pd.bdate_range("2020-01-02", periods=6)
    cols = pd.Index(["a", "b", "c", "d"])
    wide = pd.DataFrame(
        np.arange(24, dtype=float).reshape(6, 4), index=dates, columns=cols
    )
    ev._save_label_wide_fast(wide, 5)
    ev2 = LiteEval(n_instruments=4, cache_dir=str(tmp_path))
    got = ev2._load_label_wide_fast(5)
    assert got is not None
    assert got.index.equals(wide.index)
    assert got.columns.equals(wide.columns)
    assert np.allclose(got.to_numpy(), wide.to_numpy())
    del got

    cleanup = cleanup_stale_cache(tmp_path, dry_run=True)
    assert cleanup["stale"] == 0


def test_lite_eval_cache_hit_uses_memmap_and_skips_parquet(tmp_path, monkeypatch):
    """缓存命中路径应直接读取面板/标签 memmap，不反复解析长表 Parquet。"""
    from qlworks.mining.lite_eval import LiteEval

    dates = pd.bdate_range("2020-01-02", periods=5)
    cols = pd.Index(["a", "b", "c", "d"])
    panel = {"$close": pd.DataFrame(
        np.arange(20, dtype=np.float32).reshape(5, 4), index=dates, columns=cols
    )}
    label_wide = pd.DataFrame(
        np.linspace(-0.1, 0.2, 20).reshape(5, 4), index=dates, columns=cols
    )
    ev = LiteEval(n_instruments=4, cache_dir=str(tmp_path), eligibility_filter=False)
    ev._save_panel_fast(panel)
    ev._save_label_wide_fast(label_wide, 5)
    ev._panel_path().touch()
    ev._label_path().touch()

    def fail_read_parquet(*_args, **_kwargs):
        raise AssertionError("memmap 命中时不应读取长表 parquet")

    monkeypatch.setattr("pandas.read_parquet", fail_read_parquet)
    loaded = LiteEval(
        n_instruments=4, cache_dir=str(tmp_path), eligibility_filter=False
    )
    loaded.prepare()
    assert loaded.instruments == ["a", "b", "c", "d"]
    assert np.allclose(loaded.panel["$close"].to_numpy(), panel["$close"].to_numpy())
    assert loaded._label_wide is not None
    assert np.allclose(loaded._label_wide.to_numpy(), label_wide.to_numpy())
    assert loaded._label is None  # 5 日长表标签保持延迟加载


def test_label_frame_persistent_cache_skips_qlib_recompute(tmp_path, monkeypatch):
    """命中标签缓存时不应再次调用 Qlib D.features。"""
    from qlworks.evaluation import factor_stats as fs

    qlib_dir = tmp_path / "qlib"
    (qlib_dir / "instruments").mkdir(parents=True)
    (qlib_dir / "calendars").mkdir(parents=True)
    (qlib_dir / "instruments" / "main_board.txt").write_text(
        "000001.SZ 2010-01-01 9999-12-31\n", encoding="utf-8"
    )
    (qlib_dir / "calendars" / "day.txt").write_text("2020-01-02\n", encoding="utf-8")
    cache_dir = tmp_path / "labels"

    dates = pd.bdate_range("2020-01-02", periods=40)
    idx = pd.MultiIndex.from_product(
        [["000001.SZ"], dates], names=["instrument", "datetime"]
    )
    raw = pd.DataFrame(
        {
            "label": np.linspace(-0.1, 0.2, len(idx)),
            "$sw_l1": np.ones(len(idx)),
            "$circ_mv": np.full(len(idx), 1e10),
        },
        index=idx,
    )
    calls = {"n": 0}

    def fake_features(*_args, **_kwargs):
        calls["n"] += 1
        if calls["n"] > 1:
            raise RuntimeError("缓存失效：不应再次读取 Qlib")
        return raw.copy()

    qlib = types.ModuleType("qlib")
    qlib.__path__ = []
    qlib.init = lambda **_kwargs: None
    qlib_config = types.ModuleType("qlib.config")
    qlib_config.REG_CN = "cn"
    qlib_config.C = SimpleNamespace(dataloader_workers=0)
    qlib_data = types.ModuleType("qlib.data")
    qlib_data.D = SimpleNamespace(features=fake_features)
    monkeypatch.setitem(sys.modules, "qlib", qlib)
    monkeypatch.setitem(sys.modules, "qlib.config", qlib_config)
    monkeypatch.setitem(sys.modules, "qlib.data", qlib_data)

    import qlworks.factors.filter_utils as fu
    import qlworks.pipeline_config as pc
    import qlworks.evaluation.label_pipeline as lp

    monkeypatch.setattr(fu, "filter_untradeable_labels", lambda df, *a, **k: df)
    monkeypatch.setattr(pc, "filter_df_by_instrument_periods", lambda df, **k: df)
    monkeypatch.setattr(lp, "build_dk_label", lambda df, col, *a, **k: df[col])

    first = fs.load_label_frame(
        "LABEL", "LABEL_5D", "main_board", qlib_dir,
        str(dates[0].date()), str(dates[-1].date()), horizon=5, cache_dir=cache_dir,
        apply_eligibility_filter=False,
    )
    second = fs.load_label_frame(
        "LABEL", "LABEL_5D", "main_board", qlib_dir,
        str(dates[0].date()), str(dates[-1].date()), horizon=5, cache_dir=cache_dir,
        apply_eligibility_filter=False,
    )
    assert first is not None and second is not None
    assert calls["n"] == 1
    assert np.allclose(first.to_numpy(), second.to_numpy())
    assert list(cache_dir.glob("label_h5_*.parquet"))


def test_deep_eval_cache_key_and_roundtrip(tmp_path, monkeypatch):
    """深评标签/暴露缓存键应区分周期与过滤开关，损坏或不匹配时安全回退。"""
    from qlworks.evaluation import deep_eval
    from qlworks.evaluation import factor_stats as fs

    monkeypatch.setattr(deep_eval, "_deep_cache_root", lambda: tmp_path)
    monkeypatch.setattr(fs, "qlib_source_signature", lambda *_a, **_k: "source_sig")

    key_5 = deep_eval._condition_cache_key(
        qlib_data_dir=tmp_path, pool="main_board",
        start_time="2020-01-01", end_time="2022-12-31",
        horizon=5, filter_enabled=True,
    )
    key_20 = deep_eval._condition_cache_key(
        qlib_data_dir=tmp_path, pool="main_board",
        start_time="2020-01-01", end_time="2022-12-31",
        horizon=20, filter_enabled=True,
    )
    key_unfiltered = deep_eval._condition_cache_key(
        qlib_data_dir=tmp_path, pool="main_board",
        start_time="2020-01-01", end_time="2022-12-31",
        horizon=5, filter_enabled=False,
    )
    assert len({key_5, key_20, key_unfiltered}) == 3

    dates = pd.bdate_range("2020-01-02", periods=4)
    idx = pd.MultiIndex.from_product(
        [["000001.SZ"], dates], names=["instrument", "datetime"]
    )
    frame = pd.DataFrame({"LABEL_5D": np.linspace(-0.1, 0.2, len(idx))}, index=idx)
    path = deep_eval._cache_file("label", 5, key_5)
    deep_eval._write_cache_frame(frame, path)
    loaded = deep_eval._read_cache_frame(path, expected_index=idx)
    assert loaded is not None and loaded.equals(frame)

    other_idx = idx[:2]
    assert deep_eval._read_cache_frame(path, expected_index=other_idx) is None


def test_run_admit_decision_builds_horizon_profile_only_when_admitted(monkeypatch):
    """多周期画像回调只能在四关通过后执行，并被写入候选池条目。"""
    from qlworks.evaluation import factor_stats as fs

    base_result = {
        "name": "f_new",
        "tier": "satellite",
        "category": "quality",
        "sub_category": "",
        "meaning": "",
        "_source_file": "",
        "admitted": False,
        "reasons": ["边际贡献不足"],
        "corr_check": {"passed": True, "high_corr_factors": []},
        "marginal_check": {"passed": False, "detail": "不足"},
        "direction_check": {"passed": True, "detail": "一致"},
        "strength_check": {"passed": True, "detail": "达标"},
        "horizon_profile": {},
    }
    monkeypatch.setattr(fs, "load_candidate_pool", lambda *_a, **_k: _empty_pool())
    monkeypatch.setattr(
        fs, "compute_correlation_matrix",
        lambda *_a, **_k: pd.DataFrame({"f_new": [1.0]}, index=["f_new"]),
    )
    monkeypatch.setattr(fs, "admit_factor", lambda *_a, **_k: dict(base_result))
    saved = []
    monkeypatch.setattr(fs, "save_candidate_pool", lambda pool, path: saved.append(pool))
    window = {
        "sub_periods": [("2022", "2022-01-01", "2022-12-31")],
        "corr_start": "2022-01-01",
        "corr_end": "2022-12-31",
    }
    thresholds = {"admission_cutoff_date": "2023-01-01"}
    called = []

    rejected = fs.run_admit_decision(
        Path("pool.json"), thresholds, Path("."), "f_new", {"name": "f_new"},
        "satellite", 0.03, 0.8,
        label_frame=pd.Series(dtype=float),
        label_horizon=20,
        admission_window=window,
        horizon_profile_builder=lambda: called.append("reject") or {"status": "ok"},
    )
    assert rejected is False
    assert called == []

    admitted_result = dict(base_result)
    admitted_result.update({
        "admitted": True,
        "reasons": [],
        "marginal_check": {"passed": True, "detail": "达标"},
    })
    monkeypatch.setattr(fs, "admit_factor", lambda *_a, **_k: dict(admitted_result))
    profile = {
        "status": "ok",
        "best_horizon": 20,
        "suggested_rebalance_days": 20,
        "selection_method": "diagnostic_profile",
    }
    info = {
        "name": "f_new",
        "category": "quality",
        "logic": {"expected_direction": "positive"},
    }
    admitted = fs.run_admit_decision(
        Path("pool.json"), thresholds, Path("."), "f_new", info,
        "satellite", 0.03, 0.8,
        label_frame=pd.Series(dtype=float),
        label_horizon=20,
        admission_window=window,
        horizon_profile_builder=lambda: called.append("admit") or profile,
    )
    assert admitted is True
    assert called == ["admit"]
    assert info["horizon_profile"] == profile
    assert saved[-1]["factors"][0]["horizon_profile"] == profile


def test_walk_forward_forwards_report_extras_flag(monkeypatch):
    """Walk-Forward 回退到完整评测时也必须透传 report_extras，保持懒执行开关有效。"""
    from qlworks.evaluation.runner import FactorEvaluator

    ev = FactorEvaluator()
    ev.config = SimpleNamespace(enable_walk_forward=False)
    captured = {}

    def fake_evaluate(*args, **kwargs):
        captured.update(kwargs)
        return {"ok": True}

    monkeypatch.setattr(ev, "evaluate", fake_evaluate)
    ev.walk_forward_evaluate("f", pd.DataFrame(), report_extras=False)
    assert captured["report_extras"] is False
