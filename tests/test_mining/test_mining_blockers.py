"""独立复核阻断项回归测试（账本、DSR、适配器、GP、A/B 与 mining 上下文）。"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest


ROOT = Path(__file__).resolve().parents[2]


def _load_script(name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def mine_mod():
    return _load_script("blocker_mine_factors", "scripts/mining/mine_factors.py")


def test_mine_factors_identity_context_includes_universe_searcher_trial_kind(mine_mod):
    """生产挖掘身份上下文必须包含股票池版本、搜索器与试验类型。"""
    args = SimpleNamespace(
        engine="random",
        start="2010-01-01",
        end="2022-12-31",
        n_instruments=120,
    )

    class _FakeLite:
        def _sample_sig(self):
            return "abc12345"

        def qlib_source_sig(self):
            return "src_sig"

    ctx = mine_mod._build_identity_context(
        args, _FakeLite(), "panel_v1", {"data_snapshot_id": "snap_1"}
    )
    assert ctx["universe_version"] == "main_board:sample_n=120:abc12345"
    assert ctx["searcher"] == "random"
    assert ctx["trial_kind"] == "auto"
    assert ctx["panel_version"] == "panel_v1"
    assert ctx["window_start"] == "2010-01-01"

    args2 = SimpleNamespace(
        engine="template",
        start="2010-01-01",
        end="2022-12-31",
        n_instruments=120,
    )
    ctx2 = mine_mod._build_identity_context(
        args2, _FakeLite(), "panel_v1", {"data_snapshot_id": "snap_1"}
    )
    assert ctx2["searcher"] != ctx["searcher"]


def test_ledger_partial_series_is_conservative_not_underestimated(tmp_path):
    """3 条试次中 1 条缺序列时不得从相关矩阵静默剔除而低估 N_eff。"""
    from qlworks.mining.ledger import Ledger, TrialRecord

    led = Ledger(str(tmp_path / "trials.db"))
    series = np.linspace(-0.1, 0.2, 40)
    for fp, weekly in (("fp_a", series), ("fp_b", series.copy()), ("fp_missing", None)):
        led.record(TrialRecord(
            fingerprint=fp,
            expr_qlib="$close",
            family="momentum_price",
            horizon=5,
            panel_version="p1",
            label_version="LABEL_5D",
            ic_mean=0.02,
            icir=0.3,
            n_weeks=40 if weekly is not None else None,
            ic_weekly=weekly,
            verdict="deferred",
        ), commit=False)
    led.flush()

    summary = led.multiplicity_summary(
        family="momentum_price", horizon=5, panel_version="p1"
    )
    assert summary["n_raw"] == 3
    assert summary["n_series"] == 2
    assert summary["n_missing_series"] == 1
    assert summary["series_coverage"] == pytest.approx(2.0 / 3.0)
    assert summary["n_eff"] >= 2.0
    assert summary["method"] == "partial_series_conservative"
    assert summary["degradation_reason"]
    assert led.effective_n(
        family="momentum_price", horizon=5, panel_version="p1"
    ) == pytest.approx(summary["n_eff"])
    corr = led.correction_level(
        family="momentum_price", horizon=5, panel_version="p1"
    )
    assert corr["n_raw"] == 3
    assert corr["n_eff"] >= 2.0
    assert corr["series_coverage"] == pytest.approx(2.0 / 3.0)
    led.close()


def _record_trial(led, fp, series, *, icir, panel="p1", horizon=5):
    from qlworks.mining.ledger import TrialRecord

    led.record(TrialRecord(
        fingerprint=fp,
        expr_qlib="$close",
        family="momentum_price",
        horizon=horizon,
        panel_version=panel,
        label_version=f"LABEL_{horizon}D",
        ic_mean=float(np.mean(series)) if series is not None else 0.02,
        icir=icir,
        n_weeks=len(series) if series is not None else 20,
        ic_weekly=series,
        verdict="deferred",
    ))


def test_dsr_uses_same_weekly_raw_transform_for_sample_and_history(
    tmp_path, mine_mod, monkeypatch
):
    """样本与历史先验必须同为周频 raw IC Sharpe，不混用 reported/NW ICIR。"""
    from qlworks.mining.ledger import Ledger

    led = Ledger(str(tmp_path / "trials.db"))
    h1 = np.r_[np.full(10, 0.08), np.full(10, -0.04)]
    h2 = np.r_[np.full(10, -0.09), np.full(10, 0.03)]
    cand_series = np.linspace(0.01, 0.04, 30) + 0.002 * np.sin(np.arange(30))
    _record_trial(led, "fp_h1", h1, icir=10.0)
    _record_trial(led, "fp_h2", h2, icir=-10.0)
    _record_trial(led, "fp_cur", cand_series, icir=9.0)

    monkeypatch.setattr(mine_mod, "_load_pbo_series", lambda *_a, **_k: [np.arange(20)] * 3)
    monkeypatch.setattr(
        "qlworks.mining.overfit.pbo",
        lambda *_a, **_k: {"pbo": 0.1, "n_splits": 10, "n_factors": 3, "n_obs": 20},
    )
    rejected = {"overfit": 0}
    _, report = mine_mod._apply_overfit_gate(
        [("fp_cur", 0.04, 9.0)],
        led,
        {"fp_cur": "momentum_price"},
        {"fp_cur": 5},
        "p1",
        0.0,
        0.5,
        rejected,
        weekly_of={"fp_cur": cand_series},
    )
    group = report["dsr"]["groups"]["momentum_price_5d"]
    assert group["history_transform"] == "weekly_raw_sharpe"
    assert group["sr_std"] < 3.0
    item = report["dsr"]["items"][0]
    raw_sr = float(np.mean(cand_series) / np.std(cand_series, ddof=1))
    assert item["sr_weekly"] == pytest.approx(raw_sr, abs=1e-4)
    assert item["sharpe_transform"] == "weekly_raw"
    assert item["annualized"] is False
    led.close()


def test_dsr_freezes_when_comparable_raw_history_missing(
    tmp_path, mine_mod, monkeypatch
):
    """缺少同变换历史时保守降级/冻结，不得回退 reported ICIR 混算。"""
    from qlworks.mining.ledger import Ledger

    led = Ledger(str(tmp_path / "trials.db"))
    cand_series = np.linspace(0.01, 0.04, 30) + 0.002 * np.sin(np.arange(30))
    _record_trial(led, "fp_hist_no_series", None, icir=0.5)
    _record_trial(led, "fp_cur", cand_series, icir=0.4)
    monkeypatch.setattr(mine_mod, "_load_pbo_series", lambda *_a, **_k: [np.arange(20)] * 3)
    monkeypatch.setattr(
        "qlworks.mining.overfit.pbo",
        lambda *_a, **_k: {"pbo": 0.1, "n_splits": 10, "n_factors": 3, "n_obs": 20},
    )
    rejected = {"overfit": 0}
    kept, report = mine_mod._apply_overfit_gate(
        [("fp_cur", 0.04, 0.4)],
        led,
        {"fp_cur": "momentum_price"},
        {"fp_cur": 5},
        "p1",
        0.0,
        0.5,
        rejected,
        weekly_of={"fp_cur": cand_series},
    )
    assert kept == []
    item = report["dsr"]["items"][0]
    assert item["reason"] == "insufficient_comparable_history"
    assert item["dsr"] is None
    assert report["dsr"]["groups"]["momentum_price_5d"]["history_transform"] == "weekly_raw_sharpe"
    led.close()


def _stable_rolling_std(vals: np.ndarray, w: int) -> np.ndarray:
    out = np.full(len(vals), np.nan, dtype=float)
    for i in range(len(vals)):
        seg = vals[max(0, i - w + 1):i + 1]
        seg = seg[np.isfinite(seg)]
        if len(seg) < 2:
            continue
        mean = float(seg.mean())
        diff = seg - mean
        out[i] = float(np.sqrt(np.sum(diff * diff) / (len(seg) - 1)))
    return out


def test_duckdb_adapter_inf_and_extreme_std_match_stable_reference():
    """除 0 的 inf 必须清成 NaN，极端值离窗后的 Std 必须数值稳定。"""
    from qlworks.mining import expression_adapters as EA
    from qlworks.mining import grammar as G

    dates = pd.bdate_range("2020-01-02", periods=8)
    close_a = np.array([1e12, 100.0, 101.0, 102.0, 103.0, 104.0, 105.0, 106.0])
    close_b = np.array([np.nan, 1e12, 100.0, 101.0, 102.0, 103.0, 104.0, 105.0])
    amount = np.array([10.0, 5.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0])
    volume = np.array([2.0, 0.0, 0.0, 1.0, 2.0, 4.0, 5.0, 10.0])
    panel = {
        "$close": pd.DataFrame({"A": close_a, "B": close_b}, index=dates),
        "$amount": pd.DataFrame({"A": amount, "B": amount}, index=dates),
        "$volume": pd.DataFrame({"A": volume, "B": volume}, index=dates),
    }
    local = EA.LocalAdapter()
    duck = EA.DuckDBAdapter()

    ratio_node = G.parse("$amount / $volume")
    local_ratio = local.evaluate(ratio_node, panel)
    duck_ratio = duck.evaluate(ratio_node, panel)
    expected_ratio = np.array([5.0, np.nan, np.nan, 1.0, 1.0, 0.75, 0.8, 0.5])
    np.testing.assert_allclose(
        local_ratio["A"].to_numpy(float), expected_ratio, equal_nan=True
    )
    np.testing.assert_allclose(
        duck_ratio["A"].to_numpy(float), expected_ratio, equal_nan=True
    )
    assert not np.isinf(duck_ratio.to_numpy(float)).any()

    std_node = G.parse("Std($close, 5)")
    local_std = local.evaluate(std_node, panel)
    duck_std = duck.evaluate(std_node, panel)
    for col, vals in (("A", close_a), ("B", close_b)):
        expected = _stable_rolling_std(vals, 5)
        np.testing.assert_allclose(
            local_std[col].to_numpy(float),
            expected,
            rtol=1e-10,
            atol=1e-8,
            equal_nan=True,
        )
        np.testing.assert_allclose(
            duck_std[col].to_numpy(float),
            expected,
            rtol=1e-9,
            atol=1e-6,
            equal_nan=True,
        )
    assert local_std["A"].iloc[5] > 1.0
    assert local_std["A"].iloc[5] == pytest.approx(1.5811388300841898)


def _simple_fitness(node):
    from qlworks.mining import grammar as G

    expr = G.to_qlib(node)
    digest = hashlib.sha1(expr.encode("utf-8")).digest()
    score = int.from_bytes(digest[:2], "big") / 65535.0
    return {
        "icir": 0.1 + score,
        "dsr": 0.3 + score * 0.5,
        "net_marginal": 0.001 + score * 0.01,
        "redundancy": 0.05 + (1 - score) * 0.2,
        "complexity": float(G.complexity(node)[1]),
    }


def test_gp_mutation_rate_controls_random_path_and_is_reproducible():
    """mutation_rate=0 不得偷偷变异，同配置可复现，不同配置改变路径。"""
    from qlworks.mining.generator import Generator
    from qlworks.mining.gp_search import run_gp_search

    gen = Generator(fields=["$close", "$volume"], windows=(5, 10), max_depth=4, max_nodes=10)
    common = dict(
        generator=gen,
        population_size=6,
        generations=2,
        elite_size=2,
        fitness_fn=_simple_fitness,
        seed=7,
        crossover_rate=0.0,
    )
    zero = run_gp_search(**common, mutation_rate=0.0)
    one = run_gp_search(**common, mutation_rate=1.0)
    one_repeat = run_gp_search(**common, mutation_rate=1.0)

    init_fps = {ind.fingerprint for ind in zero["history"][0]["individuals"]}
    elite_fps = set(zero["history"][0]["elite_fingerprints"])
    zero_final_fps = [ind.fingerprint for ind in zero["final_individuals"]]
    one_final_fps = [ind.fingerprint for ind in one["final_individuals"]]
    assert set(zero_final_fps) <= elite_fps
    assert any(fp not in init_fps for fp in one_final_fps)
    assert zero_final_fps != one_final_fps
    assert zero["fitness_evaluations"] < one["fitness_evaluations"]
    assert one_final_fps == [ind.fingerprint for ind in one_repeat["final_individuals"]]


def test_gp_ledger_records_all_generations_and_evaluated_individuals(tmp_path):
    """所有实际消耗 fitness 评价的个体必须按代记入账本，不只记最终代。"""
    from qlworks.mining.generator import Generator
    from qlworks.mining.gp_search import run_gp_search
    from qlworks.mining.ledger import Ledger

    gen = Generator(fields=["$close", "$volume"], windows=(5, 10), max_depth=4, max_nodes=10)
    ledger = Ledger(str(tmp_path / "trials.db"))
    result = run_gp_search(
        generator=gen,
        population_size=6,
        generations=2,
        elite_size=2,
        mutation_rate=1.0,
        crossover_rate=0.0,
        seed=13,
        fitness_fn=_simple_fitness,
        ledger=ledger,
        record_ledger=True,
        family="momentum_price",
        horizon=5,
        panel_version="p1",
        identity_context={"universe_version": "u1"},
    )
    expected_fps = {
        ind.fingerprint
        for snapshot in result["history"]
        for ind in snapshot["individuals"]
    }
    assert len(expected_fps) == result["fitness_evaluations"]
    rows = ledger.conn.execute(
        "SELECT fingerprint, parent_ids, gen_params, identity_json "
        "FROM trials WHERE engine = 'gp'"
    ).fetchall()
    assert len(rows) == len(expected_fps)
    assert {r["fingerprint"] for r in rows} == expected_fps
    generations = set()
    for row in rows:
        params = json.loads(row["gen_params"])
        generations.add(int(params["generation"]))
        identity = json.loads(row["identity_json"])
        assert identity["searcher"] == "gp"
        assert identity["universe_version"] == "u1"
        if int(params["generation"]) > 0:
            assert row["parent_ids"]
    assert {0, 1}.issubset(generations)
    ledger.close()


def _ab_panel_and_label():
    rng = np.random.default_rng(91)
    dates = pd.bdate_range("2020-01-02", periods=60)
    stocks = [f"S{i:02d}" for i in range(20)]
    alpha = np.linspace(-1.0, 1.0, len(stocks))
    close = np.exp(
        np.cumsum(0.004 * alpha[None, :] + rng.normal(0, 0.003, (len(dates), len(stocks))), axis=0)
    ) * 10.0
    volume = np.exp(rng.normal(15.0, 0.2, close.shape))
    amount = close * volume
    label = 0.01 * np.tile(alpha, (len(dates), 1)) + rng.normal(0, 0.002, close.shape)
    panel = {
        "$close": pd.DataFrame(close, index=dates, columns=stocks),
        "$volume": pd.DataFrame(volume, index=dates, columns=stocks),
        "$amount": pd.DataFrame(amount, index=dates, columns=stocks),
    }
    label_s = pd.Series(
        label.T.reshape(-1),
        index=pd.MultiIndex.from_product(
            [stocks, dates], names=["instrument", "datetime"]
        ),
        name="LABEL_1D",
    ).sort_index()
    return panel, label_s


def test_fair_ab_equalizes_search_raw_dsr_and_deep_budget():
    """GP 搜索内 fitness 评价必须纳入统一预算，三策略真实调用数相等。"""
    from qlworks.mining.experiment_ab import run_fair_ab

    panel, label = _ab_panel_and_label()
    result = run_fair_ab(
        panel,
        label,
        n_candidates=4,
        deep_eval_budget=2,
        seeds=(7,),
        population_size=4,
        max_generations=2,
    )
    assert result["fairness_valid"] is True
    for key in (
        "same_panel", "same_seeds", "same_candidate_budget",
        "same_deep_eval_budget", "same_real_evaluations",
        "same_dsr_evaluations",
    ):
        assert result["fairness"][key] is True
    stats = result["strategies"]
    assert {s["compute_cost"]["evaluations"] for s in stats.values()}.__len__() == 1
    assert {s["compute_cost"]["dsr_evaluations"] for s in stats.values()}.__len__() == 1
    assert {s["search_evaluations_total"] for s in stats.values()}.__len__() == 1
    assert {s["n_deep_evaluated_total"] for s in stats.values()} == {2}
    assert {s["n_candidates_per_seed"] for s in stats.values()} == {4}
    assert stats["gp"]["search_evaluations_total"] >= stats["gp"]["n_candidates_total"]
    assert result["claims"]["gp_superior"] is False


def _calendar_week_fixture():
    """构造跨周末、含部分边界周与空周的日频 IC 反例。"""
    dates = pd.to_datetime([
        "2020-01-08", "2020-01-09", "2020-01-10",
        "2020-01-13", "2020-01-14", "2020-01-15", "2020-01-16", "2020-01-17",
        "2020-01-20", "2020-01-21",
        "2020-01-27",
    ])
    values = [
        0.01, 0.02, 0.03,
        0.10, 0.20, 0.30, 0.40, 1.00,
        -0.02, 0.04,
        np.nan,
    ]
    return pd.Series(values, index=dates, name="ic")


def test_weekly_ic_uses_calendar_w_fri_mean_across_paths():
    """LiteEval、A/B、深评统计与账本回写必须统一为 W-FRI 有效日均值。"""
    from qlworks.evaluation import factor_stats as fs
    from qlworks.mining import experiment_ab
    from qlworks.mining.lite_eval import LiteEval

    daily = _calendar_week_fixture()
    expected = np.array([0.02, 0.40, 0.01], dtype=float)

    # 旧 5 日块会把 [0.01, 0.02, 0.03, 0.10, 0.20] 混成 0.072。
    _metrics, weekly = LiteEval._metrics_core(
        None,
        daily.to_frame("f"),
        pd.Series({"f": 1.0}),
        pd.Series({"f": 10}),
        ["f"],
    )
    np.testing.assert_allclose(
        weekly["f"].dropna().to_numpy(dtype=float), expected, atol=1e-12
    )

    # 旧 A/B 取 W-FRI 末值，会把第二周误算成 1.00、第三周误算成 0.04。
    ab_weekly = experiment_ab._weekly_ic(daily)
    np.testing.assert_allclose(
        ab_weekly.to_numpy(dtype=float), expected, atol=1e-12
    )

    screen_mod = _load_script(
        "blocker_factor_screen_weekly_mean", "scripts/training/factor_screen.py"
    )
    screen_values = screen_mod._weekly_ic_from_result({
        "result": {"ic_stats": {"ic_series": daily}}
    })
    np.testing.assert_allclose(screen_values, expected, atol=1e-12)

    stats = fs.attach_weekly_ic_stats({"ic_series": daily})
    np.testing.assert_allclose(
        stats["weekly_ic"].to_numpy(dtype=float), expected, atol=1e-12
    )
    assert stats["weekly_ic_version"] == "calendar_w_fri_mean_v1"
    assert list(stats["weekly_ic_counts"].astype(int)) == [3, 5, 2]


def test_weekly_ic_shared_utility_preserves_counts_and_boundary_rule():
    """共享周频工具保留有效日计数、边界周规则并清洗非有限值。"""
    from qlworks.evaluation.weekly_ic import (
        WEEKLY_IC_VERSION,
        aggregate_weekly_ic,
    )

    daily = _calendar_week_fixture()
    daily.loc[pd.Timestamp("2020-01-15")] = np.inf
    bundle = aggregate_weekly_ic(daily, min_valid_days=1)
    assert bundle.version == WEEKLY_IC_VERSION
    assert bundle.min_valid_days == 1
    assert bundle.boundary_week_rule
    assert "W-FRI" in bundle.boundary_week_rule
    np.testing.assert_allclose(
        bundle.mean.to_numpy(dtype=float),
        [0.02, 0.425, 0.01],
        atol=1e-12,
    )
    assert list(bundle.counts.to_numpy(dtype=int)) == [3, 4, 2]
    assert pd.Timestamp("2020-01-31") not in bundle.mean.index
    assert not np.isclose(bundle.mean.iloc[0], 0.072)
    assert not np.isclose(bundle.mean.iloc[1], 1.0)

    strict = aggregate_weekly_ic(daily, min_valid_days=3)
    assert list(strict.counts.to_numpy(dtype=int)) == [3, 4]
    np.testing.assert_allclose(
        strict.mean.to_numpy(dtype=float), [0.02, 0.425], atol=1e-12
    )


def test_weekly_ic_legacy_rows_are_marked_and_excluded_from_dsr_prior(tmp_path):
    """旧 5 日块/周末值序列须标记需重评，不得静默混入同口径 DSR 历史。"""
    from qlworks.mining.ledger import (
        LEGACY_WEEKLY_IC_VERSION,
        Ledger,
        TrialRecord,
    )

    db_path = tmp_path / "legacy_weekly.db"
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
    rng = np.random.default_rng(17)
    for i in range(2):
        blob = np.asarray(rng.normal(size=30), dtype=np.float32).tobytes()
        conn.execute(
            "INSERT INTO trials (fingerprint, expr_qlib, family, icir, ic_weekly, verdict) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (f"legacy_{i}", "$close", "momentum_price", 0.2, blob, "deferred"),
        )
    conn.commit()
    conn.close()

    led = Ledger(str(db_path))
    assert led.seen("legacy_0")["weekly_ic_version"] == LEGACY_WEEKLY_IC_VERSION
    for i in range(2):
        led.record(TrialRecord(
            fingerprint=f"current_{i}",
            expr_qlib="$open",
            family="momentum_price",
            horizon=5,
            panel_version="p1",
            label_version="LABEL_5D",
            ic_mean=0.02,
            icir=0.3,
            n_weeks=30,
            ic_weekly=rng.normal(size=30),
            verdict="deferred",
        ))

    summary = led.multiplicity_summary(
        family="momentum_price", horizon=5, panel_version="p1",
        include_legacy_panel=True,
    )
    assert summary["n_raw"] == 4
    assert summary["legacy_weekly_ic_count"] == 2
    assert summary["requires_reevaluation"] is True

    hist = led.icir_history(
        limit=10,
        family="momentum_price",
        horizon=5,
        panel_version="p1",
        include_legacy_panel=True,
        transform="weekly_raw_sharpe",
    )
    assert len(hist) == 2
    led.close()


def test_multiplicity_summary_excludes_legacy_weekly_series_from_n_eff_and_dsr(
    tmp_path, mine_mod, monkeypatch
):
    """旧周频序列只能计入 n_raw/legacy 标记，不得进入相关性折算或降低 DSR n_trials。"""
    from qlworks.evaluation.weekly_ic import WEEKLY_IC_VERSION
    from qlworks.mining.ledger import (
        LEGACY_WEEKLY_IC_VERSION,
        Ledger,
        TrialRecord,
    )

    led = Ledger(str(tmp_path / "legacy_n_eff.db"))
    t = np.arange(60, dtype=float)
    current_a = 0.02 + 0.01 * np.sin(2.0 * np.pi * t / len(t))
    current_b = -0.03 + 0.01 * np.cos(2.0 * np.pi * t / len(t))
    legacy = np.linspace(-0.04, 0.04, len(t))
    for fp, series, version in (
        ("cur_a", current_a, WEEKLY_IC_VERSION),
        ("cur_b", current_b, WEEKLY_IC_VERSION),
        ("old_a", legacy, LEGACY_WEEKLY_IC_VERSION),
        ("old_b", legacy.copy(), LEGACY_WEEKLY_IC_VERSION),
    ):
        led.record(TrialRecord(
            fingerprint=fp,
            expr_qlib="$close",
            family="momentum_price",
            horizon=5,
            panel_version="p1",
            label_version="LABEL_5D",
            ic_mean=float(np.mean(series)),
            icir=float(np.mean(series) / np.std(series, ddof=1)),
            n_weeks=len(series),
            ic_weekly=series,
            weekly_ic_version=version,
            verdict="deferred",
        ), commit=False)
    led.flush()

    legacy_inclusive = led._load_ic_matrix(
        family="momentum_price", horizon=5, panel_version="p1"
    )
    assert len(legacy_inclusive) == 4
    assert led._effective_n_from_series(legacy_inclusive) < 4.0

    summary = led.multiplicity_summary(
        family="momentum_price", horizon=5, panel_version="p1"
    )
    assert summary["n_raw"] == 4
    assert summary["n_series"] == 2
    assert summary["n_missing_series"] == 2
    assert summary["series_coverage"] == pytest.approx(0.5)
    assert summary["legacy_weekly_ic_count"] == 2
    assert summary["requires_reevaluation"] is True
    assert summary["method"] == "partial_series_conservative"
    assert "2/4" in summary["degradation_reason"]
    assert summary["n_eff"] == pytest.approx(4.0, rel=1e-6)
    assert len(led._load_ic_matrix(
        family="momentum_price",
        horizon=5,
        panel_version="p1",
        weekly_ic_version=WEEKLY_IC_VERSION,
    )) == 2

    dsr_calls = []

    def _spy_deflated_sharpe(series, **kwargs):
        dsr_calls.append(dict(kwargs))
        return {
            "valid": True,
            "dsr": 0.9,
            "statistics_mode": "empirical",
            "sharpe_transform": "weekly_raw",
            "annualized": False,
            "n_obs": len(series),
            "sr_weekly": 0.4,
            "skew": 0.0,
            "kurt": 3.0,
            "reason": "",
        }

    monkeypatch.setattr(
        mine_mod, "_load_pbo_series", lambda *_a, **_k: [np.arange(20)] * 3
    )
    monkeypatch.setattr(
        "qlworks.mining.overfit.pbo",
        lambda *_a, **_k: {
            "pbo": 0.1, "n_splits": 10, "n_factors": 3, "n_obs": 20,
        },
    )
    monkeypatch.setattr(
        "qlworks.mining.overfit.deflated_sharpe_from_series",
        _spy_deflated_sharpe,
    )
    rejected = {"overfit": 0}
    kept, report = mine_mod._apply_overfit_gate(
        [("fp_cand", 0.04, 0.4)],
        led,
        {"fp_cand": "momentum_price"},
        {"fp_cand": 5},
        "p1",
        0.0,
        0.5,
        rejected,
        weekly_of={"fp_cand": current_a},
    )
    assert len(dsr_calls) == 1
    assert dsr_calls[0]["n_trials"] == 4
    group = report["dsr"]["groups"]["momentum_price_5d"]
    assert group["n_eff"] == pytest.approx(4.0)
    assert group["series_coverage"] == pytest.approx(0.5)
    assert group["legacy_weekly_ic_count"] == 2
    assert group["requires_reevaluation"] is True
    assert report["dsr"]["items"][0]["n_eff"] == pytest.approx(4.0)
    assert kept == [("fp_cand", 0.04, 0.4)]
    led.close()


def test_experiment_and_eval_identities_mark_weekly_ic_version():
    """新实验身份与深评/准入身份须携带周频版本，旧身份自然隔离。"""
    from qlworks.evaluation.deep_eval import build_eval_experiment_identity
    from qlworks.experiment_identity import build_experiment_identity

    legacy = build_experiment_identity(
        "fp_week",
        horizon=5,
        panel_version="p1",
        label_version="LABEL_5D",
    )
    current = build_experiment_identity(
        "fp_week",
        horizon=5,
        panel_version="p1",
        label_version="LABEL_5D",
        weekly_ic_version="calendar_w_fri_mean_v1",
    )
    assert current.experiment_id != legacy.experiment_id
    assert current.to_dict()["weekly_ic_version"] == "calendar_w_fri_mean_v1"

    factor = {
        "name": "M_WEEK",
        "expr": "Mean($close, 5)",
        "category": "momentum_price",
        "label_horizon": 5,
        "mining_meta": {
            "fingerprint": "fp_week",
            "engine": "random",
            "panel_version": "p1",
            "label_version": "LABEL_5D",
            "experiment_identity": legacy.to_dict(),
        },
    }
    identity = build_eval_experiment_identity(
        factor,
        horizon=5,
        pool="main_board",
        start_time="2020-01-01",
        end_time="2022-12-31",
        identity_manifest={"data_snapshot_id": "snap_1"},
        source_sig="src_1",
    )
    assert identity is not None
    assert identity.weekly_ic_version == "calendar_w_fri_mean_v1"

    screen_mod = _load_script(
        "blocker_factor_screen_weekly_identity", "scripts/training/factor_screen.py"
    )
    _identity_id, payload = screen_mod._build_admission_experiment_identity(
        factor,
        horizon=5,
        window={"corr_start": "2020-01-01", "corr_end": "2022-12-31"},
        pool="main_board",
        identity_manifest={"data_snapshot_id": "snap_1"},
        source_sig="src_1",
    )
    assert payload["weekly_ic_version"] == "calendar_w_fri_mean_v1"
