"""阶段 1：可信评价、可实施组合与冻结模型消融回归测试。

全部使用合成小面板和临时账本，不读取生产数据、不修改生产候选池。
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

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


def test_experiment_identity_covers_universe_searcher_and_trial_kind():
    """股票池、搜索器和试验类型变化都必须生成独立实验身份。"""
    from qlworks.experiment_identity import (
        build_experiment_identity,
        experiment_id_from_identity,
    )

    base = build_experiment_identity(
        "fp_stage1",
        panel_version="panel_v2",
        label_version="LABEL_5D",
        universe_version="main_board_pit_v1",
        searcher="random",
        trial_kind="auto",
        window_start="2010-01-01",
        window_end="2022-12-31",
        horizon=5,
    )
    assert experiment_id_from_identity(base.to_dict()) == base.experiment_id
    for key, value in (
        ("universe_version", "main_board_pit_v2"),
        ("searcher", "manual_grid"),
        ("trial_kind", "manual_retune"),
    ):
        payload = base.to_dict()
        payload[key] = value
        assert experiment_id_from_identity(payload) != base.experiment_id


def test_ledger_counts_manual_evaluations_and_correlations(tmp_path):
    """自动试次与人工重评统一计入基数，相关序列不得按独立试验高估。"""
    from qlworks.experiment_identity import build_experiment_identity
    from qlworks.mining.ledger import Ledger, TrialRecord

    led = Ledger(str(tmp_path / "trials.db"))
    rng = np.random.default_rng(11)
    auto_series = rng.normal(size=40)
    auto_id = build_experiment_identity(
        "fp_same",
        universe_version="main_board_v1",
        searcher="random",
        trial_kind="auto",
        horizon=5,
        panel_version="p1",
        label_version="LABEL_5D",
    )
    led.record(
        TrialRecord(
            fingerprint="fp_same",
            expr_qlib="Mean($close, 5)",
            family="momentum_price",
            horizon=5,
            panel_version="p1",
            ic_weekly=auto_series,
            ic_mean=0.01,
            icir=0.2,
            verdict="deferred",
            experiment_id=auto_id.experiment_id,
            experiment_identity=auto_id.to_dict(),
        )
    )

    manual_id = build_experiment_identity(
        "fp_same",
        universe_version="main_board_v1",
        searcher="manual_grid",
        trial_kind="manual_retune",
        horizon=5,
        panel_version="p1",
        label_version="LABEL_5D",
    )
    led.record_evaluation(
        "fp_same",
        manual_id.experiment_id,
        manual_id.to_dict(),
        verdict="deferred",
        metrics={"ic_mean": 0.012, "icir": 0.25},
        family="momentum_price",
        horizon=5,
        ic_weekly=auto_series.copy(),
    )

    summary = led.multiplicity_summary(
        family="momentum_price", horizon=5, panel_version="p1"
    )
    assert summary["n_trials"] == 1
    assert summary["n_evaluation_only"] == 1
    assert summary["n_raw"] == 2
    assert summary["n_eff"] == pytest.approx(1.0, rel=1e-6)
    assert summary["method"] == "correlation_effective_n"

    independent_id = build_experiment_identity(
        "fp_other",
        universe_version="main_board_v1",
        searcher="manual_grid",
        trial_kind="manual_revaluation",
        horizon=5,
        panel_version="p1",
        label_version="LABEL_5D",
    )
    led.record_evaluation(
        "fp_other",
        independent_id.experiment_id,
        independent_id.to_dict(),
        verdict="deferred",
        metrics={"ic_mean": 0.02, "icir": 0.4},
        family="momentum_price",
        horizon=5,
        ic_weekly=rng.normal(size=40),
    )
    updated = led.multiplicity_summary(
        family="momentum_price", horizon=5, panel_version="p1"
    )
    assert updated["n_raw"] == 3
    assert 1.0 < updated["n_eff"] < 3.0
    assert led.correction_level(
        family="momentum_price", horizon=5, panel_version="p1"
    )["n_raw"] == 3
    led.close()


def test_deflated_sharpe_uses_empirical_moments_and_fails_closed():
    """DSR 必须使用实际偏度/峰度；短样本与非法序列拒绝，近似口径需显式标记。"""
    from scipy.stats import kurtosis, skew

    from qlworks.mining.overfit import deflated_sharpe_from_series

    series = np.array(
        [-0.03, -0.02, -0.01, 0.0, 0.01, 0.02, 0.03, 0.04, 0.05, -0.04] * 4,
        dtype=float,
    )
    result = deflated_sharpe_from_series(
        series, n_trials=20, sr_std=0.05, min_obs=20
    )
    assert result["valid"] is True
    assert result["statistics_mode"] == "empirical"
    assert result["skew"] == pytest.approx(float(skew(series, bias=False)))
    assert result["kurt"] == pytest.approx(float(kurtosis(series, fisher=False, bias=False)))
    assert np.isfinite(result["dsr"])

    short = deflated_sharpe_from_series([0.1, 0.2, -0.1], n_trials=20, sr_std=0.05)
    assert short["valid"] is False
    assert short["reason"] == "insufficient_obs"
    assert np.isnan(short["dsr"])

    invalid = deflated_sharpe_from_series(
        [0.1, np.nan] * 10, n_trials=20, sr_std=0.05
    )
    assert invalid["valid"] is False
    assert invalid["reason"] == "insufficient_valid_obs"

    approximate = deflated_sharpe_from_series(
        [0.1, 0.2], n_trials=20, sr_std=0.05, allow_approximation=True
    )
    assert approximate["valid"] is True
    assert approximate["statistics_mode"] == "approximate_gaussian"
    assert approximate["approximation_reason"]


def test_overfit_gate_requires_weekly_series_in_strict_mode(monkeypatch):
    """严格模式缺少周频 IC 序列时必须 fail-closed，不得静默套高斯近似。"""
    mod = _load_script("stage1_mine_factors", "scripts/mining/mine_factors.py")

    class _FakeConn:
        def execute(self, *_a, **_k):
            return self

        def fetchall(self):
            return [(52,)]

    class _FakeLedger:
        def __init__(self):
            self.conn = _FakeConn()
            self.marks = []

        def effective_n(self, **_kwargs):
            return 25.0

        def icir_history(self, **_kwargs):
            return [0.1, -0.1, 0.2]

        def mark_verdict(self, fp, verdict, **kw):
            self.marks.append((fp, verdict, kw))

    monkeypatch.setattr(mod, "_load_pbo_series", lambda *_a, **_k: [np.arange(20)] * 3)
    monkeypatch.setattr(
        "qlworks.mining.overfit.pbo",
        lambda *_a, **_k: {"pbo": 0.1, "n_splits": 10, "n_factors": 3, "n_obs": 20},
    )
    rejected = {"overfit": 0}
    ledger = _FakeLedger()
    kept, report = mod._apply_overfit_gate(
        [("fp_strict", 0.05, 1.0)],
        ledger,
        {"fp_strict": "momentum_price"},
        {"fp_strict": 5},
        "panel_v1",
        0.5,
        0.5,
        rejected,
        weekly_of={},
    )
    assert kept == []
    assert rejected["overfit"] == 1
    item = report["dsr"]["items"][0]
    assert item["statistics_mode"] == "empirical"
    assert item["reason"] == "missing_weekly_series"
    assert ledger.marks


def test_negative_control_blocks_bulk_false_admission_and_measures_recall():
    """零信号不得因配额被批量误收；已知合成信号须提供可复核召回统计。"""
    from qlworks.evaluation.negative_control import (
        NegativeControlSpec,
        run_selection_study,
    )

    spec = NegativeControlSpec(
        n_candidates=18,
        n_dates=70,
        n_stocks=36,
        seeds=(7, 11, 19),
        top_k=4,
        alpha=0.01,
        min_coverage=0.72,
        min_nunique=20,
        min_samples=200,
        min_ic=0.04,
        min_icir=0.35,
        min_net_return=0.0,
        cost_bps=25.0,
    )
    null = run_selection_study(spec, signal_strength=0.0)
    assert null["signal_kind"] == "null"
    assert null["preregistration"]["version"] == spec.version()
    assert null["false_admission_rate"] <= 0.05
    assert max(null["distribution"]["admitted_counts"]) <= 1
    assert len(null["distribution"]["admitted_counts"]) == len(spec.seeds)

    known = run_selection_study(spec, signal_strength=0.08)
    assert known["signal_kind"] == "known_signal"
    assert known["recall_statistics"]["mean_recall"] >= 0.5
    assert known["recall_statistics"]["n_signal_candidates"] == len(spec.seeds)


def _portfolio_panel() -> tuple[pd.DataFrame, pd.Series]:
    """构造 6 只股票 3 日面板，包含涨跌停、停牌和资金容量所需字段。"""
    dates = pd.to_datetime(["2020-01-02", "2020-01-03", "2020-01-06"])
    stocks = ["A", "B", "C", "D", "E", "F"]
    industries = {"A": "X", "B": "X", "C": "Y", "D": "Y", "E": "Z", "F": "Z"}
    rows = []
    for di, dt in enumerate(dates):
        for si, stock in enumerate(stocks):
            score = {
                0: {"A": 0.95, "B": 0.90, "C": 0.85, "D": 0.80, "E": 0.40, "F": 0.30},
                1: {"A": -0.80, "B": 0.95, "C": 0.90, "D": 0.85, "E": 0.40, "F": 0.30},
                2: {"A": -0.90, "B": 0.95, "C": 0.90, "D": 0.85, "E": 0.40, "F": 0.30},
            }[di][stock]
            ret = {"A": 0.005, "B": 0.012, "C": 0.008, "D": 0.006, "E": 0.0, "F": 0.0}[stock]
            rows.append({
                "datetime": dt,
                "instrument": stock,
                "score": score,
                "ret": ret,
                "benchmark_ret": 0.004,
                "industry": industries[stock],
                "amount": 1e9,
                "volume": 1e7,
                "suspended": False,
                "limit_up": bool(di == 0 and stock == "B"),
                "limit_down": bool(di == 1 and stock == "A"),
                "change_pct": 0.0,
            })
    frame = pd.DataFrame(rows).set_index(["datetime", "instrument"]).sort_index()
    benchmark = frame.groupby(level="datetime")["benchmark_ret"].first()
    return frame, benchmark


def test_ashare_implementable_portfolio_costs_constraints_and_capacity():
    """可实施多头应体现净超额、权重约束、不可成交递延及容量违约。"""
    from qlworks.evaluation.ashare_portfolio import run_implementable_study

    panel, benchmark = _portfolio_panel()
    report = run_implementable_study(
        panel,
        benchmark_returns=benchmark,
        top_k=2,
        max_position_weight=0.5,
        max_industry_weight=0.5,
        rebalance_days=1,
        cost_bps_scenarios=(25.0, 50.0),
        aum_levels=(1e8, 5e9),
        max_participation=0.10,
        impact_coeff_bps=10.0,
    )
    low, high = report["long_only"]["25bp"], report["long_only"]["50bp"]
    assert low["net_excess_return"] > high["net_excess_return"]
    assert low["max_single_weight"] <= 0.5 + 1e-9
    assert low["max_industry_weight"] <= 0.5 + 1e-9
    assert low["deferred_holding_days"] >= 1
    assert low["final_holdings"][:2] == ["B", "C"]
    assert report["long_short_research"]["reported_separately"] is True
    assert report["long_short_research"]["metrics"]["annual_return"] is not None

    curve = {round(float(row["aum"])): row for row in report["capacity_curve"]}
    assert curve[100_000_000]["participation_violations"] == 0
    assert curve[5_000_000_000]["participation_violations"] >= 1
    assert curve[5_000_000_000]["net_return"] < curve[100_000_000]["net_return"]
    assert report["capacity_evidence_status"] == "offline_scenario_only"


def test_ashare_portfolio_derives_tradability_from_board_rules():
    """缺少显式涨跌停/停牌列时，应复用现有量价与板块阈值推导不可成交状态。"""
    from qlworks.evaluation.ashare_portfolio import simulate_long_only

    panel, benchmark = _portfolio_panel()
    panel = panel.drop(columns=["suspended", "limit_up", "limit_down"]).copy()
    panel.loc[(pd.Timestamp("2020-01-02"), "B"), "change_pct"] = 0.10
    panel.loc[(pd.Timestamp("2020-01-03"), "A"), "change_pct"] = -0.10
    report = simulate_long_only(
        panel,
        benchmark,
        top_k=2,
        max_position_weight=0.5,
        max_industry_weight=0.5,
        rebalance_days=1,
        cost_bps=25.0,
    )
    assert report["deferred_holding_days"] >= 1
    assert report["unfilled_orders"] >= 1
    assert report["final_holdings"][:2] == ["B", "C"]


def test_ashare_portfolio_uses_shared_eligibility_and_st_limit_mask():
    """组合选股必须剔除 ST、上市不足 250 日和退市股票，并识别 ST 5% 涨停。"""
    from qlworks.evaluation.ashare_portfolio import simulate_long_only

    dt = pd.Timestamp("2020-01-02")
    rows = [
        {
            "datetime": dt,
            "instrument": "600001.SH",
            "score": 4.0,
            "ret": 0.01,
            "industry": "X",
            "amount": 1e9,
            "volume": 1e7,
            "suspended": False,
            "limit_up": False,
            "limit_down": False,
            "change_pct": 0.052,
            "is_st": True,
            "listed_days": 500,
            "delisted": False,
        },
        {
            "datetime": dt,
            "instrument": "600002.SH",
            "score": 3.0,
            "ret": 0.01,
            "industry": "Y",
            "amount": 1e9,
            "volume": 1e7,
            "suspended": False,
            "limit_up": False,
            "limit_down": False,
            "change_pct": 0.0,
            "is_st": False,
            "listed_days": 10,
            "delisted": False,
        },
        {
            "datetime": dt,
            "instrument": "600003.SH",
            "score": 2.0,
            "ret": 0.01,
            "industry": "Z",
            "amount": 1e9,
            "volume": 1e7,
            "suspended": False,
            "limit_up": False,
            "limit_down": False,
            "change_pct": 0.0,
            "is_st": False,
            "listed_days": 500,
            "delisted": True,
        },
        {
            "datetime": dt,
            "instrument": "600004.SH",
            "score": 1.0,
            "ret": 0.0,
            "industry": "W",
            "amount": 1e9,
            "volume": 1e7,
            "suspended": False,
            "limit_up": False,
            "limit_down": False,
            "change_pct": 0.0,
            "is_st": False,
            "listed_days": 500,
            "delisted": False,
        },
    ]
    panel = pd.DataFrame(rows).set_index(["datetime", "instrument"]).sort_index()
    report = simulate_long_only(
        panel,
        pd.Series(0.0, index=[dt]),
        top_k=1,
        max_position_weight=1.0,
        max_industry_weight=1.0,
        rebalance_days=1,
        cost_bps=0.0,
    )
    assert report["final_holdings"] == ["600004.SH"]
    assert report["eligibility_summary"]["masked_rows"] == 3
    assert report["eligibility_summary"]["st_masked"] == 1
    assert report["eligibility_summary"]["limit_up_rows"] >= 1


def test_ashare_portfolio_reads_shared_eligibility_mask_from_qlib_data_dir(tmp_path):
    """组合模拟应复用 build_tradeable_mask 的 ST、IPO 250 日与退市资格。"""
    from qlworks.evaluation.ashare_portfolio import simulate_long_only
    from qlworks.factors import filter_utils as fu

    dates = pd.bdate_range("2020-01-02", periods=260)
    target = dates[-1]
    (tmp_path / "instruments").mkdir(parents=True)
    (tmp_path / "calendars").mkdir(parents=True)
    (tmp_path / "calendars" / "day.txt").write_text(
        "\n".join(d.strftime("%Y-%m-%d") for d in dates),
        encoding="utf-8",
    )
    (tmp_path / "instruments" / "all.txt").write_text(
        "\n".join(
            [
                "600001.SH 2010-01-01 9999-12-31",
                f"600002.SH {(target - pd.Timedelta(days=20)).strftime('%Y-%m-%d')} 9999-12-31",
                f"600003.SH 2010-01-01 {(target - pd.Timedelta(days=1)).strftime('%Y-%m-%d')}",
                "600004.SH 2010-01-01 9999-12-31",
            ]
        ),
        encoding="utf-8",
    )
    (tmp_path / "instruments" / "st_periods.csv").write_text(
        "code,start_date,end_date\n600001,20200101,20201231\n",
        encoding="utf-8",
    )

    rows = []
    for score, code in zip(
        [4.0, 3.0, 2.0, 1.0],
        ["600001.SH", "600002.SH", "600003.SH", "600004.SH"],
    ):
        rows.append(
            {
                "datetime": target,
                "instrument": code,
                "score": score,
                "ret": 0.0,
                "industry": code[-2:],
                "amount": 1e9,
                "volume": 1e7,
                "suspended": False,
                "limit_up": False,
                "limit_down": False,
                "change_pct": 0.0,
            }
        )
    panel = pd.DataFrame(rows).set_index(["datetime", "instrument"]).sort_index()
    benchmark = pd.Series(0.0, index=[target])

    fu._load_stock_name_map.cache_clear()
    fu._load_calendar_dates.cache_clear()
    fu._load_st_periods.cache_clear()
    try:
        report = simulate_long_only(
            panel,
            benchmark,
            top_k=1,
            max_position_weight=1.0,
            max_industry_weight=1.0,
            rebalance_days=1,
            cost_bps=0.0,
            qlib_data_dir=tmp_path,
        )
    finally:
        fu._load_stock_name_map.cache_clear()
        fu._load_calendar_dates.cache_clear()
        fu._load_st_periods.cache_clear()

    assert report["final_holdings"] == ["600004.SH"]
    assert report["eligibility_summary"]["masked_rows"] == 3
    assert report["eligibility_summary"]["st_masked"] == 1
    assert report["eligibility_summary"]["ipo_masked"] == 1
    assert report["eligibility_summary"]["delisted_masked"] == 1


def test_frozen_model_ablation_is_deterministic_and_injectable():
    """冻结切分、配置和种子后，模型消融可复现且不根据候选表现调参。"""
    from qlworks.models.ablation import FrozenAblationSpec, run_frozen_ablation

    rng = np.random.default_rng(42)
    dates = pd.bdate_range("2020-01-02", periods=48)
    instruments = [f"S{i:02d}" for i in range(18)]
    idx = pd.MultiIndex.from_product([dates, instruments], names=["datetime", "instrument"])
    n = len(idx)
    f0 = rng.normal(size=n)
    f1 = rng.normal(size=n)
    cand = rng.normal(size=n)
    label = 0.02 * f0 + 0.01 * f1 + 0.005 * cand + rng.normal(0, 0.02, n)
    panel = pd.DataFrame({"f0": f0, "f1": f1, "candidate": cand}, index=idx)
    label_s = pd.Series(label, index=idx, name="ret")

    calls = []

    class _FixedModel:
        def __init__(self, cfg, seed):
            calls.append((dict(cfg), int(seed)))
            self.cfg = dict(cfg)

        def fit(self, x, y):
            self._feature = int(self.cfg["use_feature"])
            return self

        def predict(self, x):
            return np.asarray(x)[:, self._feature]

    def factory(cfg, seed):
        return _FixedModel(cfg, seed)

    spec = FrozenAblationSpec(
        train_end="2020-02-14",
        valid_end="2020-02-28",
        oos_start="2020-03-02",
        oos_end="2020-03-31",
        seeds=(7, 11),
        cost_bps=25.0,
        top_k=5,
        annualization_factor=252.0,
    )
    kwargs = {
        "panel": panel,
        "label": label_s,
        "original_features": ["f0", "f1"],
        "candidate_features": ["candidate"],
        "spec": spec,
        "model_config": {"use_feature": 0, "alpha": 0.1},
        "model_factory": factory,
    }
    first = run_frozen_ablation(**kwargs)
    second = run_frozen_ablation(**kwargs)
    assert first["spec_fingerprint"] == second["spec_fingerprint"]
    assert first["arms"] == second["arms"]
    assert first["frozen"] is True
    assert first["hyperparameter_tuning"] is False
    assert len(calls) == 8
    assert {cfg["use_feature"] for cfg, _ in calls} == {0}
    assert [seed for _, seed in calls] == [7, 11, 7, 11, 7, 11, 7, 11]
    for arm in ("original", "original_plus_candidate"):
        metrics = first["arms"][arm]
        for key in ("rank_ic", "net_return_cumulative", "net_sharpe",
                    "max_drawdown", "turnover"):
            assert key in metrics
            assert np.isfinite(metrics[key])

    with pytest.raises(ValueError, match="OOS"):
        run_frozen_ablation(
            **{**kwargs, "spec": FrozenAblationSpec(
                train_end="2020-03-01", valid_end="2020-03-10",
                oos_start="2020-03-01", oos_end="2020-03-31",
            )}
        )
