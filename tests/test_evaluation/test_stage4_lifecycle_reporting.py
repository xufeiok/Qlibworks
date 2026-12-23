"""阶段 4：shadow/champion、容量、前向监测、研究卡与离线报告测试。"""

from __future__ import annotations

import importlib.util
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


ROOT = Path(__file__).resolve().parents[2]


def _ablation_panel():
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
    return panel, pd.Series(label, index=idx, name="ret")


def test_shadow_champion_challenger_same_rules_and_reproducible():
    """原池与新池必须同数据、同模型、同交易规则，结果可复现。"""
    from qlworks.evaluation.shadow import run_shadow_comparison
    from qlworks.models.ablation import FrozenAblationSpec

    panel, label = _ablation_panel()

    class _Model:
        def __init__(self, cfg, seed):
            self.cfg = dict(cfg)
            self.seed = int(seed)

        def fit(self, x, y):
            return self

        def predict(self, x):
            return np.asarray(x)[:, 0] + 0.1 * np.asarray(x)[:, -1]

    spec = FrozenAblationSpec(
        train_end="2020-02-14",
        valid_end="2020-02-28",
        oos_start="2020-03-02",
        oos_end="2020-03-31",
        seeds=(7, 11),
        cost_bps=25.0,
        top_k=5,
    )
    kwargs = {
        "panel": panel,
        "label": label,
        "champion_features": ["f0", "f1"],
        "challenger_features": ["f0", "f1", "candidate"],
        "spec": spec,
        "model_config": {"frozen": True},
        "model_factory": _Model,
    }
    first = run_shadow_comparison(**kwargs)
    second = run_shadow_comparison(**kwargs)
    assert first["same_data"] is True
    assert first["same_model"] is True
    assert first["same_trading_rules"] is True
    assert first["reproducible"] is True
    assert first["spec_fingerprint"] == second["spec_fingerprint"]
    assert first["champion"] == second["champion"]
    assert first["challenger"] == second["challenger"]
    assert first["champion"]["rank_ic"] == second["champion"]["rank_ic"]
    assert first["delta"]["net_return_cumulative"] == pytest.approx(
        first["challenger"]["net_return_cumulative"]
        - first["champion"]["net_return_cumulative"]
    )
    assert first["auto_promote_allowed"] is False
    assert first["evidence_status"] == "offline_shadow_only"

    with pytest.raises(ValueError, match="包含"):
        run_shadow_comparison(**{**kwargs, "challenger_features": ["f0", "candidate"]})


def _capacity_panel():
    dates = pd.bdate_range("2020-01-02", periods=5)
    stocks = [f"S{i}" for i in range(6)]
    rows = []
    for di, dt in enumerate(dates):
        for si, stock in enumerate(stocks):
            rows.append({
                "datetime": dt,
                "instrument": stock,
                "score": float(6 - si) + 0.1 * di,
                "ret": 0.002 * (si + 1),
                "industry": f"I{si % 2}",
                "amount": 1e9,
                "volume": 1e7,
                "suspended": False,
                "limit_up": False,
                "limit_down": False,
            })
    return pd.DataFrame(rows).set_index(["datetime", "instrument"]), pd.Series(
        0.001, index=dates
    )


def test_capacity_curve_reuses_stage1_model_and_reports_violations():
    """阶段 4 容量曲线必须复用阶段 1 成本/参与率模型并显式报告违约。"""
    from qlworks.evaluation.ashare_portfolio import run_capacity_curve, run_implementable_study

    panel, benchmark = _capacity_panel()
    curve = run_capacity_curve(
        panel,
        benchmark,
        aum_levels=(1e8, 5e9),
        max_participation=0.10,
        cost_bps=25.0,
        top_k=2,
        max_position_weight=0.5,
        max_industry_weight=0.5,
        rebalance_days=1,
        annualization_factor=50.4,
    )
    assert curve["evidence_status"] == "offline_scenario_only"
    assert curve["assumptions"]["annualization_factor"] == pytest.approx(50.4)
    rows = {round(float(row["aum"])): row for row in curve["rows"]}
    assert rows[100_000_000]["participation_violations"] == 0
    assert rows[5_000_000_000]["participation_violations"] >= 1
    study = run_implementable_study(
        panel,
        benchmark,
        aum_levels=(1e8, 5e9),
        max_participation=0.10,
        cost_bps_scenarios=(25.0,),
        top_k=2,
        max_position_weight=0.5,
        max_industry_weight=0.5,
        rebalance_days=1,
        annualization_factor=50.4,
    )
    assert study["capacity_curve"] == curve["rows"]
    assert study["constraints"]["annualization_factor"] == pytest.approx(50.4)


def _forward_data():
    from qlworks.evaluation.forward_monitor import ForwardMonitorData

    rng = np.random.default_rng(123)
    dates = pd.bdate_range("2023-01-02", periods=60)
    stocks = [f"S{i:02d}" for i in range(16)]
    idx = pd.MultiIndex.from_product([dates, stocks], names=["datetime", "instrument"])
    n_dates, n_stocks = len(dates), len(stocks)
    alpha = np.tile(np.linspace(-1.0, 1.0, n_stocks), n_dates)
    factor_vals = -alpha + rng.normal(0.0, 0.8, len(idx))
    label_vals = alpha + rng.normal(0.0, 0.2, len(idx))
    factor = pd.Series(factor_vals, index=idx, name="factor")
    label = pd.Series(label_vals, index=idx, name="label")
    returns = pd.Series(label_vals * 0.01, index=idx, name="ret")

    holdings_rows = []
    for di, dt in enumerate(dates):
        selected = set(stocks[:8] if di % 2 == 0 else stocks[4:12])
        for stock in stocks:
            holdings_rows.append({
                "datetime": dt,
                "instrument": stock,
                "weight": 1.0 / 8.0 if stock in selected else 0.0,
            })
    holdings = pd.DataFrame(holdings_rows).set_index(
        ["datetime", "instrument"]
    ).sort_index()

    executions = pd.DataFrame([
        {
            "datetime": dates[i],
            "instrument": stocks[i % len(stocks)],
            "arrival_price": 10.0,
            "fill_price": 10.01 if i % 2 == 0 else 9.99,
            "quantity": 1000,
            "side": "buy" if i % 2 == 0 else "sell",
        }
        for i in range(0, len(dates), 5)
    ])
    peers = pd.DataFrame(
        {
            "peer_a": rng.normal(size=len(idx)),
            "peer_b": rng.normal(size=len(idx)),
        },
        index=idx,
    )
    market_return = pd.Series(rng.normal(0.0, 0.01, len(dates)), index=dates, name="mkt")
    return ForwardMonitorData(
        factor=factor,
        label=label,
        returns=returns,
        holdings=holdings,
        executions=executions,
        peer_factors=peers,
        market_return=market_return,
    )


def test_forward_monitor_uses_new_data_only_and_blocks_touched_auto_retire():
    """前向监测只消费新增数据；2023+ touched validation 不得触发自动退役。"""
    from qlworks.evaluation.forward_monitor import ForwardMonitorSpec, run_forward_monitor

    data = _forward_data()
    spec = ForwardMonitorSpec(
        factor_name="F_DEMO",
        expected_direction=1,
        training_end="2022-12-31",
        rolling_window=20,
        min_new_periods=10,
        downgrade_icir=0.20,
        direction_realization_min=0.55,
        turnover_max=0.80,
        slippage_bps_max=30.0,
        crowding_max=0.70,
        conditional_corr_max=0.70,
    )
    report = run_forward_monitor(
        data, spec, last_processed_date="2023-01-01"
    )
    assert report["status"] == "ok"
    assert report["validation_status"] == "touched_validation"
    assert report["auto_retire_allowed"] is False
    assert report["suggested_action"] == "downweight"
    assert report["retirement_suggestion"] is False
    assert report["retirement_block_reason"]
    assert report["input_rows_used"] > 0
    assert report["processed_through"] == "2023-03-24"
    for key in (
        "rolling_ic", "rolling_icir", "direction_realization", "turnover",
        "slippage_bps", "holding_contribution", "crowding", "conditional_correlation",
    ):
        assert key in report["metrics"]
    assert report["metrics"]["direction_realization"] < 0.55
    assert report["metrics"]["slippage_bps"] == pytest.approx(10.0, abs=1.0)

    repeated = run_forward_monitor(
        data, spec, last_processed_date=report["processed_through"]
    )
    assert repeated["status"] == "insufficient_new_data"
    assert repeated["input_rows_used"] == 0
    assert repeated["suggested_action"] == "none"
    assert repeated["auto_retire_allowed"] is False

    bad = replace(data, peer_factors=pd.DataFrame())
    with pytest.raises(ValueError, match="拥挤"):
        run_forward_monitor(bad, spec, last_processed_date="2023-01-01")


def test_research_card_schema_links_experiment_identity_and_fails_closed():
    """研究卡必须含机制、状态、数据依赖、事前事后、证伪与退出条件并绑定实验身份。"""
    from qlworks.evaluation.research_card import (
        FactorResearchCard,
        build_research_card,
        validate_research_card,
    )
    from qlworks.experiment_identity import build_experiment_identity
    from qlworks.mining import grammar as G

    identity = build_experiment_identity(
        "fp_card",
        panel_version="p1",
        label_version="LABEL_5D",
        horizon=5,
        searcher="manual",
        trial_kind="manual_revaluation",
    )
    field_meta = replace(
        G.load_registry()["$roe"],
        source="financial_indicators",
        freq="q",
        pit_lag=1,
        dim="ratio",
    )
    card = build_research_card(
        factor_name="F_CARD",
        identity=identity,
        mechanism_hypothesis="高盈利质量在风险厌恶阶段获得溢价",
        expected_direction=1,
        applicable_states=["normal", "high_uncertainty"],
        invalidation_states=["行业政策冲击"],
        data_fields=[field_meta],
        ex_ante={
            "research_window": "2010-2022",
            "entry_rule": "industry_market_neutral",
            "pre_registered": True,
        },
        ex_post={"evidence": "offline_synthetic_only", "not_tuned_on_oos": True},
        falsifiability=["连续12周方向兑现率低于40%"],
        exit_conditions=["连续12周滚动ICIR低于0.20且方向失效"],
        limitations=["未完成真实前向跟踪"],
        created_at="2026-12-23",
    )
    payload = card.to_dict()
    assert payload["experiment_id"] == identity.experiment_id
    assert payload["experiment_identity"] == identity.to_dict()
    assert payload["expected_direction"] == 1
    assert payload["data_dependencies"][0]["source"] == "financial_indicators"
    assert payload["data_dependencies"][0]["freq"] == "q"
    assert payload["data_dependencies"][0]["pit_lag"] == 1
    assert payload["data_dependencies"][0]["dim"] == "ratio"
    assert validate_research_card(payload)["factor_name"] == "F_CARD"
    assert FactorResearchCard.from_dict(payload).to_dict() == payload

    bad = dict(payload)
    bad["mechanism_hypothesis"] = ""
    with pytest.raises(ValueError, match="机制"):
        validate_research_card(bad)
    bad2 = dict(payload)
    bad2["expected_direction"] = 0
    with pytest.raises(ValueError, match="预期方向"):
        validate_research_card(bad2)
    bad3 = dict(payload)
    bad3["experiment_id"] = "exp_wrong"
    with pytest.raises(ValueError, match="实验身份"):
        validate_research_card(bad3)


def test_offline_research_report_cli_demo_and_fail_closed(tmp_path):
    """离线报告入口以 demo 运行并写 JSON；缺输入时拒绝运行。"""
    path = ROOT / "scripts" / "evaluation" / "offline_research_report.py"
    spec = importlib.util.spec_from_file_location("offline_report_mod", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    output = tmp_path / "reports" / "offline_report.json"
    assert module.main(["--demo", "--output", str(output)]) == 0
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["schema_version"] == "offline_research_report_v1"
    for key in (
        "shadow", "capacity", "forward_monitor", "research_card", "external_acceptance"
    ):
        assert key in payload
    assert payload["shadow"]["reproducible"] is True
    assert payload["capacity"]["evidence_status"] == "offline_scenario_only"
    assert payload["forward_monitor"]["auto_retire_allowed"] is False
    assert payload["research_card"]["experiment_id"]
    assert payload["external_acceptance"]
    assert payload["validation_checks"]["offline_ready"] is True
    assert payload["validation_checks"]["live_ready"] is False
    assert payload["validation_checks"]["blocking_issues"] == []

    missing_output = tmp_path / "no_run.json"
    assert module.main(["--output", str(missing_output)]) == 2
    assert not missing_output.exists()


def test_offline_validation_checks_fail_closed_on_live_claims():
    """离线报告若声明自动晋升/退役或前向证据不完整，不得标记 offline_ready。"""
    from qlworks.evaluation.offline_acceptance import validate_offline_report

    payload = {
        "shadow": {
            "reproducible": True,
            "same_data": True,
            "same_model": True,
            "same_trading_rules": True,
            "auto_promote_allowed": True,
            "evidence_status": "offline_shadow_only",
        },
        "capacity": {
            "evidence_status": "offline_scenario_only",
            "rows": [{
                "aum": 1e8,
                "net_return": 0.01,
                "turnover": 0.1,
                "participation_violations": 0,
            }],
        },
        "forward_monitor": {
            "status": "insufficient_data",
            "factor_name": "F_DEMO",
            "auto_retire_allowed": False,
        },
        "research_card": {},
    }
    checks = validate_offline_report(payload)
    assert checks["offline_ready"] is False
    assert checks["live_ready"] is False
    assert checks["checks"]["shadow_no_auto_promote"]["passed"] is False
    assert checks["checks"]["forward_evidence_complete"]["passed"] is False
    assert any("shadow_no_auto_promote" in item for item in checks["blocking_issues"])


def test_offline_report_local_mode_fails_closed_on_missing_source(tmp_path):
    """--local 缺少真实数据源时必须返回非零且不写报告。"""
    path = ROOT / "scripts" / "evaluation" / "offline_research_report.py"
    spec = importlib.util.spec_from_file_location("offline_report_local_mod", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    output = tmp_path / "local_missing.json"
    rc = module.main([
        "--local",
        "--qlib-data-dir", str(tmp_path / "missing_qlib"),
        "--warehouse-root", str(tmp_path / "missing_warehouse"),
        "--factor-set", str(tmp_path / "missing_factor_set.json"),
        "--output", str(output),
    ])
    assert rc == 2
    assert not output.exists()
