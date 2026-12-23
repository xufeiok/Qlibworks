"""独立复核阻断项回归测试（组合、前向监测、生产链与 CLI 路径）。"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
from dataclasses import replace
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


def test_deep_eval_identity_helper_preserves_provenance_and_marks_deep_eval():
    """deep_eval 身份必须承接搜索来源与股票池版本，并显式标记深评类型。"""
    from qlworks.evaluation.deep_eval import build_eval_experiment_identity
    from qlworks.experiment_identity import build_experiment_identity

    fp = "fp_deep_chain"
    prev = build_experiment_identity(
        fp,
        panel_version="p1",
        label_version="LABEL_5D",
        horizon=5,
        engine="random",
        universe_version="main_board_sample_v1",
        searcher="random",
        trial_kind="auto",
    )
    factor = {
        "name": "M_CHAIN",
        "expr": "Mean($close, 5)",
        "category": "momentum_price",
        "label_horizon": 5,
        "mining_meta": {
            "fingerprint": fp,
            "engine": "random",
            "panel_version": "p1",
            "label_version": "LABEL_5D",
            "experiment_identity": prev.to_dict(),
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
    assert identity.universe_version == "main_board_sample_v1"
    assert identity.searcher == "random"
    assert identity.trial_kind == "deep_eval"
    assert identity.engine == "factor_screen"
    assert identity.panel_version == "p1"
    assert identity.label_version == "LABEL_5D"


def test_factor_screen_sync_records_deep_eval_family_horizon_weekly_and_provenance(
    tmp_path, monkeypatch
):
    """factor_screen 回写深评时须传 family/horizon/IC 序列和完整身份上下文。"""
    from qlworks.experiment_identity import build_experiment_identity
    from qlworks.mining import bridge, grammar as G
    from qlworks.mining.ledger import Ledger, TrialRecord

    mod = _load_script("blocker_factor_screen", "scripts/training/factor_screen.py")
    fp = G.fingerprint(G.parse("Mean($close, 5)"))
    name = bridge.name_for(fp)
    led = Ledger(str(tmp_path / "trials.db"))
    led.close = lambda: None
    fast_identity = build_experiment_identity(
        fp,
        panel_version="p1",
        label_version="LABEL_5D",
        horizon=5,
        engine="random",
        universe_version="main_board_sample_v1",
        searcher="random",
        trial_kind="auto",
    )
    fast_series = np.linspace(0.01, 0.04, 24)
    led.record(TrialRecord(
        fingerprint=fp,
        expr_qlib="Mean($close, 5)",
        engine="random",
        family="momentum_price",
        horizon=5,
        label_version="LABEL_5D",
        panel_version="p1",
        ic_mean=0.02,
        icir=0.5,
        n_weeks=24,
        ic_weekly=fast_series,
        verdict="to_warehouse",
        experiment_id=fast_identity.experiment_id,
        experiment_identity=fast_identity.to_dict(),
    ))
    deep_identity = build_experiment_identity(
        fp,
        panel_version="p1",
        label_version="LABEL_5D",
        horizon=5,
        engine="factor_screen",
        universe_version="main_board_sample_v1",
        searcher="random",
        trial_kind="deep_eval",
        window_start="2020-01-01",
        window_end="2022-12-31",
    )
    daily_ic = pd.Series(
        np.sin(np.linspace(0, 12, 120)) * 0.02 + 0.02,
        index=pd.bdate_range("2020-01-02", periods=120),
    )
    record = {
        "name": name,
        "tier": "satellite",
        "ic_mean": 0.03,
        "icir_nw": 0.8,
        "label_horizon": 5,
        "factor_info": {
            "name": name,
            "expr": "Mean($close, 5)",
            "category": "自动挖掘-momentum_price",
            "label_horizon": 5,
            "mining_meta": {
                "fingerprint": fp,
                "engine": "random",
                "family_inferred": "momentum_price",
                "panel_version": "p1",
                "label_version": "LABEL_5D",
                "experiment_identity": fast_identity.to_dict(),
            },
        },
        "result": {
            "ic_stats": {
                "ic_mean": 0.03,
                "icir": 1.1,
                "icir_nw": 0.8,
                "win_rate": 0.61,
                "ic_series": daily_ic,
            },
            "experiment_id": deep_identity.experiment_id,
            "experiment_identity": deep_identity.to_dict(),
        },
        "experiment_id": deep_identity.experiment_id,
        "experiment_identity": deep_identity.to_dict(),
    }

    monkeypatch.setattr("qlworks.mining.ledger.Ledger", lambda *a, **k: led)

    class _NoopStore:
        def __init__(self, *a, **k):
            pass

        def inject_warehouse_meta(self, *a, **k):
            return None

    monkeypatch.setattr("qlworks.evaluation.factor_store.FactorStore", _NoopStore)
    mod._sync_mining_ledger([record], "computed")

    history = {item["experiment_id"]: item for item in led.list_evaluations(fp)}
    assert deep_identity.experiment_id in history
    entry = history[deep_identity.experiment_id]
    assert entry["family"] == "momentum_price"
    assert entry["horizon"] == 5
    assert entry["ic_weekly"] is not None and len(entry["ic_weekly"]) > 0
    assert entry["metrics"]["icir"] == pytest.approx(1.1)
    assert entry["metrics"]["icir_nw"] == pytest.approx(0.8)
    assert entry["identity"]["universe_version"] == "main_board_sample_v1"
    assert entry["identity"]["searcher"] == "random"
    assert entry["identity"]["trial_kind"] == "deep_eval"

    summary = led.multiplicity_summary(
        family="momentum_price", horizon=5, panel_version="p1"
    )
    assert summary["n_trials"] == 1
    assert summary["n_evaluation_only"] == 1
    assert summary["n_raw"] == 2
    assert summary["n_series"] == 2
    assert entry.get("weekly_ic_version")
    assert entry["metrics"].get("weekly_ic_counts")
    assert entry["metrics"].get("weekly_ic_boundary_week_rule")


def test_factor_screen_admission_identity_helper_preserves_provenance():
    """准入复用历史深评时须保留 universe/searcher 并标记重评身份。"""
    mod = _load_script("blocker_factor_screen_identity", "scripts/training/factor_screen.py")
    factor_info = {
        "name": "M_CHAIN",
        "expr": "Mean($close, 5)",
        "category": "momentum_price",
        "label_horizon": 5,
        "mining_meta": {
            "fingerprint": "fp_chain",
            "engine": "random",
            "panel_version": "p1",
            "label_version": "LABEL_5D",
            "experiment_identity": {
                "universe_version": "main_board_sample_v1",
                "searcher": "random",
                "trial_kind": "auto",
            },
        },
    }
    identity_id, payload = mod._build_admission_experiment_identity(
        factor_info,
        horizon=5,
        window={"corr_start": "2020-01-01", "corr_end": "2022-12-31"},
        pool="main_board",
        identity_manifest={"data_snapshot_id": "snap_1"},
        source_sig="src_1",
    )
    assert identity_id
    assert payload["universe_version"] == "main_board_sample_v1"
    assert payload["searcher"] == "random"
    assert payload["trial_kind"] == "admission_revaluation"
    assert payload["engine"] == "factor_screen"
    assert payload["panel_version"] == "p1"
    assert payload["label_version"] == "LABEL_5D"


def test_simulate_long_only_aligns_score_t_with_forward_return():
    """score_t 对应的 forward ret_t 必须计入当期，不得先计收益后调仓漏掉首期。"""
    from qlworks.evaluation.ashare_portfolio import (
        evaluate_topk_portfolio,
        simulate_long_only,
    )
    from qlworks.pipeline_config import TransactionCostModel

    dt = pd.Timestamp("2020-01-02")
    panel = pd.DataFrame([
        {
            "datetime": dt, "instrument": "A", "score": 1.0, "ret": 0.10,
            "industry": "X", "amount": 1e9, "volume": 1e7,
            "suspended": False, "limit_up": False, "limit_down": False,
        },
        {
            "datetime": dt, "instrument": "B", "score": 0.0, "ret": -0.10,
            "industry": "Y", "amount": 1e9, "volume": 1e7,
            "suspended": False, "limit_up": False, "limit_down": False,
        },
    ]).set_index(["datetime", "instrument"])
    benchmark = pd.Series(0.0, index=[dt])
    sim = simulate_long_only(
        panel,
        benchmark,
        top_k=1,
        max_position_weight=1.0,
        max_industry_weight=1.0,
        rebalance_days=1,
        cost_bps=0.0,
    )
    pred = panel["score"].copy()
    topk = evaluate_topk_portfolio(
        pred,
        panel["ret"],
        top_k=1,
        cost_model=TransactionCostModel.from_round_trip_cost_bps(0.0),
    )
    assert sim["net_return"] == pytest.approx(0.10)
    assert topk["net_return_cumulative"] == pytest.approx(0.10)


def test_simulate_long_only_unfilled_slot_counts_once_and_tracks_deferral():
    """单个未成交槽位不得因两处计数变成 2；持有递延单列。"""
    from qlworks.evaluation.ashare_portfolio import simulate_long_only

    dates = pd.to_datetime(["2020-01-02", "2020-01-03"])
    rows = [
        {
            "datetime": dates[0], "instrument": "A", "score": 1.0, "ret": 0.0,
            "industry": "X", "amount": 1e9, "volume": 1e7,
            "suspended": False, "limit_up": False, "limit_down": False,
        },
        {
            "datetime": dates[0], "instrument": "B", "score": 0.0, "ret": 0.0,
            "industry": "Y", "amount": 1e9, "volume": 1e7,
            "suspended": False, "limit_up": False, "limit_down": False,
        },
        {
            "datetime": dates[1], "instrument": "A", "score": 0.0, "ret": 0.0,
            "industry": "X", "amount": 1e9, "volume": 1e7,
            "suspended": False, "limit_up": False, "limit_down": True,
        },
        {
            "datetime": dates[1], "instrument": "B", "score": 1.0, "ret": 0.0,
            "industry": "Y", "amount": 1e9, "volume": 1e7,
            "suspended": False, "limit_up": False, "limit_down": False,
        },
    ]
    panel = pd.DataFrame(rows).set_index(["datetime", "instrument"]).sort_index()
    benchmark = pd.Series(0.0, index=dates)
    result = simulate_long_only(
        panel,
        benchmark,
        top_k=1,
        max_position_weight=1.0,
        max_industry_weight=1.0,
        rebalance_days=1,
        cost_bps=25.0,
    )
    assert result["unfilled_orders"] == 1
    assert result["deferred_holding_days"] == 1
    assert result["final_holdings"] == ["A"]
    assert result["total_cost_rate"] == pytest.approx(0.00125)


def test_simulate_long_only_exact_turnover_cost_and_nav():
    """逐日换仓的换手、成本与复利净值须精确可复核。"""
    from qlworks.evaluation.ashare_portfolio import simulate_long_only

    dates = pd.to_datetime(["2020-01-02", "2020-01-03"])
    rows = []
    for di, dt in enumerate(dates):
        for stock, site in (("A", 0), ("B", 1)):
            rows.append({
                "datetime": dt,
                "instrument": stock,
                "score": 1.0 if site == di else 0.0,
                "ret": 0.0,
                "industry": stock,
                "amount": 1e9,
                "volume": 1e7,
                "suspended": False,
                "limit_up": False,
                "limit_down": False,
            })
    panel = pd.DataFrame(rows).set_index(["datetime", "instrument"]).sort_index()
    benchmark = pd.Series(0.0, index=dates)
    result = simulate_long_only(
        panel,
        benchmark,
        top_k=1,
        max_position_weight=1.0,
        max_industry_weight=1.0,
        rebalance_days=1,
        cost_bps=25.0,
    )
    assert result["total_cost_rate"] == pytest.approx(0.00125 + 0.0025)
    assert result["turnover"] == pytest.approx((0.5 + 1.0) / 2.0)
    assert result["net_return"] == pytest.approx((1 - 0.00125) * (1 - 0.0025) - 1)
    assert result["final_holdings"] == ["B"]


def _healthy_forward_data(*, all_nan_peers: bool = False, all_nan_market: bool = False):
    from qlworks.evaluation.forward_monitor import ForwardMonitorData

    rng = np.random.default_rng(321)
    dates = pd.bdate_range("2023-01-02", periods=60)
    stocks = [f"S{i:02d}" for i in range(16)]
    idx = pd.MultiIndex.from_product([dates, stocks], names=["datetime", "instrument"])
    alpha = np.tile(np.linspace(-1.0, 1.0, len(stocks)), len(dates))
    factor = pd.Series(alpha + rng.normal(0, 0.1, len(idx)), index=idx, name="factor")
    label = pd.Series(alpha + rng.normal(0, 0.2, len(idx)), index=idx, name="label")
    returns = pd.Series(label.to_numpy() * 0.01, index=idx, name="ret")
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
    if all_nan_peers:
        peers = pd.DataFrame(
            {"peer_a": np.nan, "peer_b": np.nan}, index=idx
        )
    else:
        peers = pd.DataFrame(
            {
                "peer_a": alpha + rng.normal(0, 0.15, len(idx)),
                "peer_b": -alpha + rng.normal(0, 0.15, len(idx)),
            },
            index=idx,
        )
    market = (
        pd.Series(np.nan, index=dates, name="mkt")
        if all_nan_market
        else pd.Series(rng.normal(0.0, 0.01, len(dates)), index=dates, name="mkt")
    )
    return ForwardMonitorData(
        factor=factor,
        label=label,
        returns=returns,
        holdings=holdings,
        executions=executions,
        peer_factors=peers,
        market_return=market,
    )


def test_forward_monitor_all_nan_peers_returns_missing_evidence_not_safe():
    """peer 全 NaN 时不得返回 crowding=0 并判定安全，必须标缺失证据。"""
    from qlworks.evaluation.forward_monitor import ForwardMonitorSpec, run_forward_monitor

    spec = ForwardMonitorSpec(
        factor_name="F_HEALTHY",
        expected_direction=1,
        training_end="2022-12-31",
        rolling_window=20,
        min_new_periods=10,
    )
    report = run_forward_monitor(
        _healthy_forward_data(all_nan_peers=True),
        spec,
        last_processed_date="2023-01-01",
    )
    assert report["status"] != "ok"
    assert report["metrics"]["crowding"] is None
    assert report["metrics"]["conditional_correlation"]["unconditional_corr"] is None
    assert report["suggested_action"] != "hold"
    assert any("crowding" in str(x) for x in report.get("missing_evidence", []))


def test_forward_monitor_missing_market_stress_marks_partial_evidence():
    """市场收益缺失时拥挤可报，但压力条件相关必须显式缺失且不判 hold。"""
    from qlworks.evaluation.forward_monitor import ForwardMonitorSpec, run_forward_monitor

    spec = ForwardMonitorSpec(
        factor_name="F_HEALTHY",
        expected_direction=1,
        training_end="2022-12-31",
        rolling_window=20,
        min_new_periods=10,
    )
    report = run_forward_monitor(
        _healthy_forward_data(all_nan_market=True),
        spec,
        last_processed_date="2023-01-01",
    )
    assert report["metrics"]["crowding"] is not None
    assert report["metrics"]["conditional_correlation"]["stress_conditional_corr"] is None
    assert report["status"] != "ok"
    assert report["suggested_action"] != "hold"
    assert any("conditional" in str(x) for x in report.get("missing_evidence", []))


def _make_junction(link: Path, target: Path) -> None:
    """创建临时 NTFS junction；失败时回退 symlink。"""
    if os.name == "nt":
        result = subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(link), str(target)],
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode != 0:
            pytest.skip(f"无法创建 junction: {result.stderr}")
    else:
        os.symlink(target, link, target_is_directory=True)


def test_cli_output_guards_reject_credentials_vcs_production_and_junction(tmp_path, monkeypatch):
    """两条 CLI 默认只允许临时/研究输出目录，并解析 junction 后拒绝生产路径。"""
    ab = _load_script("blocker_fair_ab_cli", "scripts/mining/run_fair_ab.py")
    rp = _load_script(
        "blocker_offline_report_cli", "scripts/evaluation/offline_research_report.py"
    )
    forbidden = [
        ROOT / ".env",
        ROOT / ".mcp.json",
        ROOT / ".git" / "config",
        ROOT / "factor_data",
        ROOT / "factor_data" / "other" / "report.json",
        ROOT / "factor_data" / "registry" / "report.json",
        ROOT / "factor_data" / "warehouse" / "x" / "report.json",
        ROOT / "factor_data" / "factor_library" / "x.yaml",
        ROOT / "qlib_data" / "report.json",
        ROOT / "not_an_output_dir" / "report.json",
    ]
    for module in (ab, rp):
        for path in forbidden:
            assert module._output_allowed(path) is False, f"{module.__name__}: {path}"
        assert module._output_allowed(tmp_path / "new_parent" / "report.json") is True
        assert module._output_allowed(ROOT / "outputs" / "offline_report.json") is True

    junction = tmp_path / "factor_link"
    _make_junction(junction, ROOT / "factor_data")
    for module in (ab, rp):
        assert module._output_allowed(junction / "nested" / "report.json") is False

    # 只验证拒绝，不实际执行写入：writer 被替换为失败哨兵。
    def _must_not_write(*_args, **_kwargs):
        raise AssertionError("受保护路径不应触发写入")

    monkeypatch.setattr(ab, "_write_json", _must_not_write)
    monkeypatch.setattr(rp, "_atomic_write_json", _must_not_write)
    rc = ab.main(["--demo", "--output", str(ROOT / "not_an_output_dir" / "x.json")])
    assert rc == 2
    rc2 = rp.main(["--demo", "--output", str(junction / "nested" / "x.json")])
    assert rc2 == 2
    assert not (junction / "nested" / "x.json").exists()


def test_shadow_reproducibility_is_verified_not_hardcoded():
    """非确定性模型下 shadow 不得无条件声明 reproducible=True。"""
    from qlworks.evaluation.shadow import run_shadow_comparison
    from qlworks.models.ablation import FrozenAblationSpec

    rng = np.random.default_rng(5)
    dates = pd.bdate_range("2020-01-02", periods=60)
    instruments = [f"S{i:02d}" for i in range(12)]
    idx = pd.MultiIndex.from_product(
        [dates, instruments], names=["datetime", "instrument"]
    )
    panel = pd.DataFrame({
        "f0": rng.normal(size=len(idx)),
        "f1": rng.normal(size=len(idx)),
        "candidate": rng.normal(size=len(idx)),
    }, index=idx)
    label = pd.Series(
        panel["f0"].to_numpy() * 0.02 + panel["f1"].to_numpy() * 0.01,
        index=idx,
    )
    counter = {"n": 0}

    class _NonDeterministic:
        def __init__(self, cfg, seed):
            self.seed = seed

        def fit(self, x, y):
            return self

        def predict(self, x):
            counter["n"] += 1
            x_arr = np.asarray(x)
            noise = np.random.default_rng(counter["n"]).normal(0.0, 10.0, len(x_arr))
            return x_arr[:, 0] + noise

    spec = FrozenAblationSpec(
        train_end=str(dates[14].date()),
        valid_end=str(dates[29].date()),
        oos_start=str(dates[32].date()),
        oos_end=str(dates[54].date()),
        seeds=(7,),
        top_k=3,
    )
    report = run_shadow_comparison(
        panel=panel,
        label=label,
        champion_features=["f0", "f1"],
        challenger_features=["f0", "f1", "candidate"],
        spec=spec,
        model_config={},
        model_factory=_NonDeterministic,
    )
    assert report["reproducibility_verified"] is True
    assert report["reproducible"] is False
    assert report["auto_promote_allowed"] is False
    assert report["evidence_status"] == "offline_shadow_not_reproducible"


@pytest.mark.parametrize("missing", ["holdings_weight", "returns"])
def test_forward_monitor_all_nan_core_evidence_fails_closed(missing):
    """全 NaN 持仓权重或收益属于缺失证据，不得返回 ok/hold 或零贡献。"""
    from qlworks.evaluation.forward_monitor import ForwardMonitorSpec, run_forward_monitor

    spec = ForwardMonitorSpec(
        factor_name="F_HEALTHY",
        expected_direction=1,
        training_end="2022-12-31",
        rolling_window=20,
        min_new_periods=10,
    )
    data = _healthy_forward_data()
    if missing == "holdings_weight":
        holdings = data.holdings.copy()
        holdings["weight"] = np.nan
        data = replace(data, holdings=holdings)
    else:
        returns = data.returns.copy()
        returns[:] = np.nan
        data = replace(data, returns=returns)

    report = run_forward_monitor(
        data, spec, last_processed_date="2023-01-01"
    )
    assert report["status"] in {"insufficient_data", "error"}
    assert report["suggested_action"] in {"freeze", "review"}
    assert report["retirement_suggestion"] is False
    assert report["auto_retire_allowed"] is False
    evidence_text = " ".join(str(x) for x in report.get("missing_evidence", []))
    assert missing.split("_")[0] in evidence_text
    contribution = report["metrics"]["holding_contribution"]
    assert contribution.get("status") != "ok"
    assert contribution.get("total") is None
    if missing == "holdings_weight":
        assert report["metrics"]["turnover"] is None


@pytest.mark.parametrize(
    "missing", ["factor_label", "execution_prices"]
)
def test_forward_monitor_missing_factor_label_or_executions_returns_error_not_hold(missing):
    """核心输入无有效观测时必须显式缺测/错误并冻结复核。"""
    from qlworks.evaluation.forward_monitor import ForwardMonitorSpec, run_forward_monitor

    spec = ForwardMonitorSpec(
        factor_name="F_HEALTHY",
        expected_direction=1,
        training_end="2022-12-31",
        rolling_window=20,
        min_new_periods=10,
    )
    data = _healthy_forward_data()
    if missing == "factor_label":
        factor = data.factor.copy()
        factor[:] = np.nan
        label = data.label.copy()
        label[:] = np.nan
        data = replace(data, factor=factor, label=label)
    else:
        executions = data.executions.copy()
        executions["arrival_price"] = np.nan
        executions["fill_price"] = np.nan
        data = replace(data, executions=executions)

    report = run_forward_monitor(
        data, spec, last_processed_date="2023-01-01"
    )
    assert report["status"] in {"insufficient_data", "error"}
    assert report["suggested_action"] in {"freeze", "review"}
    assert report["retirement_suggestion"] is False
    assert report["auto_retire_allowed"] is False
    assert report.get("missing_evidence")
    if missing == "execution_prices":
        assert report["metrics"]["slippage_bps"] is None


def _ablation_forward_panel(periods: int = 80, n_stocks: int = 12):
    """构造足以覆盖 5 日 forward label 的确定性消融面板。"""
    rng = np.random.default_rng(2026)
    dates = pd.bdate_range("2020-01-02", periods=periods)
    instruments = [f"S{i:02d}" for i in range(n_stocks)]
    idx = pd.MultiIndex.from_product(
        [dates, instruments], names=["datetime", "instrument"]
    )
    f0 = rng.normal(size=len(idx))
    f1 = rng.normal(size=len(idx))
    candidate = rng.normal(size=len(idx))
    label = (
        0.02 * f0 + 0.01 * f1 + 0.005 * candidate
        + rng.normal(0.0, 0.02, len(idx))
    )
    panel = pd.DataFrame(
        {"f0": f0, "f1": f1, "candidate": candidate}, index=idx
    )
    return panel, pd.Series(label, index=idx, name="ret"), dates


def test_frozen_ablation_purges_5d_forward_label_overlap_and_embargo():
    """按实际 5 日标签结束时间 purge，并保留足够 embargo 间隔与审计元数据。"""
    from qlworks.models.ablation import FrozenAblationSpec, run_frozen_ablation

    panel, label, dates = _ablation_forward_panel()
    spec = FrozenAblationSpec(
        train_end=str(dates[19].date()),
        valid_end=str(dates[39].date()),
        oos_start=str(dates[44].date()),
        oos_end=str(dates[69].date()),
        seeds=(7,),
        top_k=3,
        label_horizon=5,
        embargo_days=2,
    )
    result = run_frozen_ablation(
        panel=panel,
        label=label,
        original_features=["f0", "f1"],
        candidate_features=["candidate"],
        spec=spec,
    )
    isolation = result["label_isolation"]
    assert isolation["label_horizon"] == 5
    assert isolation["embargo_days"] == 2
    assert isolation["no_label_overlap"] is True
    assert isolation["train_valid_no_overlap"] is True
    assert isolation["estimation_oos_no_overlap"] is True
    assert isolation["purged_train_rows"] > 0
    assert isolation["purged_valid_rows"] > 0
    assert isolation["train_valid_embargo_gap_days"] >= 2
    assert isolation["estimation_oos_embargo_gap_days"] >= 2
    assert pd.Timestamp(isolation["max_estimation_label_end"]) < pd.Timestamp(
        isolation["oos_label_window"]["start"]
    )
    assert pd.Timestamp(isolation["oos_label_window"]["end"]) <= dates[-1]


def test_frozen_ablation_defaults_to_5d_label_isolation():
    """默认冻结口径也要执行 5 日 forward label purge，不得只按特征日期硬切。"""
    from qlworks.models.ablation import FrozenAblationSpec, run_frozen_ablation

    panel, label, dates = _ablation_forward_panel()
    spec = FrozenAblationSpec(
        train_end=str(dates[19].date()),
        valid_end=str(dates[39].date()),
        oos_start=str(dates[44].date()),
        oos_end=str(dates[69].date()),
        seeds=(7,),
        top_k=3,
    )
    result = run_frozen_ablation(
        panel=panel,
        label=label,
        original_features=["f0", "f1"],
        candidate_features=["candidate"],
        spec=spec,
    )
    isolation = result["label_isolation"]
    assert isolation["label_horizon"] == 5
    assert isolation["no_label_overlap"] is True
    assert isolation["purged_train_rows"] > 0
    assert isolation["purged_valid_rows"] > 0


def test_frozen_ablation_fails_closed_when_purge_leaves_empty_split():
    """purge 后切分为空或 horizon/embargo 非法时必须 fail-closed。"""
    from qlworks.models.ablation import FrozenAblationSpec, run_frozen_ablation

    panel, label, dates = _ablation_forward_panel(periods=40, n_stocks=8)
    with pytest.raises(ValueError):
        FrozenAblationSpec(
            train_end=str(dates[19].date()),
            valid_end=str(dates[29].date()),
            oos_start=str(dates[32].date()),
            oos_end=str(dates[38].date()),
            label_horizon=0,
        )
    with pytest.raises(ValueError):
        FrozenAblationSpec(
            train_end=str(dates[19].date()),
            valid_end=str(dates[29].date()),
            oos_start=str(dates[32].date()),
            oos_end=str(dates[38].date()),
            embargo_days=-1,
        )

    spec = FrozenAblationSpec(
        train_end=str(dates[4].date()),
        valid_end=str(dates[8].date()),
        oos_start=str(dates[10].date()),
        oos_end=str(dates[38].date()),
        label_horizon=5,
        embargo_days=0,
    )
    with pytest.raises(ValueError, match="训练"):
        run_frozen_ablation(
            panel=panel,
            label=label,
            original_features=["f0", "f1"],
            candidate_features=["candidate"],
            spec=spec,
        )
