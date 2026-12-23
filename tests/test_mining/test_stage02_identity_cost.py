"""阶段 2 成本模型统一与实验身份回归测试。

全部使用合成数据与临时目录，不依赖真实行情或 Qlib 数据文件。
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))


def test_transaction_cost_model_is_single_source_for_deep_eval():
    """默认成本应为单腿往返 25bp，多空两腿按 2×换手×25bp 扣费。"""
    from qlworks.evaluation.config import EvalConfig
    from qlworks.pipeline_config import (
        COST_MODEL_VERSION,
        DEFAULT_COST_MODEL,
        ELIGIBILITY_VERSION,
        TransactionCostModel,
    )

    assert DEFAULT_COST_MODEL.round_trip_per_leg_bps == pytest.approx(25.0)
    assert DEFAULT_COST_MODEL.long_short_cost_rate(1.0) == pytest.approx(0.005)
    assert DEFAULT_COST_MODEL.long_short_cost_rate(0.25) == pytest.approx(0.00125)
    assert EvalConfig().transaction_cost_model() == DEFAULT_COST_MODEL
    assert TransactionCostModel.from_leg_round_trip_bps(50.0).long_short_cost_rate(
        1.0
    ) == pytest.approx(0.01)
    assert TransactionCostModel().version() == COST_MODEL_VERSION
    assert len(ELIGIBILITY_VERSION) == 12
    with pytest.raises(ValueError):
        TransactionCostModel(entry_bps=-1.0)


def _turnover_qdf() -> pd.DataFrame:
    """构造两期分层结果：首期满换手，第二期仅空头换出一只。"""
    return pd.DataFrame([
        {
            "datetime": pd.Timestamp("2020-01-02"),
            "quantile": 0,
            "mean": 0.00,
            "instruments": ["C", "D"],
        },
        {
            "datetime": pd.Timestamp("2020-01-02"),
            "quantile": 1,
            "mean": 0.02,
            "instruments": ["A", "B"],
        },
        {
            "datetime": pd.Timestamp("2020-01-03"),
            "quantile": 0,
            "mean": 0.01,
            "instruments": ["C", "E"],
        },
        {
            "datetime": pd.Timestamp("2020-01-03"),
            "quantile": 1,
            "mean": 0.04,
            "instruments": ["A", "B"],
        },
    ])


def test_long_short_returns_uses_actual_turnover_and_keeps_legacy_cost():
    """深评多空收益应按真实换手扣费，同时保留旧 cost 参数兼容行为。"""
    from qlworks.evaluation.group_analysis import long_short_returns
    from qlworks.pipeline_config import DEFAULT_COST_MODEL

    qdf = _turnover_qdf()
    net = long_short_returns(qdf, 1, 0, cost_model=DEFAULT_COST_MODEL)
    assert net.loc[pd.Timestamp("2020-01-02"), "turnover"] == pytest.approx(1.0)
    assert net.loc[pd.Timestamp("2020-01-03"), "turnover"] == pytest.approx(0.25)
    assert net.loc[pd.Timestamp("2020-01-02"), "cost"] == pytest.approx(0.005)
    assert net.loc[pd.Timestamp("2020-01-03"), "cost"] == pytest.approx(0.00125)
    assert net.loc[pd.Timestamp("2020-01-02"), "ls_return"] == pytest.approx(0.015)
    assert net.loc[pd.Timestamp("2020-01-03"), "ls_return"] == pytest.approx(0.02875)

    legacy = long_short_returns(qdf, 1, 0, cost=0.0025)
    assert legacy.loc[pd.Timestamp("2020-01-02"), "ls_return"] == pytest.approx(0.015)
    assert legacy.loc[pd.Timestamp("2020-01-03"), "ls_return"] == pytest.approx(0.025)
    assert "turnover" not in legacy.columns


def test_holding_period_returns_uses_unified_cost_model():
    """多期持有收益应与 long_short_returns 共用换手成本模型。"""
    from qlworks.evaluation.group_analysis import calc_holding_period_returns
    from qlworks.pipeline_config import DEFAULT_COST_MODEL

    dates = pd.to_datetime(["2020-01-02", "2020-01-03"])
    rows = []
    for dt in dates:
        for i, (factor, label) in enumerate(
            [(1.0, 0.01), (2.0, 0.02), (3.0, 0.03), (4.0, 0.04)]
        ):
            rows.append({
                "datetime": dt,
                "instrument": f"S{i}",
                "factor": factor,
                "label": label,
            })
    out = calc_holding_period_returns(
        pd.DataFrame(rows),
        "factor",
        "label",
        quantiles=2,
        horizons=[1],
        cost_model=DEFAULT_COST_MODEL,
    )
    assert len(out) == 1
    row = out.iloc[0]
    assert row["turnover"] == pytest.approx(0.5)
    assert row["cost_rate"] == pytest.approx(0.0025)
    assert row["ls_return"] == pytest.approx(0.0175)


def test_experiment_identity_changes_with_evaluation_context():
    """任一环境字段变化都应产生新的 experiment_id，且可由字典重算。"""
    from qlworks.experiment_identity import (
        build_experiment_identity,
        experiment_id_from_identity,
        expression_fingerprint,
    )
    from qlworks.mining import grammar as G

    base = build_experiment_identity(
        "fp_001",
        grammar_version="g1",
        research_protocol_version="p1",
        data_snapshot_id="data1",
        qlib_source_sig="qlib1",
        panel_version="panel1",
        label_version="LABEL_5D",
        cost_model_version="cost1",
        eligibility_version="elig1",
        engine="template",
        window_start="2010-01-01",
        window_end="2022-12-31",
        horizon=5,
    )
    assert build_experiment_identity(
        "fp_001",
        grammar_version="g1",
        research_protocol_version="p1",
        data_snapshot_id="data1",
        qlib_source_sig="qlib1",
        panel_version="panel1",
        label_version="LABEL_5D",
        cost_model_version="cost1",
        eligibility_version="elig1",
        engine="template",
        window_start="2010-01-01",
        window_end="2022-12-31",
        horizon=5,
    ).experiment_id == base.experiment_id
    assert experiment_id_from_identity(base.to_dict()) == base.experiment_id

    changes = {
        "expression_fingerprint": "fp_002",
        "grammar_version": "g2",
        "research_protocol_version": "p2",
        "data_snapshot_id": "data2",
        "qlib_source_sig": "qlib2",
        "panel_version": "panel2",
        "label_version": "LABEL_20D",
        "cost_model_version": "cost2",
        "eligibility_version": "elig2",
        "engine": "random",
        "window_start": "2011-01-01",
        "window_end": "2021-12-31",
        "horizon": 20,
    }
    for key, value in changes.items():
        payload = base.to_dict()
        payload[key] = value
        assert experiment_id_from_identity(payload) != base.experiment_id, key
    assert expression_fingerprint("Mean($close, 5)") == G.fingerprint(
        G.parse("Mean($close, 5)")
    )


def test_ledger_keeps_history_per_experiment_id_and_filters_context(tmp_path):
    """同一表达式在不同成本/版本下应保留两条评估历史，并可按上下文过滤。"""
    from qlworks.experiment_identity import build_experiment_identity
    from qlworks.mining.ledger import Ledger, TrialRecord

    fp = "fp_same_expression"
    identity1 = build_experiment_identity(
        fp, grammar_version="g1", cost_model_version="c1",
        panel_version="p1", label_version="LABEL_5D", horizon=5,
    )
    identity2 = build_experiment_identity(
        fp, grammar_version="g1", cost_model_version="c2",
        panel_version="p1", label_version="LABEL_5D", horizon=5,
    )
    led = Ledger(str(tmp_path / "trials.db"))
    rec1 = TrialRecord(
        fingerprint=fp, expr_qlib="Mean($close, 5)", panel_version="p1",
        label_version="LABEL_5D", horizon=5, verdict="deferred",
        ic_mean=0.01, icir=0.2, experiment_id=identity1.experiment_id,
        experiment_identity=identity1.to_dict(),
    )
    rec2 = TrialRecord(
        fingerprint=fp, expr_qlib="Mean($close, 5)", panel_version="p1",
        label_version="LABEL_5D", horizon=5, verdict="fast_reject",
        ic_mean=0.02, icir=0.3, experiment_id=identity2.experiment_id,
        experiment_identity=identity2.to_dict(),
    )
    assert led.record(rec1) is True
    assert led.record(rec2) is False
    history = led.list_evaluations(fp)
    assert {item["experiment_id"] for item in history} == {
        identity1.experiment_id, identity2.experiment_id
    }
    assert len(history) == 2

    assert led.fingerprints_by_context(
        panel_version="p1", grammar_version="g1", cost_model_version="c1"
    ) == {fp}
    assert led.fingerprints_by_context(
        panel_version="p1", grammar_version="g1", cost_model_version="c2"
    ) == {fp}
    assert led.fingerprints_by_context(
        panel_version="p1", grammar_version="g1", cost_model_version="c3"
    ) == set()

    led.refresh(rec2)
    assert led.seen(fp)["experiment_id"] == identity2.experiment_id
    led.mark_verdict(fp, "admit")
    history = {item["experiment_id"]: item for item in led.list_evaluations(fp)}
    assert history[identity2.experiment_id]["verdict"] == "admit"
    assert history[identity1.experiment_id]["verdict"] == "deferred"

    deep_identity = build_experiment_identity(
        fp, grammar_version="g1", cost_model_version="c2",
        panel_version="p1", label_version="LABEL_5D", horizon=5,
        engine="factor_screen", window_start="2019-01-01",
        window_end="2022-12-31",
    )
    led.record_evaluation(
        fp, deep_identity.experiment_id, deep_identity.to_dict(),
        verdict="admit", metrics={"ic_mean": 0.03},
    )
    history = {item["experiment_id"]: item for item in led.list_evaluations(fp)}
    assert len(history) == 3
    assert history[deep_identity.experiment_id]["metrics"]["ic_mean"] == 0.03
    led.close()


def test_bridge_candidate_pool_and_catalog_persist_experiment_identity(tmp_path):
    """实验身份应贯通挖掘条目、候选池和资产目录版本快照。"""
    from qlworks.asset_catalog import FactorAssetCatalog
    from qlworks.evaluation.factor_stats import admit_entry
    from qlworks.experiment_identity import build_experiment_identity
    from qlworks.mining import bridge, grammar as G

    node = G.parse("Mean($close, 5)")
    fp = G.fingerprint(node)
    identity1 = build_experiment_identity(
        fp, cost_model_version="c1", panel_version="p1",
        label_version="LABEL_5D", horizon=5,
    )
    identity2 = build_experiment_identity(
        fp, cost_model_version="c2", panel_version="p1",
        label_version="LABEL_5D", horizon=5,
    )
    entry = bridge.build_entries(
        [{
            "fingerprint": fp, "node": node, "ic": 0.02, "icir": 0.8,
            "horizon": 5, "panel_version": "p1", "label_version": "LABEL_5D",
            "experiment_id": identity1.experiment_id,
            "experiment_identity": identity1.to_dict(),
        }],
        family="momentum_price", engine="test",
    )[0]
    assert entry["mining_meta"]["experiment_id"] == identity1.experiment_id
    assert entry["mining_meta"]["experiment_identity"] == identity1.to_dict()

    admitted = admit_entry(
        "M_STAGE02",
        {"category": "quality", "logic": {"expected_direction": "positive"}},
        {},
        "satellite",
        0.02,
        0.8,
        experiment_id=identity1.experiment_id,
        experiment_identity=identity1.to_dict(),
    )
    assert admitted is not None
    assert admitted["experiment_id"] == identity1.experiment_id
    assert admitted["experiment_identity"] == identity1.to_dict()

    with FactorAssetCatalog(root=tmp_path) as catalog:
        pool = {
            "_meta": {"version": "2.0", "set_version": "v1"},
            "factors": [admitted], "watchlist": [], "rejected": [], "retired": [],
        }
        catalog.sync_candidate_pool(pool, change_reason="first")
        first = catalog.get_asset("M_STAGE02")
        assert first["current_version"] == 1
        assert first["experiment_id"] == identity1.experiment_id

        changed = dict(admitted)
        changed["experiment_id"] = identity2.experiment_id
        changed["experiment_identity"] = identity2.to_dict()
        pool["factors"] = [changed]
        catalog.sync_candidate_pool(pool, change_reason="identity_changed")
        second = catalog.get_asset("M_STAGE02")
        assert second["current_version"] == 2
        assert second["experiment_id"] == identity2.experiment_id
        lineage = catalog.get_lineage("M_STAGE02")
        assert lineage["versions"][-1]["change_reason"] == "identity_changed"


def test_runtime_manifest_exposes_identity_versions():
    """运行清单应记录语法、成本、资格与 Qlib 数据签名。"""
    from qlworks.mining.grammar import GRAMMAR_VERSION
    from qlworks.pipeline_config import COST_MODEL_VERSION, ELIGIBILITY_VERSION
    from qlworks.runtime_manifest import collect_runtime_manifest

    manifest = collect_runtime_manifest("2025-12-31")
    assert manifest["grammar_version"] == GRAMMAR_VERSION
    assert manifest["cost_model_version"] == COST_MODEL_VERSION
    assert manifest["eligibility_version"] == ELIGIBILITY_VERSION
    assert manifest["qlib_source_sig"]
