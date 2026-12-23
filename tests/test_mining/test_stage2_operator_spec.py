"""阶段 2：OperatorSpec、字段规格、后端金样与邻域稳定性测试。"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


def _price_panel() -> dict[str, pd.DataFrame]:
    """含缺失、短窗与极端值的确定性宽表面板。"""
    dates = pd.bdate_range("2020-01-02", periods=8)
    stocks = ["A", "B", "C"]
    close = pd.DataFrame(
        {
            "A": [10.0, 10.5, np.nan, 11.2, 11.5, 12.0, 12.3, 12.8],
            "B": [20.0, 19.5, 19.0, 20.5, 20.0, 21.0, np.nan, 21.5],
            "C": [1e12, 1e12 + 50.0, 1e12 - 25.0, 1e12 + 80.0, np.nan, 1e12 + 10.0, 1e12, 1e12 + 30.0],
        },
        index=dates,
    )
    return {"$close": close}


def test_all_registered_grammar_operators_have_single_spec_source():
    """grammar 暴露的算子必须全部来自 OperatorSpec 注册表。"""
    from qlworks.mining import grammar as G
    from qlworks.mining.operator_spec import get_operator_spec

    groups = (
        G.TS_WINDOW_OPS, G.IDX_OPS, G.TS_PAIR_OPS, G.TS_SLOPE_OPS,
        G.UNARY_OPS, G.POWER_OPS, G.ARITH_OPS, tuple(G.LOGIC_ARITY),
    )
    for group in groups:
        for op in group:
            spec = get_operator_spec(op)
            assert spec is not None, op
            assert spec.arity > 0
            assert spec.arg_types
            assert spec.output_type
            assert spec.nan_policy
            assert spec.warmup
            assert spec.complexity_cost > 0


def test_field_meta_keeps_pit_contract_across_spec_boundary():
    """FieldMeta 的 source/freq/pit_lag/dim 必须完整进入规格字典。"""
    from dataclasses import replace

    from qlworks.mining import grammar as G
    from qlworks.mining.operator_spec import field_spec

    meta = replace(
        G.load_registry()["$roe"],
        source="financial_indicators",
        freq="q",
        pit_lag=1,
        dim="ratio",
    )
    spec = field_spec(meta)
    assert spec == {
        "name": "$roe",
        "source": "financial_indicators",
        "freq": "q",
        "pit_lag": 1,
        "dim": "ratio",
        "is_categorical": False,
        "available": True,
    }


def test_new_operator_needs_one_spec_not_multiple_lists():
    """新增算子只注册一次，校验、生成器、本地求值与适配器即共同识别。"""
    from qlworks.mining import expression_adapters as EA
    from qlworks.mining import generator as gen_mod
    from qlworks.mining import grammar as G
    from qlworks.mining.operator_spec import (
        OperatorSpec,
        get_operator_spec,
        register_operator,
        unregister_operator,
    )

    def _double_mean(node, panel, memo=None):
        x = G.evaluate(node.args[0], panel, memo)
        w = int(node.args[1].const)
        return x.rolling(w, min_periods=1).mean() * 2.0

    spec = OperatorSpec(
        name="TestDoubleMean",
        arity=2,
        arg_types=("series", "window"),
        output_type="series",
        window_arg=1,
        allowed_windows=(5, 10, 20),
        nan_policy="skip_missing",
        warmup="min_periods_1",
        complexity_cost=1.5,
        category="ts_window",
        generator_group="ts1",
        qlib_supported=True,
        duckdb_support="reject",
    )
    register_operator(spec, evaluator=_double_mean)
    try:
        assert get_operator_spec("TestDoubleMean") is spec
        node = G.op_node("TestDoubleMean", G.field_node("$close"), G.const_node(10))
        assert G.validate(node) == []
        assert "TestDoubleMean" in gen_mod.generator_operators("ts1")

        panel = _price_panel()
        got = G.evaluate(node, panel)
        expected = panel["$close"].rolling(10, min_periods=1).mean() * 2.0
        pd.testing.assert_frame_equal(got, expected)
        assert EA.QlibAdapter().compile(node).expression == G.to_qlib(node)
        with pytest.raises(EA.BackendUnsupportedError):
            EA.DuckDBAdapter().compile(node)
    finally:
        unregister_operator("TestDoubleMean")
    assert get_operator_spec("TestDoubleMean") is None
    assert G.validate(node)


def test_local_duckdb_and_qlib_adapter_numeric_golden():
    """支持的后端在 NaN、短窗、预热与极值上给出一致数值，季度字段显式回退。"""
    from qlworks.mining import expression_adapters as EA
    from qlworks.mining import grammar as G

    panel = _price_panel()
    local = EA.LocalAdapter()
    duck = EA.DuckDBAdapter()
    qlib = EA.QlibAdapter()
    for expr in (
        "Mean($close, 5)",
        "Std($close, 5)",
        "Ref($close, 2)",
        "Delta($close, 2)",
        "Abs($close)",
        "($close + $close) / 2",
    ):
        node = G.parse(expr)
        local_frame = local.evaluate(node, panel)
        compiled = duck.compile(node)
        assert compiled.backend == "duckdb"
        duck_frame = duck.evaluate(node, panel)
        pd.testing.assert_frame_equal(
            local_frame, duck_frame, check_exact=False, rtol=1e-6, atol=1e-4
        )
        qresult = qlib.compile(node)
        assert qresult.backend == "qlib"
        assert qresult.expression == G.to_qlib(node)
        assert G.fingerprint(G.parse(qresult.expression)) == G.fingerprint(node)

    mean_first = local.evaluate(G.parse("Mean($close, 5)"), panel)
    std_first = local.evaluate(G.parse("Std($close, 5)"), panel)
    assert mean_first.iloc[0, 0] == pytest.approx(10.0)
    assert np.isnan(std_first.iloc[0, 0])
    assert np.isfinite(std_first.iloc[1, 0])

    from dataclasses import replace

    registry = G.default_registry()
    registry["$roe"] = replace(registry["$roe"], freq="q")
    quarter_node = G.parse("Mean($roe, 20)")
    fallback = duck.compile(quarter_node, registry=registry)
    assert fallback.backend == "qlib"
    assert fallback.fallback_reason
    assert "季频" in fallback.fallback_reason


def test_neighborhood_stability_never_reselects_best_neighbor():
    """预注册邻域只报告锚点与邻域统计，不得从邻域中重新挑最优。"""
    from qlworks.mining import grammar as G
    from qlworks.mining.stability import NeighborhoodPlan, evaluate_neighborhood_stability

    rng = np.random.default_rng(17)
    dates = pd.bdate_range("2020-01-02", periods=80)
    stocks = [f"S{i:02d}" for i in range(30)]
    cross = pd.Series(np.linspace(-1.0, 1.0, len(stocks)), index=stocks)
    signal = pd.DataFrame(
        [cross.to_numpy() + rng.normal(0.0, 0.08, len(stocks)) for _ in dates],
        index=dates,
        columns=stocks,
    )
    label = pd.DataFrame(
        [0.02 * cross.to_numpy() + rng.normal(0.0, 0.005, len(stocks)) for _ in dates],
        index=dates,
        columns=stocks,
    )
    nodes = tuple(
        G.op_node("Mean", G.field_node("$signal"), G.const_node(w))
        for w in (5, 10, 20)
    )
    anchor = G.op_node("Mean", G.field_node("$signal"), G.const_node(20))
    plan = NeighborhoodPlan(
        neighborhood_id="ma_window_v1",
        direction=1,
        nodes=nodes,
        anchor=anchor,
    )
    result = evaluate_neighborhood_stability(
        {"$signal": signal}, G.to_series(label).rename("LABEL_5D"), plan
    )
    assert result["valid"] is True
    assert result["neighborhood_id"] == "ma_window_v1"
    assert result["anchor_fingerprint"] == G.fingerprint(anchor)
    assert result["selected_fingerprint"] == G.fingerprint(anchor)
    assert result["reselected"] is False
    assert result["sign_consistency_rate"] == 1.0
    assert result["median"] > 0.0
    assert result["worst"] > 0.0
    assert [m["window"] for m in result["members"]] == [5, 10, 20]
