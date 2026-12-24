"""AST 资产化、回看推断、截面算子与跨后端一致性的回归测试。

[覆盖]
    1) AST 序列化往返：指纹不变、schema 漂移与 canonical 不一致都拒绝；
    2) longest_back_rolling / back_rolling_days 的嵌套与季频规则；
    3) SafeDiv 与四个截面算子的求值语义（NaN、单成员分组、样本不足）；
    4) 后端注册中心路由：截面算子只能走原生，SafeDiv 走 DuckDB，Rank 走 Qlib；
    5) AST→SQL 结构化编译与原生后端逐点对拍（translate 子集）；
    6) 生成器的量纲导向采样与截面算子开关；
    7) 落地桥与账本把 AST、回看与执行引擎一起落盘。

[为什么必须存在]
    快筛走原生引擎、深评走 DuckDB/Qlib；三者语义一旦分叉，快筛通过的因子
    在深评会得到另一个 IC，且极难定位。这些用例把"同一表达式同一结果"钉死。
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

# ───────────────────────────── 辅助 ─────────────────────────────


def _panel(seed: int = 3, t: int = 30, n: int = 6, nan_rate: float = 0.04) -> dict:
    """构造含缺失的确定性面板（价格/成交量/行业编码）。"""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2021-01-04", periods=t)
    cols = [f"S{i}" for i in range(n)]
    close = rng.normal(20.0, 3.0, size=(t, n))
    close[rng.random(close.shape) < nan_rate] = np.nan
    volume = rng.uniform(1e5, 5e5, size=(t, n))
    volume[rng.random(volume.shape) < nan_rate] = np.nan
    # 行业编码：3 个行业轮转分配，保证每个交易日都有分组
    sw = np.tile(np.array([1.0, 1.0, 2.0, 2.0, 3.0, 3.0])[:n], (t, 1))
    return {
        "$close": pd.DataFrame(close, index=idx, columns=cols),
        "$volume": pd.DataFrame(volume, index=idx, columns=cols),
        "$sw_l1": pd.DataFrame(sw, index=idx, columns=cols),
    }


# ───────────────────────────── AST 序列化 ─────────────────────────────


def test_ast_payload_roundtrip_keeps_fingerprint():
    """node_to_dict → node_from_dict / ast_payload → ast_from_payload 指纹不变。"""
    from qlworks.mining import grammar as G

    for expr in (
        "Mean(Mean($close,20),20)",
        "Mean(CSRank($close),20)",
        "SafeDiv($close, Mean($volume,5))",
        "Corr($close,$volume,20)",
        "Ref($close,5)",
    ):
        node = G.parse(expr)
        assert G.fingerprint(G.node_from_dict(G.node_to_dict(node))) == G.fingerprint(node)
        payload = G.ast_payload(node)
        assert payload["schema"] == G.AST_SCHEMA_VERSION
        assert payload["grammar_version"] == G.GRAMMAR_VERSION
        assert G.fingerprint(G.ast_from_payload(payload)) == G.fingerprint(node)


def test_ast_payload_rejects_version_or_canonical_drift():
    """schema 版本不匹配、canonical 与 AST 不一致时必须显式报错。"""
    from qlworks.mining import grammar as G

    node = G.parse("Mean($close,20)")
    payload = G.ast_payload(node)

    drifted = dict(payload)
    drifted["schema"] = "factor_ast_v0"
    with pytest.raises(ValueError):
        G.ast_from_payload(drifted)

    tampered = dict(payload)
    tampered["canonical"] = "Mean($close,60)"
    with pytest.raises(ValueError):
        G.ast_from_payload(tampered)


# ───────────────────────────── 回看推断 ─────────────────────────────


@pytest.mark.parametrize(
    "expr,expect",
    [
        ("$close", 0),
        ("Mean($close,20)", 19),
        ("Mean(Mean($close,20),20)", 38),
        ("Ref($close,5)", 5),
        ("Ref($close,-1)", 0),
        ("Corr($close,$volume,60)", 59),
        ("CSRank($close)", 0),
        ("CSGroupDemean($close,$sw_l1)", 0),
    ],
)
def test_longest_back_rolling(expr, expect):
    """嵌套窗口累加、Ref 按符号、截面算子不加时间维度。"""
    from qlworks.mining import grammar as G

    assert G.longest_back_rolling(G.parse(expr)) == expect


def test_back_rolling_days_adds_quarterly_lag():
    """季频字段要额外吃公告滞后；纯量价字段只做交易日→自然日折算。"""
    from qlworks.mining import grammar as G

    price_days = G.back_rolling_days(G.parse("Mean($close,20)"))
    assert price_days == int(np.ceil(19 * 1.5))

    from dataclasses import replace

    registry = G.default_registry()
    registry["$roe"] = replace(registry["$roe"], freq="q")
    quarter_days = G.back_rolling_days(G.parse("Mean($roe,20)"), registry=registry)
    assert quarter_days == price_days + G._QUARTERLY_PIT_LAG_DAYS


# ───────────────────────────── 新算子语义 ─────────────────────────────


def test_safe_div_zero_and_missing_become_nan():
    """分母为 0 或缺失 → NaN；正常值仍是普通除法。"""
    from qlworks.mining import grammar as G

    panel = _panel()
    out = G.evaluate(G.parse("SafeDiv($close, 0)"), panel)
    assert out.isna().all().all()
    assert G.validate(G.parse("SafeDiv($close, 0)"))  # 常量 0 分母在校验层被拦截

    num = G.evaluate(G.parse("SafeDiv($volume, $volume)"), panel)
    vol = panel["$volume"]
    expect = vol / vol.where(vol != 0)
    pd.testing.assert_frame_equal(num, expect)


def test_cs_rank_matches_cross_sectional_percentile():
    """CSRank 等于当日非缺失样本的百分位排名，不做时序滚动。"""
    from qlworks.mining import grammar as G

    panel = _panel()
    got = G.evaluate(G.parse("CSRank($close)"), panel)
    expect = panel["$close"].rank(axis=1, pct=True)
    pd.testing.assert_frame_equal(got, expect)


def test_cs_zscore_requires_two_samples_and_nonzero_std():
    """当日有效样本 <2 或标准差为 0 时输出 NaN。"""
    from qlworks.mining import grammar as G

    idx = pd.bdate_range("2021-01-04", periods=3)
    cols = ["A", "B", "C"]
    close = pd.DataFrame(
        [[1.0, np.nan, np.nan], [5.0, 5.0, 5.0], [1.0, 2.0, 4.0]],
        index=idx, columns=cols,
    )
    out = G.evaluate(G.parse("CSZScore($close)"), {"$close": close})
    assert out.loc[idx[0]].isna().all()          # 有效样本 1 个
    assert out.loc[idx[1]].isna().all()          # 标准差为 0
    day3 = out.loc[idx[2]].to_numpy(float)
    assert abs(day3[:2].sum() + day3[2]) < 1e-9  # 标准化后均值≈0
    assert day3[2] > day3[1] > day3[0]


def test_cs_group_rank_and_demean_respect_industry_axis():
    """分组算子只在组内统计；单成员分组的去均值置 NaN（否则退化为常数 0）。"""
    from qlworks.mining import grammar as G

    idx = pd.bdate_range("2021-01-04", periods=2)
    cols = ["A", "B", "C"]
    close = pd.DataFrame([[1.0, 3.0, 10.0], [2.0, 4.0, 20.0]], index=idx, columns=cols)
    sw = pd.DataFrame([[1.0, 1.0, 2.0], [1.0, 1.0, 2.0]], index=idx, columns=cols)
    panel = {"$close": close, "$sw_l1": sw}

    demean = G.evaluate(G.parse("CSGroupDemean($close,$sw_l1)"), panel)
    assert demean.loc[idx[0], "A"] == pytest.approx(-1.0)
    assert demean.loc[idx[0], "B"] == pytest.approx(1.0)
    assert np.isnan(demean.loc[idx[0], "C"])

    rank = G.evaluate(G.parse("CSGroupRank($close,$sw_l1)"), panel)
    assert rank.loc[idx[0], "A"] == pytest.approx(0.5)
    assert rank.loc[idx[0], "B"] == pytest.approx(1.0)
    assert np.isnan(rank.loc[idx[0], "C"])


def test_cross_section_validation_rejects_categorical_and_bad_group():
    """截面算子不得吃类别序列；分组字段必须是登记的类别字段。"""
    from qlworks.mining import grammar as G

    assert G.validate(G.parse("CSRank($sw_l1)"))
    assert G.validate(G.parse("CSGroupRank($close,$close)"))
    assert G.validate(G.parse("CSGroupRank($close,$sw_l1)")) == []
    # 行业字段作为"轴"嵌在算术里不算违规
    assert G.validate(G.parse("CSGroupRank($close,$sw_l1) + 1")) == []


# ───────────────────────────── 后端注册中心 ─────────────────────────────


def test_registry_routes_each_expression_to_the_capable_backend():
    """路由依据 OperatorSpec：截面算子→native，SafeDiv→duckdb，Rank→qlib。"""
    from qlworks.mining import expression_adapters as EA
    from qlworks.mining import grammar as G

    registry = EA.AdapterRegistry()
    cases = {
        "CSRank($close)": "native",
        "CSGroupDemean($close,$sw_l1)": "native",
        "SafeDiv($close, Mean($volume,5))": "duckdb",
        "Mean($close,5)": "duckdb",
        "Rank($close,5)": "qlib",
        "Mean(Mean($close,5),5)": "qlib",   # 嵌套窗口 → DuckDB 显式拒绝
    }
    for expr, backend in cases.items():
        got = registry.resolve(G.parse(expr))
        assert got == backend, f"{expr} 实际路由 {got}，期望 {backend}"


def test_qlib_backend_rejects_native_only_operators():
    """Qlib 适配器对截面算子必须显式拒绝，不能返回可疑文本。"""
    from qlworks.mining import expression_adapters as EA
    from qlworks.mining import grammar as G

    with pytest.raises(EA.BackendUnsupportedError):
        EA.QlibAdapter().compile(G.parse("CSRank($close)"))
    with pytest.raises(EA.BackendUnsupportedError):
        EA.QlibAdapter().compile(G.parse("SafeDiv($close,$volume)"))
    with pytest.raises(EA.BackendUnsupportedError):
        EA.DuckDBAdapter().compile(G.parse("CSRank($close)"))


def test_semantics_id_tracks_operator_contract():
    """语义摘要随算子集合变化；同一表达式稳定可复现。"""
    from qlworks.mining import expression_adapters as EA
    from qlworks.mining import grammar as G

    a = EA.semantics_id(G.parse("Mean($close,5)"))
    assert a == EA.semantics_id(G.parse("Mean($close,5)"))
    assert a != EA.semantics_id(G.parse("Std($close,5)"))
    assert len(a) == 12


# ───────────────────────────── 跨后端数值一致性 ─────────────────────────────

# translate 子集的数据对拍用例。布尔比较（Gt/Lt/Ge/Le）与 If 在 DuckDB 无等价
# 标量语义，恒定回退 Qlib，故不在本表；其路由断言见注册中心用例。
_DUCKDB_CASES = (
    "$close",
    "Mean($close,5)",
    "Std($close,5)",
    "Ref($close,2)",
    "Delta($close,2)",
    "Abs($close)",
    "Sign($close)",
    "Power($close,2)",
    "Log($volume)",
    "Cov($close,$volume,10)",
    "Slope($close,10)",
    "($close + $volume) / 2",
    "SafeDiv($close, Mean($volume,5))",
    "Greater($close, Mean($close,5))",
    "Mean($close,5) / Mean($close,20)",
)


@pytest.mark.skipif(
    pytest.importorskip("duckdb", reason="未安装 duckdb") is None,
    reason="未安装 duckdb",
)
@pytest.mark.parametrize("expr", _DUCKDB_CASES)
def test_native_and_duckdb_agree_pointwise(expr):
    """translate 子集上原生与 DuckDB 逐点一致（相对 1e-6，绝对 1e-6）。"""
    from qlworks.mining import expression_adapters as EA
    from qlworks.mining import grammar as G

    panel = _panel(seed=11)
    node = G.parse(expr)
    native = G.evaluate(node, panel)
    duck = EA.DuckDBAdapter().evaluate(node, panel)
    np.testing.assert_allclose(
        native.to_numpy(float), duck.to_numpy(float),
        rtol=1e-6, atol=1e-6, equal_nan=True,
        err_msg=f"{expr} 在两个后端结果不一致",
    )


def test_duckdb_maxmin_keeps_nan_instead_of_ignoring_null():
    """Greater/Less 必须做 NaN 传播：DuckDB 原生 GREATEST 会忽略 NULL 取另一侧。

    [为什么必须存在]
        历史实现翻译成 GREATEST/LEAST，一条含缺失的样本会得到 7.0 而原生是 NaN，
        属于典型的"两套真相同一语义"。此处把 CASE 版本的结果钉死。
    """
    from qlworks.mining import expression_adapters as EA
    from qlworks.mining import grammar as G

    idx = pd.bdate_range("2021-01-04", periods=2)
    close = pd.DataFrame([[np.nan, 5.0], [1.0, 2.0]], index=idx, columns=["A", "B"])
    volume = pd.DataFrame([[7.0, 1.0], [3.0, 2.0]], index=idx, columns=["A", "B"])
    panel = {"$close": close, "$volume": volume}

    for expr in ("Greater($close,$volume)", "Less($close,$volume)"):
        node = G.parse(expr)
        native = G.evaluate(node, panel)
        duck = EA.DuckDBAdapter().evaluate(node, panel)
        assert np.isnan(native.loc[idx[0], "A"])      # 原生：一侧缺失 → 缺失
        assert np.isnan(duck.loc[idx[0], "A"])        # SQL：同样缺失，不得变成 7.0
        np.testing.assert_allclose(
            native.to_numpy(float), duck.to_numpy(float),
            rtol=1e-12, atol=0, equal_nan=True, err_msg=expr,
        )


def test_corr_and_rank_stay_on_qlib_with_reason():
    """Corr/Rank 依赖两层滚动统计，单条 SELECT 无法表达，必须带原因回退。

    [为什么必须存在]
        这两类算子在历史试次里占比很高（Corr 2856 条、Rank 1365 条）。一旦有人
        图省事把它们塞进 translate，就会得到"看起来能跑、数值与快筛不一致"的
        静默错误。这里把"回退"本身钉成契约。
    """
    from qlworks.mining import expression_adapters as EA
    from qlworks.mining import grammar as G

    for expr in ("Corr($close,$volume,20)", "Rank($close,20)"):
        result = EA.DuckDBAdapter().compile(G.parse(expr))
        assert result.backend == "qlib"
        assert result.fallback_reason


def test_duckdb_nested_window_falls_back_with_reason():
    """嵌套窗口无法编译为单条 SELECT：回退 Qlib，且必须带原因。"""
    from qlworks.mining import expression_adapters as EA
    from qlworks.mining import grammar as G

    result = EA.DuckDBAdapter().compile(G.parse("Mean(Mean($close,5),5)"))
    assert result.backend == "qlib"
    assert "嵌套窗口" in result.fallback_reason or "窗口" in result.fallback_reason


# ───────────────────────────── 生成器 ─────────────────────────────


def test_generator_default_space_has_no_cross_section_ops():
    """默认搜索空间不产出截面算子（否则会改变既有统计口径）。"""
    from qlworks.mining import grammar as G
    from qlworks.mining.generator import Generator

    gen = Generator(windows=(5, 20))
    nodes = gen.sample(40, seed=5)
    assert nodes
    assert all("CS" not in G.to_qlib(n) for n in nodes)


def test_generator_cross_section_opt_in_produces_valid_nodes():
    """开启截面开关后产出合法截面表达式，且分组算子带类别字段。"""
    from qlworks.mining import grammar as G
    from qlworks.mining.generator import Generator

    gen = Generator(fields=["$close", "$volume"], windows=(5, 20),
                    enable_cross_section=True)
    nodes = gen.sample(40, seed=9)
    cs = [n for n in nodes if "CS" in G.to_qlib(n)]
    assert cs, "开启截面开关后应至少产出一条截面表达式"
    for node in cs:
        assert G.validate(node) == []


def test_generator_dim_directed_additive_trees_pass_dimension_gate():
    """加减法两侧按同量纲采样后，不应再出现"量纲不一致"违规。"""
    from qlworks.mining import grammar as G
    from qlworks.mining.generator import Generator

    gen = Generator(fields=["$close", "$volume", "$amount", "$circ_mv"],
                    windows=(5, 10, 20))
    checked = 0
    for node in gen.sample(200, seed=21):
        if node.op not in ("+", "-"):
            continue
        checked += 1
        assert not any("量纲" in e for e in G.validate(node)), G.to_qlib(node)
    assert checked > 0, "样本里应出现加减法根节点"


# ───────────────────────────── 资产与账本落盘 ─────────────────────────────


def test_bridge_entry_carries_ast_and_inferred_lookback(tmp_path):
    """落地桥条目必须同时写 AST、schema 版本与推断出的回看。"""
    from qlworks.mining import bridge
    from qlworks.mining import grammar as G

    node = G.parse("Mean(Mean($close,20),20)")
    fp = G.fingerprint(node)
    entries = bridge.build_entries([{
        "node": node,
        "fingerprint": fp,
        "ic": 0.02,
        "icir": 0.8,
        "win_rate": 0.55,
        "coverage": 0.95,
    }])
    assert len(entries) == 1
    entry = entries[0]
    assert entry["ast"] == G.node_to_dict(node)
    assert entry["ast_schema"] == G.AST_SCHEMA_VERSION
    assert entry["grammar_version"] == G.GRAMMAR_VERSION
    assert entry["parameters"]["lookback"] == 38
    assert entry["parameters"]["lookback_days"] == G.back_rolling_days(node)
    # 派生文本可由 AST 重新生成，且指纹一致
    assert G.fingerprint(G.parse(entry["expression"]["qlib"])) == fp

    path = bridge.write_pending(entries, path=str(tmp_path / "pending.yaml"))
    assert path.endswith("pending.yaml")


def test_ledger_records_ast_and_backend(tmp_path):
    """账本写入时自动补 AST 快照与执行引擎，便于事后追溯口径。"""
    from qlworks.mining import grammar as G
    from qlworks.mining.ledger import Ledger, TrialRecord

    db = tmp_path / "trials.db"
    ledger = Ledger(str(db))
    node = G.parse("Mean($close,20)")
    rec = TrialRecord(
        fingerprint=G.fingerprint(node),
        expr_qlib=G.to_qlib(node),
        family="momentum_price",
        horizon=5,
        verdict="fast_reject",
    )
    assert ledger.record(rec) is True
    row = ledger.seen(rec.fingerprint)
    assert row is not None
    assert row["backend"] == "duckdb"
    payload = json.loads(row["ast_json"])
    assert payload["schema"] == G.AST_SCHEMA_VERSION
    assert G.fingerprint(G.node_from_dict(payload["ast"])) == rec.fingerprint

    # 截面算子应被记成 native
    cs_node = G.parse("CSRank($close)")
    ledger.record(TrialRecord(
        fingerprint=G.fingerprint(cs_node),
        expr_qlib=G.to_qlib(cs_node),
        verdict="fast_reject",
    ))
    assert ledger.seen(G.fingerprint(cs_node))["backend"] == "native"
    ledger.conn.close()


def test_factor_store_warmup_follows_expression_lookback():
    """预热天数按回看推断；无法解析时退回默认值。"""
    from qlworks.evaluation.factor_store import FactorStore

    shallow = FactorStore._warmup_days_for(["Mean($close,20)"])
    deep = FactorStore._warmup_days_for(["Mean(Mean($close,250),250)"])
    assert 0 < shallow < deep
    assert FactorStore._warmup_days_for(["CH: close/2"]) == 700
    assert FactorStore._warmup_days_for(["Mean($close,20)", "CH: close"]) == shallow