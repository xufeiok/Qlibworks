"""因子挖掘 P0 算子扩展回归测试。

覆盖新增窗口算子、Power/Greater/Less 可达性、qlib 数值口径和季频边界。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from qlib.data._libs.rolling import rolling_resi, rolling_rsquare  # noqa: E402

from qlworks.mining import grammar as G  # noqa: E402
from qlworks.mining.generator import Generator  # noqa: E402


P0_WINDOW_OPS = ("Delta", "WMA", "Med", "Resi", "Rsquare")
P0_BINARY_OPS = ("Power", "Greater", "Less")


def _all_ops(node: G.Node) -> set:
    """收集表达式树中的全部算子名。

    入参: node 为 grammar AST 根节点。
    出参: 算子名集合；叶子节点返回空集合。
    边界: 不判断表达式是否合法，仅做结构遍历。
    """
    ops = {node.op} if node.op else set()
    for child in node.args:
        ops |= _all_ops(child)
    return ops


def _qlib_wma(values: np.ndarray) -> float:
    """按 qlib 0.9.7 WMA 的窗口函数口径计算单窗结果。

    入参: values 为当前窗口一维数组，允许包含 NaN。
    出参: 与 qlib np.nanmean(w * x) 一致的浮点值。
    边界: 全 NaN 时返回 NaN。
    """
    weights = np.arange(len(values)) + 1.0
    weights = weights / weights.sum()
    return float(np.nanmean(weights * values))


def test_p0_operators_are_registered_and_quantile_is_enabled():
    """P0 算子应通过语法校验；Quantile 已按 qlib 语义启用（2026-12-24 第三批）。"""
    expressions = [
        "Delta($close, 20)",
        "WMA($close, 20)",
        "Med($close, 20)",
        "Resi($close, 20)",
        "Rsquare($close, 20)",
        "Power($close, 2)",
        "Greater($close, $open)",
        "Less($close, $open)",
        "Quantile($close, 20, 0.5)",
    ]
    for expr in expressions:
        assert G.validate(G.parse(expr)) == []

    # 全量启用：不再有"登记但未实现"的算子
    assert G.UNSUPPORTED_OPS == ()
    assert "Quantile" not in G.UNSUPPORTED_OPS
    assert "Resi" not in G.UNSUPPORTED_OPS
    assert "Rsquare" not in G.UNSUPPORTED_OPS
    # 分位点必须落在 (0,1) 开区间，端点退化为 Min/Max
    assert G.validate(G.parse("Quantile($close, 20, 0.0)"))
    assert G.validate(G.parse("Quantile($close, 20, 1.0)"))


def test_p0_window_ops_respect_quarterly_window_guard():
    """新增时序算子对季频字段执行 60 日上限，日内化后可再套长窗。"""
    for op in P0_WINDOW_OPS:
        assert G.validate(G.parse(f"{op}($roe, 60)")) == []
        for bad_win in (120, 250):
            errors = G.validate(G.parse(f"{op}($roe, {bad_win})"))
            assert any("季频" in err or "上限" in err for err in errors)

    assert G.validate(G.parse("Mean(Delta($roe, 5), 120)")) == []


def test_generator_level1_and_universe_cover_new_window_ops():
    """模板生成器的一阶和枚举路径必须实际产出新增窗口算子。"""
    gen = Generator(fields=["$close"], windows=[20])
    level1_ops = {node.op for node in gen._level1() if node.op}
    assert set(P0_WINDOW_OPS).issubset(level1_ops)

    nodes = gen.enumerate_universe(max_exprs=5000)
    enumerated_ops = set()
    for node in nodes:
        enumerated_ops |= _all_ops(node)
    assert set(P0_WINDOW_OPS).issubset(enumerated_ops)


def test_generator_random_sampling_reaches_power_greater_less():
    """随机采样路径必须实际构造 Power、Greater 与 Less。"""
    gen = Generator(fields=["$close", "$open", "$volume"], windows=[20, 60, 120])
    required = set(P0_BINARY_OPS)
    found = set()
    for seed in range(20):
        for node in gen.sample(300, seed=seed):
            found |= _all_ops(node)
        if required.issubset(found):
            break
    assert required.issubset(found)


def test_enumerate_universe_includes_minimal_binary_template_coverage():
    """模板枚举路径应包含 Power/Greater/Less 的最小有界覆盖。"""
    gen = Generator(fields=["$close", "$open"], windows=[20])
    nodes = gen.enumerate_universe(max_exprs=5000)
    found = set()
    for node in nodes:
        found |= _all_ops(node)
    assert set(P0_BINARY_OPS).issubset(found)


def test_p0_estimate_matches_expected_level1_and_total():
    """固定 27 字段与 6 窗口时的搜索空间规模快照。

    2026-12-24 第二批算子（PctChange/DecayLinear/Beta/CSDemean 等进采样池）上线后
    level1 2862 → 3213、total 90,095,760 → 144,511,101；
    同日第三批（Product/Mad/TsScale/Quantile 进 ts1，CSScale/CSGroupZScore/CSMedian
    进截面池）后 level1 3213 → 3861、total 144,511,101 → 208,683,189；
    2026-12-25 注册表补登 `$vwap`（数值字段 27 → 28）后 level1 3861 → 4004、
    total 208,683,189 → 224,428,204。
    该数字是"搜索空间指纹"的一部分（search_space_version），变动必须同步本快照，
    否则多重检验基数与实际采样空间会脱钩。
    """
    gen = Generator(fields=G.numeric_fields(), windows=G.DEFAULT_WINDOWS)
    estimate = gen.estimate_universe_size()
    assert estimate["level1"] == 4004
    assert estimate["total"] == 224_428_204


def test_delta_wma_med_match_qlib_semantics():
    """Delta、WMA、Med 应与 qlib 0.9.7 在同序列上的数值口径一致。"""
    idx = pd.date_range("2020-01-01", periods=7, freq="B")
    values = np.array([1.0, 2.0, 4.0, 7.0, np.nan, 11.0, 12.0])
    panel = {"$close": pd.DataFrame({"A": values}, index=idx)}
    series = pd.Series(values, index=idx)

    delta = G.evaluate(G.parse("Delta($close, 3)"), panel)["A"]
    med = G.evaluate(G.parse("Med($close, 3)"), panel)["A"]
    wma = G.evaluate(G.parse("WMA($close, 3)"), panel)["A"]

    expected_med = series.rolling(3, min_periods=1).median()
    expected_wma = series.rolling(3, min_periods=1).apply(_qlib_wma, raw=True)
    pd.testing.assert_series_equal(delta, series - series.shift(3), check_names=False)
    pd.testing.assert_series_equal(med, expected_med, check_names=False)
    np.testing.assert_allclose(
        wma.to_numpy(dtype=float),
        expected_wma.to_numpy(dtype=float),
        rtol=1e-12,
        atol=1e-12,
        equal_nan=True,
    )


def test_resi_rsquare_match_qlib_rolling_reference():
    """Resi 和 Rsquare 应复现 qlib 的 NaN、常数列与零值窗口处理。"""
    idx = pd.date_range("2020-01-01", periods=10, freq="B")
    values = np.array([1.0, 2.0, 4.0, 7.0, np.nan, 11.0, 12.0, 12.0, 12.0, 12.0])
    panel = {"$close": pd.DataFrame({"A": values}, index=idx)}
    series = pd.Series(values, index=idx)

    resi = G.evaluate(G.parse("Resi($close, 3)"), panel)["A"]
    rsquare = G.evaluate(G.parse("Rsquare($close, 3)"), panel)["A"]

    expected_resi = pd.Series(rolling_resi(values, 3), index=idx)
    expected_rsquare = pd.Series(rolling_rsquare(values, 3), index=idx)
    std = series.rolling(3, min_periods=1).std()
    expected_rsquare[np.isclose(std.to_numpy(dtype=float), 0.0, atol=2e-5)] = np.nan

    np.testing.assert_allclose(
        resi.to_numpy(dtype=float),
        expected_resi.to_numpy(dtype=float),
        rtol=1e-10,
        atol=1e-10,
        equal_nan=True,
    )
    np.testing.assert_allclose(
        rsquare.to_numpy(dtype=float),
        expected_rsquare.to_numpy(dtype=float),
        rtol=1e-10,
        atol=1e-10,
        equal_nan=True,
    )
    assert np.isnan(resi.iloc[0])
    assert np.isnan(rsquare.iloc[-1])


def test_greater_less_are_elementwise_minmax_not_boolean():
    """Greater/Less 是取大/取小，Gt/Lt 才是布尔比较。"""
    idx = pd.date_range("2020-01-01", periods=4, freq="B")
    left = np.array([1.0, 5.0, np.nan, 3.0])
    right = np.array([2.0, 4.0, 2.0, np.nan])
    panel = {
        "$close": pd.DataFrame({"A": left}, index=idx),
        "$open": pd.DataFrame({"A": right}, index=idx),
    }

    greater = G.evaluate(G.parse("Greater($close, $open)"), panel)["A"]
    less = G.evaluate(G.parse("Less($close, $open)"), panel)["A"]
    gt = G.evaluate(G.parse("Gt($close, $open)"), panel)["A"]

    np.testing.assert_allclose(
        greater.to_numpy(dtype=float), np.maximum(left, right), equal_nan=True
    )
    np.testing.assert_allclose(
        less.to_numpy(dtype=float), np.minimum(left, right), equal_nan=True
    )
    assert gt.iloc[0] == 0.0
    assert gt.iloc[1] == 1.0
    assert greater.iloc[1] == 5.0


def test_power_evaluates_fixed_exponents_and_propagates_nan():
    """Power 为逐元素幂：固定指数 2/3、负底数与 NaN 传播均与 qlib 语义一致。"""
    idx = pd.date_range("2020-01-01", periods=6, freq="B")
    values = np.array([-3.0, -1.0, 0.0, 2.0, np.nan, 4.0])
    panel = {"$close": pd.DataFrame({"A": values}, index=idx)}
    for exponent in (2, 3):
        out = G.evaluate(G.parse(f"Power($close, {exponent})"), panel)["A"]
        np.testing.assert_allclose(
            out.to_numpy(dtype=float),
            np.power(values, exponent),
            equal_nan=True,
        )
    assert G.evaluate(G.parse("Power($close, 3)"), panel)["A"].iloc[0] == -27.0
    assert np.isnan(G.evaluate(G.parse("Power($close, 2)"), panel)["A"].iloc[4])


def test_gt_lt_ge_le_keep_boolean_semantics():
    """Greater/Less 改动不得影响 Gt/Lt/Ge/Le 的 0/1 布尔输出；裸比较仍被离散规则拒绝。"""
    idx = pd.date_range("2020-01-01", periods=4, freq="B")
    left = np.array([2.0, 1.0, np.nan, 3.0])
    right = np.array([1.0, 2.0, 1.0, 3.0])
    panel = {
        "$close": pd.DataFrame({"A": left}, index=idx),
        "$open": pd.DataFrame({"A": right}, index=idx),
    }
    expected = {
        "Gt": [1.0, 0.0, 0.0, 0.0],
        "Lt": [0.0, 1.0, 0.0, 0.0],
        "Ge": [1.0, 0.0, 0.0, 1.0],
        "Le": [0.0, 1.0, 0.0, 1.0],
    }
    for op, exp in expected.items():
        out = G.evaluate(G.parse(f"{op}($close, $open)"), panel)["A"]
        np.testing.assert_allclose(out.to_numpy(dtype=float), exp)
        assert G.validate(G.parse(f"{op}($close, $open)"))  # 裸比较只有 0/1 两档，应被拦
    assert G.validate(G.parse("Sum(Gt($close, Mean($close, 20)), 60)")) == []


def test_p0_dimensions_and_fingerprint_roundtrip():
    """新增算子的量纲传播与规范化指纹应保持稳定。"""
    registry = G.load_registry()
    assert G._dim_of(G.parse("Greater($close, $open)"), registry) == "price"
    assert G._dim_of(G.parse("Less($close, 2)"), registry) == "price"
    assert G._dim_of(G.parse("Delta($close, 20)"), registry) == "price"
    assert G._dim_of(G.parse("Resi($close, 20)"), registry) == "price"
    assert G._dim_of(G.parse("Rsquare($close, 20)"), registry) == "ratio"

    for expr in [
        "Power($close, 2)",
        "Greater($close, $open)",
        "Less($close, $open)",
        "Delta($close, 20)",
        "WMA($close, 20)",
        "Med($close, 20)",
        "Resi($close, 20)",
        "Rsquare($close, 20)",
    ]:
        node = G.parse(expr)
        assert G.fingerprint(G.parse(G.to_qlib(node))) == G.fingerprint(node)

    assert G.fingerprint(G.parse("Greater($close, $open)")) == G.fingerprint(
        G.parse("Greater($open, $close)")
    )
    assert G.fingerprint(G.parse("Less($close, $open)")) == G.fingerprint(
        G.parse("Less($open, $close)")
    )
