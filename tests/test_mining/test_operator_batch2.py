"""第二批算子（Sqrt/SignedPower/Not/Neq/Var/PctChange/DecayLinear/CountIf/Beta/CSDemean）回归测试。

覆盖四件事：① 注册表与采样池归属；② 原生求值语义；③ 校验层的布尔约束与量纲约束；
④ 后端路由（Qlib/DuckDB 必须明确拒绝，不能静默翻译）。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from qlworks.mining import expression_adapters as EA  # noqa: E402
from qlworks.mining import grammar as G  # noqa: E402
from qlworks.mining import operator_spec as OS  # noqa: E402


BATCH2 = (
    "Sqrt", "SignedPower", "Not", "Neq", "Var",
    "PctChange", "DecayLinear", "CountIf", "Beta", "CSDemean",
)


def _panel(rows: int = 8, cols: int = 4, seed: int = 7) -> dict[str, pd.DataFrame]:
    """构造随机宽表面板，含少量 NaN 以覆盖缺失语义。"""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2022-01-03", periods=rows)
    names = [chr(ord("A") + i) for i in range(cols)]
    base = pd.DataFrame(rng.normal(10.0, 2.0, (rows, cols)), index=idx, columns=names)
    base.iloc[0, 0] = np.nan
    other = pd.DataFrame(rng.normal(3.0, 1.0, (rows, cols)), index=idx, columns=names)
    return {"$close": base, "$open": other}


# ─────────────────────── 1. 注册表与采样池 ───────────────────────


def test_batch2_specs_registered_with_backend_flags():
    for name in BATCH2:
        spec = OS.get_operator_spec(name)
        assert spec is not None, name
        assert spec.supported, name
        # 全部只走原生后端：Qlib 表达式层没有这些算子名，DuckDB 没有等价单条 SQL
        assert spec.qlib_supported is False, name
        assert spec.duckdb_support == "reject", name


def test_batch2_category_membership_auto_derived():
    assert {"Var", "PctChange", "DecayLinear", "CountIf"} <= set(G.TS_WINDOW_OPS)
    assert "Beta" in G.TS_PAIR_OPS
    assert "CSDemean" in G.CROSS_SECTION_OPS
    assert "Sqrt" in G.UNARY_OPS
    assert "SignedPower" in G.POWER_OPS
    assert "Neq" in G.COMPARE_OPS


def test_batch2_sampling_pool_assignment():
    from qlworks.mining.generator import generator_operators

    ts1 = generator_operators("ts1")
    assert "PctChange" in ts1 and "DecayLinear" in ts1
    assert "Beta" in generator_operators("pair")
    assert "Neq" in generator_operators("compare")
    assert "Sqrt" in generator_operators("unary")
    assert "CSDemean" in generator_operators("cross_section")
    # 与既有算子同序或需布尔前置的只做定义复现，不进随机采样池
    for name in ("Var", "CountIf", "SignedPower", "Not"):
        assert name not in generator_operators()


# ─────────────────────── 2. 解析与别名折叠 ───────────────────────


def test_alias_case_insensitive_folding():
    assert G.parse("DECAYLINEAR($close,5)").op == "DecayLinear"
    assert G.parse("decaylinear($close,5)").op == "DecayLinear"
    assert G.parse("Variance($close,5)").op == "Var"
    assert G.parse("Return($close,5)").op == "PctChange"
    assert G.parse("sqrt($close)").op == "Sqrt"
    assert G.parse("COUNT(Gt($close,Ref($close,1)),20)").op == "CountIf"


# ─────────────────────── 3. 原生求值语义 ───────────────────────


def test_sqrt_domain_and_signed_power_sign():
    panel = _panel()
    close = panel["$close"]
    neg = pd.DataFrame(-close.to_numpy(), index=close.index, columns=close.columns)
    node = G.parse("Sqrt($x)")
    got = G.evaluate(node, {"$x": neg})
    assert got.isna().all().all()  # 负值域全部 NaN，不产生复数或 0
    got_pos = G.evaluate(node, {"$x": close})
    np.testing.assert_allclose(got_pos.to_numpy(), np.sqrt(close.to_numpy()), equal_nan=True)

    sp = G.parse("SignedPower($x,0.5)")
    got_sp = G.evaluate(sp, {"$x": neg})
    np.testing.assert_allclose(
        got_sp.to_numpy(), -np.sqrt(np.abs(neg.to_numpy())), equal_nan=True)


def test_not_and_neq_nan_policy():
    idx = pd.bdate_range("2022-01-03", periods=2)
    a = pd.DataFrame([[0.0, 1.0, np.nan]], index=idx[:1], columns=list("ABC"))
    got = G.evaluate(G.parse("Not($x)"), {"$x": a})
    assert got.to_numpy().tolist() == [[1.0, 0.0, 1.0]]  # 0→1，非0→0，NaN→1

    b = pd.DataFrame([[1.0, 2.0, np.nan]], index=idx[:1], columns=list("ABC"))
    got_neq = G.evaluate(G.parse("Neq($x,$y)"), {"$x": a, "$y": b})
    assert got_neq.to_numpy().tolist() == [[1.0, 1.0, 0.0]]  # 缺失视为不成立


def test_var_equals_std_squared():
    panel = _panel()
    var_n = G.parse("Var($close,5)")
    std_n = G.parse("Std($close,5)")
    got_var = G.evaluate(var_n, panel)
    got_std = G.evaluate(std_n, panel)
    np.testing.assert_allclose(
        got_var.to_numpy(), (got_std ** 2).to_numpy(), rtol=1e-9, atol=1e-9, equal_nan=True)


def test_pct_change_matches_shift_and_guards_zero():
    panel = _panel()
    close = panel["$close"]
    got = G.evaluate(G.parse("PctChange($close,5)"), panel)
    expected = close / close.shift(5) - 1.0
    np.testing.assert_allclose(got.to_numpy(), expected.to_numpy(), equal_nan=True)

    zeros = pd.DataFrame(np.zeros((3, 2)), index=pd.bdate_range("2022-01-03", periods=3))
    zeros.iloc[0, 1] = 4.0
    got_zero = G.evaluate(G.parse("PctChange($x,1)"), {"$x": zeros})
    assert got_zero.iloc[1, 1] == pytest.approx(-1.0)   # 0/4-1
    assert np.isnan(got_zero.iloc[2, 1])               # 0/0 → NaN，不是 inf


def test_decay_linear_matches_manual_weighted_mean():
    idx = pd.bdate_range("2022-01-03", periods=6)
    values = [1.0, 2.0, np.nan, 4.0, 5.0, 6.0]
    x = pd.DataFrame({"A": values}, index=idx)
    w = 3
    got = G.evaluate(G.parse(f"DecayLinear($x,{w})"), {"$x": x})

    expected = []
    for t in range(len(values)):
        lo = max(0, t - w + 1)
        num = den = 0.0
        for j in range(lo, t + 1):
            v = values[j]
            if not np.isfinite(v):
                continue
            weight = float(w - (t - j))  # 滞后越近权重越大
            num += weight * v
            den += weight
        expected.append(num / den if den > 0 else np.nan)
    np.testing.assert_allclose(got["A"].to_numpy(), expected, equal_nan=True)


def test_count_if_counts_conditions_and_requires_boolean():
    idx = pd.bdate_range("2022-01-03", periods=5)
    cond = pd.DataFrame({"A": [1.0, 0.0, 1.0, 1.0, 0.0], "B": [0.0, 0.0, 1.0, np.nan, 1.0]}, index=idx)
    got = G.evaluate(G.parse("CountIf($c,3)"), {"$c": cond})
    assert got["A"].tolist() == [1.0, 1.0, 2.0, 2.0, 2.0]
    # B 列的 NaN 视为条件不成立
    assert got["B"].tolist() == [0.0, 0.0, 1.0, 1.0, 2.0]

    bad = G.parse("CountIf($close,20)")
    errs = G.validate(bad)
    assert any("CountIf 的第一个参数必须是比较/逻辑算子" in e for e in errs)

    ok = G.parse("CountIf(Gt($close,Mean($close,5)),60)")
    assert G.validate(ok) == []  # CountIf 属于累加类算子，长窗把布尔序列累加成连续档位


def test_beta_equals_cov_over_var():
    panel = _panel()
    x, y = panel["$close"], panel["$open"]
    got = G.evaluate(G.parse("Beta($close,$open,5)"), panel)
    cov = x.rolling(5, min_periods=1).cov(y)
    var = y.rolling(5, min_periods=1).var(ddof=1)
    expected = cov / var.where(var > 0)
    np.testing.assert_allclose(got.to_numpy(), expected.to_numpy(), equal_nan=True)


def test_cs_demean_row_semantics():
    idx = pd.bdate_range("2022-01-03", periods=3)
    x = pd.DataFrame(
        [[1.0, 2.0, 3.0], [4.0, np.nan, np.nan], [5.0, 5.0, 5.0]], index=idx, columns=list("ABC"))
    got = G.evaluate(G.parse("CSDemean($x)"), {"$x": x})
    np.testing.assert_allclose(got.iloc[0].to_numpy(), [-1.0, 0.0, 1.0])
    assert got.iloc[1].isna().all()      # 当日有效样本 <2 → 整行 NaN
    np.testing.assert_allclose(got.iloc[2].to_numpy(), [0.0, 0.0, 0.0])


# ─────────────────────── 4. 回看窗口推断 ───────────────────────


def test_longest_back_rolling_for_batch2():
    assert G.longest_back_rolling(G.parse("DecayLinear($close,20)")) == 19
    assert G.longest_back_rolling(G.parse("PctChange($close,20)")) == 20
    assert G.longest_back_rolling(G.parse("Beta($close,$open,20)")) == 19
    assert G.longest_back_rolling(G.parse("CSDemean($close)")) == 0


# ─────────────────────── 5. 后端路由 ───────────────────────


def test_batch2_rejected_by_qlib_and_duckdb():
    reg = EA.AdapterRegistry()
    for expr in (
        "Sqrt($close)", "SignedPower($close,2)", "Var($close,5)",
        "PctChange($close,5)", "DecayLinear($close,5)", "Beta($close,$open,5)",
        "CSDemean($close)", "Not(Gt($close,$open))", "Neq($close,$open)",
        "CountIf(Gt($close,$open),5)",
    ):
        node = G.parse(expr)
        assert reg.native_only(node) is True, expr
        assert reg.resolve(node) == "native", expr
        with pytest.raises(EA.BackendUnsupportedError):
            EA.sql_from_ast(node)
        with pytest.raises(EA.BackendUnsupportedError):
            EA.QlibAdapter().compile(node)


def test_batch2_expressions_round_trip_through_text():
    for expr in ("Sqrt($close)", "DecayLinear($close,5)", "Beta($close,$open,5)",
                 "CSDemean($close)", "CountIf(Gt($close,$open),5)"):
        node = G.parse(expr)
        assert G.parse(G.to_qlib(node)).op == node.op
