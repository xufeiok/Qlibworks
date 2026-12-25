"""CSSizeNeutral（独立规模中性化）与行业中性别名重定向的回归测试。

覆盖五件事：
① 注册表：研究态（generator_group=None，不进采样池）、显式市值字段、无隐式字段；
② 求值语义：与逐日横截面 OLS 参照实现对拍，残差与 ln(市值) 正交；
③ 边界：市值缺失/非正、样本对不足、市值无变异 → 该样本或整行 NaN；
④ 校验：第二个参数必须是市值字段、$total_mv 口径可用、纯市值输入被拦；
⑤ 空间不变：estimate_universe_size 与 search_space_version 不因新算子改变。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from qlworks.mining import expression_adapters as EA  # noqa: E402
from qlworks.mining import generator as GEN  # noqa: E402
from qlworks.mining import grammar as G  # noqa: E402
from qlworks.mining import operator_spec as OS  # noqa: E402


def _panel(rows: int = 5, cols: int = 8, seed: int = 17) -> dict[str, pd.DataFrame]:
    """构造宽表面板：x、流通市值、总市值（与流通市值高度相关但不同）。"""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2022-01-03", periods=rows)
    names = [chr(ord("A") + i) for i in range(cols)]
    x = pd.DataFrame(rng.normal(0.0, 1.0, (rows, cols)), index=idx, columns=names)
    circ = pd.DataFrame(
        np.exp(rng.normal(9.0, 1.0, (rows, cols))), index=idx, columns=names
    )
    total = circ * np.exp(rng.normal(0.6, 0.25, (rows, cols)))
    codes = ([101] * 4 + [202] * 4)[:cols]
    grp = pd.DataFrame([codes] * rows, index=idx, columns=names, dtype=float)
    return {"$x": x, "$circ_mv": circ, "$total_mv": total, "$sw_l1": grp}


def _ols_reference(x: pd.DataFrame, mv: pd.DataFrame) -> pd.DataFrame:
    """参照实现：逐日以 ln(mv) 为唯一解释变量做 OLS 取残差（不优化，仅对拍）。"""
    s = np.log(mv)
    out = pd.DataFrame(np.nan, index=x.index, columns=x.columns)
    for dt in x.index:
        xv = x.loc[dt].to_numpy(dtype=float)
        sv = s.loc[dt].to_numpy(dtype=float)
        ok = np.isfinite(xv) & np.isfinite(sv)
        if ok.sum() < 3 or np.allclose(sv[ok], sv[ok][0]):
            continue
        design = np.column_stack([np.ones(ok.sum()), sv[ok]])
        coef, *_ = np.linalg.lstsq(design, xv[ok], rcond=None)
        resid = xv - (coef[0] + coef[1] * sv)
        out.loc[dt] = np.where(ok, resid, np.nan)
    return out


# ─────────────────────── 1. 注册表与采样池归属 ───────────────────────


def test_cs_size_neutral_spec_is_research_only():
    spec = OS.get_operator_spec("CSSizeNeutral")
    assert spec is not None
    assert spec.arity == 2
    assert spec.arg_types == ("series", "size")
    assert spec.category == "cross_section"
    # 研究态：不进采样池，避免与 CSNeutral 家族挤占配额
    assert spec.generator_group is None
    assert spec.qlib_supported is False
    assert spec.duckdb_support == "reject"
    # 市值字段是显式参数，不能有隐式字段（否则取数侧会多拉一列）
    assert spec.extra_fields == ()
    assert "CSSizeNeutral" not in G.GROUP_OPS
    assert "CSSizeNeutral" in G.CROSS_SECTION_OPS
    assert "CSSizeNeutral" not in GEN.generator_operators("cross_section")


def test_fields_of_uses_explicit_size_field_only():
    node = G.parse("CSSizeNeutral(Mean($close, 5), $total_mv)")
    assert G.fields_of(node) == {"$close", "$total_mv"}
    # 与 CSNeutral 的隐式口径对照：那条会额外带上 $circ_mv
    assert G.fields_of(G.parse("CSNeutral(Mean($close, 5), $sw_l1)")) == {
        "$close", "$sw_l1", "$circ_mv",
    }


# ─────────────────────── 2. 求值语义 ───────────────────────


def test_cs_size_neutral_matches_ols_reference():
    panel = _panel()
    out = G.evaluate(G.parse("CSSizeNeutral($x, $circ_mv)"), panel)
    ref = _ols_reference(panel["$x"], panel["$circ_mv"])
    assert out.shape == panel["$x"].shape
    assert np.isfinite(out.to_numpy()).all()
    np.testing.assert_allclose(out.to_numpy(), ref.to_numpy(), atol=1e-10, rtol=0)


def test_cs_size_neutral_residual_orthogonal_to_log_size():
    panel = _panel()
    out = G.evaluate(G.parse("CSSizeNeutral($x, $circ_mv)"), panel)
    s = np.log(panel["$circ_mv"])
    for dt in out.index:
        r = np.corrcoef(out.loc[dt], s.loc[dt])[0, 1]
        assert abs(r) < 1e-10
        # 残差截面均值为 0（回归含截距）
        assert abs(out.loc[dt].mean()) < 1e-10


def test_cs_size_neutral_total_mv_differs_from_circ_mv():
    """两种口径都可用，且结果不同（证明 $total_mv 无需另建兄弟算子）。"""
    panel = _panel()
    out_circ = G.evaluate(G.parse("CSSizeNeutral($x, $circ_mv)"), panel)
    out_total = G.evaluate(G.parse("CSSizeNeutral($x, $total_mv)"), panel)
    assert np.isfinite(out_total.to_numpy()).all()
    assert not np.allclose(out_circ.to_numpy(), out_total.to_numpy(), atol=1e-6)


def test_cs_size_neutral_differs_from_group_demean_and_joint():
    """三个算子语义必须互不相同：仅规模 / 仅行业 / 行业+规模联合。"""
    panel = _panel()
    only_size = G.evaluate(G.parse("CSSizeNeutral($x, $circ_mv)"), panel)
    only_ind = G.evaluate(G.parse("CSGroupDemean($x, $sw_l1)"), panel)
    joint = G.evaluate(G.parse("CSNeutral($x, $sw_l1)"), panel)
    assert not np.allclose(only_size.to_numpy(), only_ind.to_numpy(), atol=1e-6)
    assert not np.allclose(only_size.to_numpy(), joint.to_numpy(), atol=1e-6)


# ─────────────────────── 3. 边界与缺失语义 ───────────────────────


def test_cs_size_neutral_missing_or_nonpositive_size_is_nan():
    panel = _panel(rows=3)
    mv = panel["$circ_mv"].copy()
    mv.iloc[1, 0] = np.nan
    mv.iloc[2, 5] = -1.0
    panel["$circ_mv"] = mv
    out = G.evaluate(G.parse("CSSizeNeutral($x, $circ_mv)"), panel)
    assert np.isnan(out.iloc[1, 0])
    assert np.isnan(out.iloc[2, 5])
    assert np.isfinite(out.iloc[1, 1])


def test_cs_size_neutral_too_few_pairs_sets_row_nan():
    panel = _panel(rows=2)
    mv = panel["$circ_mv"].copy()
    mv.iloc[0, 2:] = np.nan  # 只剩两个有效样本对 → 不足 3
    panel["$circ_mv"] = mv
    out = G.evaluate(G.parse("CSSizeNeutral($x, $circ_mv)"), panel)
    assert np.isnan(out.iloc[0]).all()
    assert np.isfinite(out.iloc[1]).all()


def test_cs_size_neutral_degenerate_size_sets_row_nan():
    panel = _panel(rows=2)
    mv = panel["$circ_mv"].copy()
    mv.iloc[0] = mv.iloc[0, 0]
    panel["$circ_mv"] = mv
    out = G.evaluate(G.parse("CSSizeNeutral($x, $circ_mv)"), panel)
    assert np.isnan(out.iloc[0]).all()


# ─────────────────────── 4. 校验与后端路由 ───────────────────────


def test_cs_size_neutral_requires_size_field_as_second_arg():
    errs = G.validate(G.parse("CSSizeNeutral($close, $open)"))
    assert any("市值字段" in e for e in errs)
    errs_expr = G.validate(G.parse("CSSizeNeutral($close, Mean($close, 5))"))
    assert any("市值字段" in e for e in errs_expr)
    # 合法口径不报错
    assert not G.validate(G.parse("CSSizeNeutral($roe, $total_mv)"))


def test_cs_size_neutral_size_only_input_is_rejected():
    errs = G.validate(G.parse("CSSizeNeutral($circ_mv, $circ_mv)"))
    assert any("残差恒为 0" in e for e in errs)


def test_cs_size_neutral_log_domain_gate_and_backends():
    errs = G.validate(G.parse("Log(CSSizeNeutral($close, $circ_mv))"))
    assert any("Log 的参数是" in e for e in errs)
    node = G.parse("CSSizeNeutral($close, $circ_mv)")
    with __import__("pytest").raises(EA.BackendUnsupportedError):
        EA.QlibAdapter().compile(node)
    with __import__("pytest").raises(EA.BackendUnsupportedError):
        EA.sql_from_ast(node)


# ─────────────────────── 5. 空间与指纹不变 ───────────────────────


def test_search_space_unchanged_by_research_only_operator():
    """研究态算子不得改动搜索空间上界与指纹（这是本次拆分的前提）。

    2026-12-25 注册表补登 `$vwap` 使数值字段 27 → 28，快照随之更新：
    level1 3861 → 4004、total 208,683,189 → 224,428,204；
    指纹 7471bdd4186c → 5ebf163699d9（cs=True 4658167ff0cc → d73218aae2bf）。
    该算子本身仍未进生成器池，故"研究态算子不扩空间"的结论不变。
    """
    gen = GEN.Generator(fields=G.numeric_fields(), windows=G.DEFAULT_WINDOWS)
    universe = gen.estimate_universe_size()
    assert universe["level1"] == 4004
    assert universe["total"] == 224428204
    assert "CSSizeNeutral" not in GEN.generator_operators("cross_section")
    # 指纹随 cross_section 开关的两个既有取值保持不变
    assert G.search_space_version() == "5ebf163699d9"
    assert G.search_space_version(enable_cross_section=True) == "d73218aae2bf"


# ─────────────────────── 6. 别名语义与新算子文本往返 ───────────────────────


def test_industry_aliases_redirect_to_group_demean_not_joint():
    """WQ indneutralize 语义是纯行业中性：别名必须落到 CSGroupDemean。"""
    for alias in ("IndNeutral", "IndNeutralize", "CSIndNeutral",
                  "CSGroupNeutral", "GroupNeutralize"):
        assert G.canonical_op_name(alias) == "CSGroupDemean"
    panel = _panel()
    a = G.evaluate(G.parse("IndNeutralize($x, $sw_l1)"), panel)
    b = G.evaluate(G.parse("CSGroupDemean($x, $sw_l1)"), panel)
    np.testing.assert_allclose(a.to_numpy(), b.to_numpy(), atol=1e-12, rtol=0)


def test_ambiguous_neutralize_is_not_silently_mapped():
    """语义歧义的 Neutralize 不能静默折叠到任何一个中性化算子。"""
    assert G.canonical_op_name("Neutralize") == "Neutralize"
    errs = G.validate(G.parse("Neutralize($x, $sw_l1)"))
    assert any("未登记算子" in e for e in errs)


def test_size_aliases_and_text_roundtrip():
    for alias in ("SizeNeutral", "SizeNeutralize", "CSNeutralSize"):
        assert G.canonical_op_name(alias) == "CSSizeNeutral"
    raw = "CSSizeNeutral(Mean($close, 5), $total_mv)"
    node = G.parse(raw)
    assert node.op == "CSSizeNeutral"
    assert G.parse(G.to_qlib(node)) == node
    assert G.parse("cssizeneutral($close, $circ_mv)").op == "CSSizeNeutral"
