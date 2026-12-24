"""CSNeutral（行业中性 + 规模中性）回归测试。

覆盖五件事：
① 注册表与采样池归属、隐式字段 $circ_mv 的声明；
② 求值语义与 FWL 等价性（残差对行业哑变量、log 市值正交，可手算对拍）；
③ 边界：单成员组、缺失市值、样本对不足、市值无变异；
④ 后端路由（Qlib/DuckDB 明确拒绝）与 fields_of 传导（生产取数必须带上市值）；
⑤ 文本往返与大小写别名折叠。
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


def _panel(rows: int = 6, cols: int = 6, seed: int = 11) -> dict[str, pd.DataFrame]:
    """构造宽表面板：x、log 市值同量级、两组行业编码各 3 只。"""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2022-01-03", periods=rows)
    names = [chr(ord("A") + i) for i in range(cols)]
    x = pd.DataFrame(rng.normal(0.0, 1.0, (rows, cols)), index=idx, columns=names)
    mv = pd.DataFrame(
        np.exp(rng.normal(9.0, 1.0, (rows, cols))), index=idx, columns=names
    )
    codes = [101, 101, 101, 202, 202, 202][:cols]
    grp = pd.DataFrame([codes] * rows, index=idx, columns=names, dtype=float)
    return {"$x": x, "$circ_mv": mv, "$sw_l1": grp}


def _fwl_reference(x: pd.DataFrame, mv: pd.DataFrame, grp: pd.DataFrame) -> pd.DataFrame:
    """参照实现：直接对 [行业哑变量, log 市值] 做截面 OLS 取残差（不优化，仅对拍）。"""
    s = np.log(mv)
    out = pd.DataFrame(np.nan, index=x.index, columns=x.columns)
    for dt in x.index:
        xv = x.loc[dt].to_numpy(dtype=float)
        sv = s.loc[dt].to_numpy(dtype=float)
        gv = grp.loc[dt].to_numpy(dtype=float)
        ok = np.isfinite(xv) & np.isfinite(sv) & np.isfinite(gv)
        if ok.sum() < 3:
            continue
        codes = sorted(set(gv[ok]))
        design = np.zeros((len(xv), len(codes) + 1))
        for j, code in enumerate(codes):
            design[:, j] = (gv == code).astype(float)
        design[:, -1] = np.where(np.isfinite(sv), sv, 0.0)
        use = ok[:, None] & np.ones_like(design, dtype=bool)
        design_u = design[ok]
        coef, *_ = np.linalg.lstsq(design_u, xv[ok], rcond=None)
        resid = xv - design @ coef
        out.loc[dt] = np.where(ok, resid, np.nan)
    return out


# ─────────────────────── 1. 注册表与隐式字段 ───────────────────────


def test_cs_neutral_spec_registered_native_only():
    spec = OS.get_operator_spec("CSNeutral")
    assert spec is not None
    assert spec.arity == 2
    assert spec.arg_types == ("series", "group")
    assert spec.category == "cross_section"
    assert spec.generator_group == "cross_section"
    # Qlib 表达式层没有行业+规模中性语义，DuckDB 无单条等价 SQL
    assert spec.qlib_supported is False
    assert spec.duckdb_support == "reject"
    # 隐式字段必须由规格声明，供 fields_of 供数
    assert spec.extra_fields == ("$circ_mv",)


def test_cs_neutral_in_group_ops_and_cross_section_universe():
    assert "CSNeutral" in G.CROSS_SECTION_OPS
    assert "CSNeutral" in G.GROUP_OPS


def test_fields_of_carries_implicit_size_field():
    node = G.parse("CSNeutral(Mean($close, 5), $sw_l1)")
    assert G.fields_of(node) == {"$close", "$sw_l1", "$circ_mv"}
    # 其余算子不带隐式字段，避免给取数侧凭空加列
    assert G.fields_of(G.parse("CSDemean($close)")) == {"$close"}


def test_size_only_input_is_rejected_as_degenerate():
    """输入本身是市值变换 → 规模中性化后残差恒为 0，校验层必须拦掉。"""
    errs = G.validate(G.parse("CSNeutral($circ_mv, $sw_l1)"))
    assert any("残差恒为 0" in e for e in errs)
    # 基本面输入不触发该门
    assert not any("残差恒为 0" in e for e in G.validate(G.parse("CSNeutral($roe, $sw_l1)")))
    assert G.is_size_only(G.parse("Mean($circ_mv, 5)"))


# ─────────────────────── 2. 求值语义 ───────────────────────


def test_cs_neutral_matches_fwl_reference():
    panel = _panel()
    node = G.parse("CSNeutral($x, $sw_l1)")
    out = G.evaluate(node, panel)
    ref = _fwl_reference(panel["$x"], panel["$circ_mv"], panel["$sw_l1"])
    assert out.shape == panel["$x"].shape
    assert np.isfinite(out.to_numpy()).all()
    np.testing.assert_allclose(out.to_numpy(), ref.to_numpy(), atol=1e-10, rtol=0)


def test_cs_neutral_residual_orthogonal_to_group_and_size():
    panel = _panel()
    out = G.evaluate(G.parse("CSNeutral($x, $sw_l1)"), panel)
    s = np.log(panel["$circ_mv"])
    grp = panel["$sw_l1"]
    for dt in out.index:
        # ① 残差与 log 市值截面相关系数应为 0（规模暴露被扣干净）
        r = np.corrcoef(out.loc[dt], s.loc[dt])[0, 1]
        assert abs(r) < 1e-10
        # ② 残差在每个行业组内求和为 0（行业暴露被扣干净）
        for code in sorted(set(grp.loc[dt])):
            cell = out.loc[dt].where(grp.loc[dt].eq(code)).sum()
            assert abs(cell) < 1e-9


def test_cs_neutral_is_not_group_demean():
    """CSGroupDemean 只扣行业；CSNeutral 还要扣规模，两者必须有数值差异。"""
    panel = _panel()
    out_neutral = G.evaluate(G.parse("CSNeutral($x, $sw_l1)"), panel)
    out_demean = G.evaluate(G.parse("CSGroupDemean($x, $sw_l1)"), panel)
    assert not np.allclose(out_neutral.to_numpy(), out_demean.to_numpy(), atol=1e-6)


# ─────────────────────── 3. 边界与缺失语义 ───────────────────────


def test_cs_neutral_single_member_group_is_nan():
    panel = _panel(rows=2, cols=6)
    grp = pd.DataFrame(
        [[101, 202, 303, 404, 505, 606]] * 2,
        index=panel["$sw_l1"].index,
        columns=panel["$sw_l1"].columns,
        dtype=float,
    )
    panel["$sw_l1"] = grp
    out = G.evaluate(G.parse("CSNeutral($x, $sw_l1)"), panel)
    assert out.to_numpy()[~np.isfinite(out.to_numpy())].size == out.size


def test_cs_neutral_missing_size_is_nan_not_filled():
    panel = _panel(rows=3, cols=6)
    mv = panel["$circ_mv"].copy()
    mv.iloc[1, 0] = np.nan
    mv.iloc[2, 5] = -1.0  # 非正市值 → log 定义域不成立
    panel["$circ_mv"] = mv
    out = G.evaluate(G.parse("CSNeutral($x, $sw_l1)"), panel)
    assert np.isnan(out.iloc[1, 0])
    assert np.isnan(out.iloc[2, 5])
    # 同一行其它样本仍可正常中性化
    assert np.isfinite(out.iloc[1, 1])


def test_cs_neutral_too_few_pairs_sets_row_nan():
    panel = _panel(rows=2, cols=6)
    mv = panel["$circ_mv"].copy()
    mv.iloc[0, 2:] = np.nan  # 只剩 A、B 两个有效样本对 → 不足 3，整行 NaN
    panel["$circ_mv"] = mv
    out = G.evaluate(G.parse("CSNeutral($x, $sw_l1)"), panel)
    assert np.isnan(out.iloc[0]).all()
    assert np.isfinite(out.iloc[1]).all()


def test_cs_neutral_degenerate_size_sets_row_nan():
    """当日市值无截面变异（全部同值）→ 分母为 0，整行 NaN。"""
    panel = _panel(rows=2, cols=6)
    mv = panel["$circ_mv"].copy()
    mv.iloc[0] = mv.iloc[0, 0]
    panel["$circ_mv"] = mv
    out = G.evaluate(G.parse("CSNeutral($x, $sw_l1)"), panel)
    assert np.isnan(out.iloc[0]).all()


def test_cs_neutral_requires_size_field_in_panel():
    panel = _panel()
    panel.pop("$circ_mv")
    with pytest.raises(ValueError, match="circ_mv"):
        G.evaluate(G.parse("CSNeutral($x, $sw_l1)"), panel)


# ─────────────────────── 4. 校验与后端路由 ───────────────────────


def test_cs_neutral_requires_categorical_group():
    errs = G.validate(G.parse("CSNeutral($close, $open)"))
    assert any("分组字段" in e for e in errs)


def test_cs_neutral_log_domain_gate():
    """残差可正可负 → Log 直接吃 CSNeutral 属定义域违规。"""
    errs = G.validate(G.parse("Log(CSNeutral($close, $sw_l1))"))
    assert any("Log 的参数是" in e for e in errs)


def test_backends_reject_cs_neutral():
    node = G.parse("CSNeutral($close, $sw_l1)")
    with pytest.raises(EA.BackendUnsupportedError):
        EA.QlibAdapter().compile(node)
    with pytest.raises(EA.BackendUnsupportedError):
        EA.sql_from_ast(node)
    assert EA.AdapterRegistry().native_only(node) is True


# ─────────────────────── 5. 文本往返与别名 ───────────────────────


def test_cs_neutral_text_roundtrip_and_case_folding():
    raw = "CSNeutral(Mean($close, 5), $sw_l1)"
    node = G.parse(raw)
    assert node.op == "CSNeutral"
    assert G.parse(G.to_qlib(node)) == node
    # 大小写与常见写法变体折叠到权威名
    assert G.parse("csneutral($close, $sw_l1)").op == "CSNeutral"
    assert G.parse("CSNEUTRAL($close, $sw_l1)").op == "CSNeutral"
    # [2026-12-25] 行业中性别名折叠到 CSGroupDemean（WQ indneutralize 语义），
    # 不再折叠到含规模回归的 CSNeutral
    assert G.canonical_op_name("IndNeutral") == "CSGroupDemean"
    assert G.canonical_op_name("Neutralize") == "Neutralize"


def test_cs_neutral_dim_passthrough():
    """残差化不改变单位：量纲应从第一个参数透传，而不是退化成 ratio。"""
    reg = G.load_registry()
    price_node = G.parse("CSNeutral($close, $sw_l1)").args[0]
    assert G._dim_of(G.parse("CSNeutral($close, $sw_l1)"), reg) == G._dim_of(price_node, reg)
