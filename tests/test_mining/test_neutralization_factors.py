"""中性化（行业/规模）算子与因子库中性化命名因子的回归测试。

覆盖三类：
1) 两个中性化算子的定义性质（行业内均值≈0、与 log 市值截面相关≈0）；
2) 因子库里以中性化命名的两个因子，表达式必须能被原生引擎解析并求值
   （IND_NEUT_MOM / ep_ind_neutral 历史上引用不存在字段与 CH 前缀，2026-12-25 已修正）；
3) 校验：只吃规模字段的表达式应被拒绝（残差恒为 0）。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

pytest.importorskip("qlworks.mining.grammar", reason="需要 qlworks 包可导入")
from qlworks.mining import grammar as G  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
LIB = ROOT / "factor_data" / "factor_library"


def _panel(n_dates=60, n_inst=20, seed=7):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2021-01-01", periods=n_dates)
    insts = [f"S{i:02d}" for i in range(n_inst)]
    close = pd.DataFrame(5 * np.exp(np.cumsum(rng.normal(0, 0.02, (n_dates, n_inst)), axis=0)),
                         index=dates, columns=insts)
    mv = pd.DataFrame(rng.lognormal(16, 0.7, (n_dates, n_inst)), index=dates, columns=insts)
    sw = pd.DataFrame(np.tile(np.arange(n_inst) % 4 + 1, (n_dates, 1)).astype(float),
                      index=dates, columns=insts)
    return {"$close": close, "$circ_mv": mv, "$pe_ttm": 10 + close * 0 + 1, "$sw_l1": sw}


def test_cs_neutral_zeroes_industry_mean():
    panel = _panel()
    out = G.evaluate(G.parse("CSNeutral($close, $sw_l1)"), panel)
    inds = panel["$sw_l1"].to_numpy(float)
    vals = out.to_numpy(float)
    for t in range(vals.shape[0]):
        for code in np.unique(inds[t]):
            m = inds[t] == code
            v = vals[t][m]
            if np.isfinite(v).sum() >= 2:
                assert abs(np.nanmean(v)) < 1e-8, "行业内均值未归零"


def test_cs_size_neutral_kills_size_exposure():
    panel = _panel()
    out = G.evaluate(G.parse("CSSizeNeutral($close, $circ_mv)"), panel)
    lmv = np.log(panel["$circ_mv"].to_numpy(float))
    vals = out.to_numpy(float)
    cors = []
    for t in range(vals.shape[0]):
        a, b = vals[t], lmv[t]
        ok = np.isfinite(a) & np.isfinite(b)
        if ok.sum() >= 5 and np.std(a[ok]) > 0 and np.std(b[ok]) > 0:
            cors.append(abs(np.corrcoef(a[ok], b[ok])[0, 1]))
    assert cors and np.median(cors) < 1e-8, "残差仍与规模相关"


def test_size_only_expression_is_rejected():
    errs = G.validate(G.parse("CSSizeNeutral($circ_mv, $circ_mv)"))
    assert any("残差恒为 0" in e for e in errs)


@pytest.mark.parametrize("filename,factor", [
    ("momentum_price_factors.yaml", "IND_NEUT_MOM"),
    ("value_factors.yaml", "ep_ind_neutral"),
])
def test_neutral_named_factors_parse_in_native_engine(filename, factor):
    """库内中性化命名的因子，其 qlib 表达式必须能被原生引擎解析（不得再引用不存在字段/CH 前缀）。"""
    data = yaml.safe_load((LIB / filename).read_text(encoding="utf-8", errors="ignore")) or {}
    hit = [f for f in (data.get("factors") or []) if f.get("name") == factor]
    assert hit, f"{filename} 里找不到 {factor}"
    expr = hit[0]["expression"]
    qlib_expr = str(expr.get("qlib") or "") if isinstance(expr, dict) else str(expr)
    node = G.parse(qlib_expr)          # 解析失败即本条测试失败
    assert "CS" in qlib_expr or "Ref" in qlib_expr
    assert G.fields_of(node)  # 必须至少引用一个登记字段
