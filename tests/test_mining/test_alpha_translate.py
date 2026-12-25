"""legacy alpha 书写法翻译器的映射测试。

覆盖 `qlworks.mining.legacy_alpha` 的机械映射规则：幂、比较、逻辑、元素级乘除、
时序别名、截面 Rank 折叠、隐式乘法，以及必须拒绝的内联变量/外部数据/残缺式。
"""
from __future__ import annotations

import pytest

pytest.importorskip("qlworks.mining.grammar", reason="需要 qlworks 包可导入")
from qlworks.mining import grammar as G  # noqa: E402
from qlworks.mining.legacy_alpha import LegacyAlphaError, translate  # noqa: E402


def test_power_and_sqrt():
    assert translate("($high*$low)^0.5") == "Sqrt(($high * $low))"
    assert translate("($close)^2") == "Power(($close), 2)"


def test_comparison_and_logic():
    assert translate("$close == Ref($close,1)") == "Eq($close, Ref($close, 1))"
    assert translate("$close > $open && $volume > 0") == "And(Gt($close, $open), Gt($volume, 0))"
    assert translate("$close < $open & $close >= 0") == "And(Lt($close, $open), Ge($close, 0))"
    assert translate("($close > $open) | ($volume > 0)") == \
        "Or((Gt($close, $open)), (Gt($volume, 0)))"


def test_elementwise_operators():
    assert translate("($close-$low)./($high-$low)") == "($close - $low) / ($high - $low)"
    assert translate("$volume.*$close") == "$volume * $close"


def test_ts_alias_and_cross_section_rank():
    assert translate("Ts_Rank($volume,10)") == "Rank($volume, 10)"
    assert translate("Rank($close)") == "CSRank($close)"
    assert translate("Ts_Min($open,12)") == "Min($open, 12)"
    assert translate("Decaylinear($volume,9)") == "DecayLinear($volume, 9)"
    assert translate("Count($close>$open,50)") == "CountIf(Gt($close, $open), 50)"


def test_volume_alias_and_trailing_semicolon():
    assert translate("3*Sma(VOL,13,2);") == "3 * Sma($volume, 13, 2)"


def test_implicit_multiplication():
    assert translate("Rank(($close-Max($close,5)))Rank(Corr($close,$volume,5))") == \
        "CSRank(($close - Max($close, 5))) * CSRank(Corr($close, $volume, 5))"
    assert translate("($close)(1-Rank($close))") == "($close) * (1 - CSRank($close))"


@pytest.mark.parametrize("expr", [
    "If(Sum(DTM,20)>Sum(DBM,20), 1, 0)",          # 内联变量
    "REGBETA($close,SEQUENCE,20)",                 # 非本项目算子
    "If($close>Ref($close,1), 1*SELF, SELF)",      # 递归
    "Count($close>$open&&BANCHMARKINDEXCLOSE<1,50)",  # 外部指数数据
    "(公式有部分缺失 有调整) Log($close)",           # 含中文说明
])
def test_rejects_untranslatable(expr):
    with pytest.raises(LegacyAlphaError):
        translate(expr)


def test_translated_output_is_parseable():
    """翻译产物必须能交给原生解析器（映射规则本身不能产出非法语法）。"""
    out = translate("Rank(($close-Max($close,5)))^2")
    node = G.parse(out)
    assert G.fields_of(node) == {"$close"}
