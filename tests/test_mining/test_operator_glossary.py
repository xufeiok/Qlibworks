"""算子释义查表与报告接线的回归测试。

覆盖：表达式→算子列表（先序去重）、释义条目与 spec 同源、不可解析表达式降级、
报告"本因子用到的算子"段落渲染与空输入不占版面。
"""

import pandas as pd  # noqa: F401  # report_generator 依赖 pandas

import pytest

from qlworks.mining import operator_glossary as OG
from qlworks.mining import operator_spec as OS


def test_ops_of_expression_preorder_unique():
    """嵌套表达式按先序给出算子，同一算子跨分支复用只计一次。"""
    ops = OG.ops_of_expression("Mean(Delta($close, 5), 10)")
    assert ops == ["Mean", "Delta"]


def test_ops_of_expression_dedupes_repeated_op():
    """同一算子在两处出现时只保留首次位置（Add 规范化为中缀 `+`）。"""
    ops = OG.ops_of_expression("Add(Mean($close, 5), Mean($volume, 10))")
    assert ops == ["+", "Mean"]


def test_pure_field_expression_has_no_ops():
    """只有字段/常量的表达式没有算子，返回空列表。"""
    assert OG.ops_of_expression("$close") == []
    assert OG.ops_of_expression("20") == []


@pytest.mark.parametrize("bad", ["", "   ", "Mean($close", "((("])
def test_unparsable_expression_degrades_to_empty(bad):
    """空串、括号不闭合要降级为空列表，不抛异常。"""
    assert OG.ops_of_expression(bad) == []
    assert OG.describe_expression(bad) == []


def test_unknown_op_survives_parse_but_is_skipped_in_describe():
    """语法解析不校验算子名：未知算子能解析出名字，但释义查表跳过它。"""
    assert OG.ops_of_expression("UnknownOp($close, 5)") == ["UnknownOp"]
    assert OG.describe_expression("UnknownOp($close, 5)") == []


def test_describe_expression_matches_spec():
    """释义条目必须与 describe_operator 同源，公式与口径都非空。"""
    items = OG.describe_expression("CSRank(Mean($close, 20))")
    assert [it["name"] for it in items] == ["CSRank", "Mean"]
    for it in items:
        spec = OS.describe_operator(it["name"])
        assert spec is not None
        assert it["formula"] == spec["formula"]
        assert it["note"] == spec["note"]
        assert it["formula"] and it["note"]


def test_report_operator_section_renders_and_degrades():
    """报告段落：有表达式时渲染算子表，空表达式返回空串不占版面。"""
    from qlworks.evaluation.report_generator import FactorReportGenerator

    gen = FactorReportGenerator("t_factor", ".")
    html = gen._operator_guide_section("Mean(Delta($close, 5), 10)")
    assert "<details" in html
    assert "Delta" in html and "Mean" in html
    # 口径列必须真的带上说明，而不是空单元格
    assert "口径与注意" in html

    assert gen._operator_guide_section("") == ""
    assert gen._operator_guide_section(None) == ""
    assert gen._operator_guide_section("Mean($close") == ""
