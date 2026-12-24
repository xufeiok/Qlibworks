"""算子释义查表：把一条因子表达式解释成"用了哪些算子、每个怎么算"。

报告、CLI 与前端只需要一个入口：``describe_expression(expr)``。释义内容来自
``operator_spec.describe_operator``，与求值实现同源，不在本模块重复维护文案。

入参/出参/边界见各函数 docstring。
"""

from __future__ import annotations

from typing import Dict, List

from . import grammar as G
from .operator_spec import describe_operator


def _walk_ops(node: G.Node, out: List[str]) -> None:
    """深度优先收集算子名（先序，重复名只留首次出现）。

    入参:
        node: 任意 AST 节点；out: 累加结果的列表（原地修改）。
    出参:
        无（结果写入 out）。
    边界:
        字段节点与常量节点没有算子名，直接跳过；同一算子在不同分支复用只计一次。
    注意:
        先序顺序让"外层算子在前"，与表达式阅读顺序一致，便于报告按写法展示。
    """
    if node.op:
        if node.op not in out:
            out.append(node.op)
    for arg in node.args:
        _walk_ops(arg, out)


def ops_of_expression(expr: str) -> List[str]:
    """解析表达式并返回其中出现的算子名列表。

    入参:
        expr: qlib 风格表达式文本，例如 ``Mean(Delta($close, 5), 10)``。
    出参:
        先序去重的算子名列表；表达式不含算子（纯字段或常量）时返回空列表。
    边界:
        空串、语法错误一律返回空列表，不抛异常——报告属于展示层，
        表达式不可解析时应降级为"不展示算子段"，而不是让整份报告生成失败。
        算子名是否在注册表里不在本层校验：未知算子照原样返回，由
        ``describe_expression`` 跳过（grammar.parse 只做语法，不做名字校验）。
        别名会被规范化，例如 ``Add(a,b)`` 返回 ``"+"``。
    注意:
        解析失败不回显错误原因；需要诊断报错请直接调用 ``grammar.parse``。
    """
    text = (expr or "").strip()
    if not text:
        return []
    try:
        node = G.parse(text)
    except Exception:
        return []
    out: List[str] = []
    _walk_ops(node, out)
    return out


def describe_expression(expr: str) -> List[Dict[str, object]]:
    """返回表达式中各算子的释义条目，供报告表格直接渲染。

    入参:
        expr: qlib 风格表达式文本。
    出参:
        条目列表，每项为 ``describe_operator`` 的字典（键含 name/formula/note/
        category/generator_group/qlib_supported/duckdb_support/complexity_cost）；
        顺序同 ``ops_of_expression``。
    边界:
        表达式不可解析时返回空列表；已解析但某算子未登记释义时该算子被跳过
        （正常构建下 70 个算子全部登记，不会出现跳过）。
    注意:
        返回的是字典副本，调用方可安全增删键，不影响全局规格。
    """
    items: List[Dict[str, object]] = []
    for name in ops_of_expression(expr):
        info = describe_operator(name)
        if info:
            items.append(dict(info))
    return items
