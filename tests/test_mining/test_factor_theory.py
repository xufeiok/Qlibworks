"""因子"经济含义"初稿生成的回归测试。

覆盖：结构翻译（数据面/加工链/信号读数）、不同结构产出不同文案、
不可解析表达式降级、bridge 写入资产的 logic.theory 不再是占位话术。
"""

import pytest

from qlworks.mining import grammar as G
from qlworks.mining import theory as T


def test_theory_mentions_data_chain_and_signal():
    """标准形态：必须交代数据面、加工链与信号读数三段。"""
    text = T.describe_theory_expr("Mean(Delta($close, 5), 10)")
    assert "数据面：收盘价" in text
    assert "5 日差分" in text
    assert "10 日滚动均值" in text
    assert "信号读数" in text


def test_theory_cross_section_signal_kind():
    """横截面算子的信号读数要说明是"当日横截面相对位置"。"""
    text = T.describe_theory_expr("CSRank($close)")
    assert "横截面" in text
    assert "相对位置" in text


def test_theory_differs_by_structure():
    """不同结构不能生成同一段话术。"""
    a = T.describe_theory_expr("Mean($volume, 20)")
    b = T.describe_theory_expr("Std($close, 60)")
    assert a != b
    assert "成交量" in a and "波动率" in b


def test_theory_chain_order_and_no_placeholder_tokens():
    """加工链按"原始数据 → 最终信号"的顺序展开，且不残留 {f}/{w} 占位符。"""
    text = T.describe_theory_expr("CSRank(Mean(Delta($close, 5), 10))")
    assert "{f}" not in text and "{w}" not in text
    # 内层（5 日差分）应出现在外层（横截面排名）之前
    assert text.index("5 日差分") < text.index("横截面")
    assert text.index("10 日滚动均值") < text.index("横截面")


def test_theory_degrades_on_bad_input():
    """空串与语法错误返回空串，不抛异常；纯字段表达式只给数据面一句。"""
    assert T.describe_theory_expr("") == ""
    assert T.describe_theory_expr("Mean($close") == ""
    bare = T.describe_theory(G.parse("$close"))
    assert bare == "数据面：收盘价。"
    assert "加工链" not in bare


def test_bridge_asset_theory_is_not_placeholder():
    """bridge 写入的资产 theory 必须是有结构内容的初稿，且保留溯源标注。"""
    from qlworks.mining import bridge as B

    node = G.parse("Mean(Delta($close, 5), 10)")
    entries = B.build_entries([{
        "fingerprint": G.fingerprint(node),
        "node": node,
        "ic": 0.03,
        "icir": 0.4,
        "win_rate": 0.5,
        "coverage": 0.9,
    }], engine="gp")
    theory = entries[0]["logic"]["theory"]
    assert "待人工补经济含义" not in theory
    assert "收盘价" in theory
    assert "gp" in theory
    assert "转正前需人工复核" in theory


def test_factor_store_theory_draft_helper():
    """factor_store 的表达式初稿：有表达式给结构翻译，无表达式给溯源句。"""
    from qlworks.evaluation.factor_store import _theory_draft_from_expr

    text = _theory_draft_from_expr("CSRank(Mean($close, 20))", "random")
    assert "收盘价" in text and "random" in text
    empty = _theory_draft_from_expr("", "random")
    assert "表达式缺失" in empty
    bad = _theory_draft_from_expr("Mean($close", "random")
    assert "结构未识别" in bad
