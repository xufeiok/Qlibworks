"""字段注册表 $vwap 登记的回归测试。

覆盖：注册表含 $vwap 且被当作数值字段；维度为 price；搜索空间版本随字段池变化。
"""
from __future__ import annotations

import pytest

pytest.importorskip("qlworks.mining.grammar", reason="需要 qlworks 包可导入")
from qlworks.mining import grammar as G  # noqa: E402


def test_vwap_registered_and_numeric():
    reg = G.load_registry()
    assert "$vwap" in reg, "注册表缺 $vwap"
    meta = reg["$vwap"]
    assert meta.is_categorical is False
    assert meta.available is True
    assert meta.dim == "price"
    assert meta.freq == "d"
    assert "$vwap" in set(G.numeric_fields()), "$vwap 必须进数值字段池"


def test_vwap_expression_parses_and_has_no_field_error():
    node = G.parse("($vwap - $close) / $close")
    assert G.fields_of(node) == {"$vwap", "$close"}
    errors = G.validate(node)
    assert not any("未登记字段" in e for e in errors), errors


def test_search_space_version_reflects_vwap():
    """字段池变化必须改变搜索空间版本（否则账本会把两个假设空间混为一谈）。"""
    reg = G.load_registry()
    with_vwap = G.search_space_version()
    without = G.search_space_version(fields=[f for f in reg if f != "$vwap"])
    assert with_vwap != without
