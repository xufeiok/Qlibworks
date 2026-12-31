# -*- coding: utf-8 -*-
"""watchlist_shadow 纯逻辑单元测试：缓存签名与候补清单加载。

验证方式: pytest tests/test_mining/test_watchlist_shadow.py -q
"""

from scripts.mining.watchlist_shadow import _oos_sig, load_watchlist


def test_oos_sig_确定性():
    """同输入签名一致；表达式/周期/终点任一变化签名变化。"""
    a = _oos_sig("Rank($close)", 5, "2026-12-30")
    assert a == _oos_sig("Rank($close)", 5, "2026-12-30")
    assert a != _oos_sig("Rank($volume)", 5, "2026-12-30")
    assert a != _oos_sig("Rank($close)", 20, "2026-12-30")
    assert a != _oos_sig("Rank($close)", 5, "2026-12-31")


def test_load_watchlist_字段齐全():
    """真实候选池加载：M_ 候补均带表达式/正周期/家族。"""
    items = load_watchlist()
    assert items, "候选池 watchlist 应非空"
    for it in items:
        assert it["name"].startswith("M_")
        assert it["expression"]
        assert int(it["horizon"]) > 0
        assert it["family"]
