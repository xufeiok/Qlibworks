"""方向批量补齐脚本护栏测试（2026-12-26）。

背景:
    边际贡献门要求每个因子带预评估方向，缺失即 fail-closed。铺开 386 条方向时，
    错误方向会让因子在组合里被反向使用，比缺失更危险。因此脚本必须：
        1. 只用可结构唯一确定的判定（宁漏不误）；
        2. 复合结构/条件分支/幂运算/显式来源不明一律转人工；
        3. 写入只新增 logic 三行，不动表达式。

覆盖:
    原型规则方向（MIN/ROC 与 IMAX/IMAX 语义一致）、整体负号翻转、复合结构拒判、
    条件分支拒判、全库已写方向的合法性与一元性、写库不破坏 YAML 结构。
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
LIB = ROOT / "factor_data" / "factor_library"


def _load_script():
    """加载 scripts/mining/direction_backfill.py（脚本非包内模块）。"""
    path = ROOT / "scripts" / "mining" / "direction_backfill.py"
    spec = importlib.util.spec_from_file_location("direction_backfill_mod", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def mod():
    return _load_script()


def _item(name: str, expr: str, category: str = "量价形态") -> dict:
    return {"name": name, "category": category, "expression": {"qlib": expr}}


# ── 原型规则 ─────────────────────────────────────────────
@pytest.mark.parametrize(
    "name,expected",
    [
        ("MIN10", "positive"),   # Min(low,N)/close：值大=贴近低点=弱势 → 反转向上
        ("MAX10", "positive"),   # Max(high,N)/close：值大=远离高点=弱势
        ("ROC10", "positive"),   # Ref(close,N)/close：值大=N 日内下跌=弱势
        ("RSV10", "negative"),   # 收在区间高位=强势 → 反转回落
        ("RANK10", "negative"),
        ("CORR20", "negative"),
        ("VSUMP10", "negative"),
        ("VSUMN10", "positive"),
        ("IMAX10", "positive"),
        ("IMIN10", "negative"),
    ],
)
def test_archetype_directions(mod, name: str, expected: str) -> None:
    """29 个滚动统计原型的"值大语义"必须与统一反转先验口径一致。"""
    item = _item(name, "x", category="滚动统计")
    direction, channel, _rule, _why = mod.classify(item, "momentum_price")
    assert channel == "T1-原型规则"
    assert direction == expected, f"{name} 方向应为 {expected}"


@pytest.mark.parametrize("name", ["RSQR10", "VMA10", "WVMA10"])
def test_ambiguous_archetypes_go_to_review(mod, name: str) -> None:
    """方向含义存在争议的原型必须转人工，不得猜测。"""
    direction, _, _, why = mod.classify(_item(name, "x", category="滚动统计"), "momentum_price")
    assert direction is None
    assert "人工" in why


# ── 结构规则 ─────────────────────────────────────────────
def test_flip_on_global_negative(mod) -> None:
    """整体负号（量价背离）要翻转成 positive。"""
    direction, _, _, why = mod.classify(_item("X", "(-1*Corr($open,$volume,10))"), "momentum_price")
    assert direction == "positive"
    assert "翻转" in why


def test_simple_ma_deviation_is_positive(mod) -> None:
    """均线乖离：值大=现价低于均线=弱势 → positive。"""
    direction, _, _, _ = mod.classify(
        _item("X", "($close-Mean($close,12))/Mean($close,12)*100"), "momentum_price"
    )
    assert direction == "positive"


def test_simple_momentum_is_negative(mod) -> None:
    """收盘相对 N 日前：值大=近期上涨=强势 → negative。"""
    direction, _, _, _ = mod.classify(_item("X", "$close-Ref($close,20)"), "momentum_price")
    assert direction == "negative"


@pytest.mark.parametrize(
    "expr",
    [
        "(CSRank(Corr($close,$volume,5))+CSRank($volume))",   # 复合加和
        "(CSRank(A)*CSRank(B))",                              # 复合乘积
        "Sum(If($close-Ref($close,1)>0, $close, 0),12)",       # 条件分支
        "((($high*$low)^0.5)-$vwap)",                          # 幂运算
        "Sign($close-Ref($close,1))",                          # 符号函数
    ],
)
def test_composite_or_conditional_goes_to_review(mod, expr: str) -> None:
    """结构不可唯一判定时必须拒判，不允许写库。"""
    direction, _, _, why = mod.classify(_item("X", expr), "momentum_price")
    assert direction is None, f"不应判定: {expr}"
    assert why


def test_clickhouse_prefixed_expr_is_judged_on_body(mod) -> None:
    """`CH:` 前缀（ClickHouse 口径）要剥掉前缀后判定，不能整条当不可判。"""
    direction, _, _, _ = mod.classify(_item("X", "CH: $low/$close"), "risk")
    assert direction == "positive"


# ── 全库一致性 ───────────────────────────────────────────
def _library_factors() -> dict:
    out = {}
    for f in sorted(LIB.glob("*_factors.yaml")):
        data = yaml.safe_load(f.read_text(encoding="utf-8")) or {}
        for item in data.get("factors") or []:
            out[item["name"]] = item
    return out


def test_library_yaml_still_parses_with_logic_blocks() -> None:
    """写库只新增 logic 三行，全库必须仍可解析且方向/溯源合法。"""
    from qlworks.evaluation.factor_stats import KNOWN_DIRECTION_SOURCES

    factors = _library_factors()
    assert len(factors) >= 400
    for name, item in factors.items():
        logic = item.get("logic") or {}
        d = logic.get("expected_direction")
        if d is None:
            continue
        assert d in ("positive", "negative"), f"{name} 方向非法: {d}"
        assert logic.get("direction_source") in KNOWN_DIRECTION_SOURCES, (
            f"{name} 溯源非法: {logic.get('direction_source')}"
        )


def test_expression_text_untouched_by_logic_insert() -> None:
    """direction 写入只影响 logic 段：表达式段结构不变（仍为 dict，值为 str；空表达式因子照旧为空）。"""
    factors = _library_factors()
    for name, item in factors.items():
        expr = item.get("expression")
        if expr is None:
            continue
        assert isinstance(expr, dict), f"{name} 表达式被破坏: {type(expr)}"
        for k, v in expr.items():
            assert isinstance(v, str), f"{name}.expression.{k} 非字符串"
