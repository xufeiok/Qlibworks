"""legacy 算子别名与单参 Rank 的护栏测试（2026-12-26）。

背景：
    因子库 415 条中曾有一批"结构性不可算"：35 条因单参 Rank(x) 报
    IndexError（tuple index out of range），25 条因沿用研报/通达信历史算子名
    （Ts_Max / Ts_Min / Ts_Rank / MA / SMEAN / SUMAC / REGBETA / HIGHDAY / LOWDAY）
    报"求值器未登记算子"。
    本轮做两件事：① 把库内单参 Rank(x) 改写为 CSRank(x)（duckdb 段本就是
    PERCENT_RANK()/RANK() OVER (PARTITION BY trade_date)，截面口径一致）；
    ② 在 grammar.FUNC_ALIASES 里折叠语义逐点等价的历史算子名。

覆盖：
    1. 别名折叠：Ts_Max/Ts_Min/Ts_Rank/MA/SMEAN 解析成权威算子名；
    2. 别名数值等价：折叠前后 evaluate 结果逐位一致；
    3. 刻意不折叠：HIGHDAY/LOWDAY/SUMAC/REGBETA/Neutralize 仍在别名表之外；
    4. 单参 Rank 报错信息可读（不再抛出 IndexError）；
    5. 库内静态护栏：momentum_price_factors.yaml 的 qlib 段不再出现单参 Rank(。
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

LIB = Path(__file__).resolve().parents[2] / "factor_data" / "factor_library"


def _panel() -> dict:
    """构造 4 只票 6 个交易日的价格面板，用于等价比对。"""
    idx = pd.date_range("2023-01-02", periods=6, freq="B")
    cols = ["000001.SZ", "000002.SZ", "600000.SH", "600519.SH"]
    rng = np.random.default_rng(20261226)
    close = pd.DataFrame(
        10.0 + np.cumsum(rng.normal(0, 0.5, (6, 4)), axis=0), index=idx, columns=cols
    )
    volume = pd.DataFrame(
        rng.integers(1_000_000, 5_000_000, (6, 4)).astype(float), index=idx, columns=cols
    )
    return {"$close": close, "$volume": volume}


def _wrap_block(text: str, start: int) -> str:
    """取出从 start 处 `(` 起的一对括号内的完整片段（含括号）。"""
    depth = 0
    for j in range(start, len(text)):
        if text[j] == "(":
            depth += 1
        elif text[j] == ")":
            depth -= 1
            if depth == 0:
                return text[start : j + 1]
    return text[start:]


def _single_arg_rank_calls(expr: str) -> list[str]:
    """返回表达式里所有单参 Rank(…) 调用的原文。"""
    hits = []
    for m in re.finditer(r"(?<![A-Za-z0-9_])Rank\(", expr):
        seg = _wrap_block(expr, m.end() - 1)
        inner = seg[1:-1]
        # 只数顶层逗号
        depth = 0
        commas = 0
        for c in inner:
            if c == "(":
                depth += 1
            elif c == ")":
                depth -= 1
            elif c == "," and depth == 0:
                commas += 1
        if commas == 0:
            hits.append(seg)
    return hits


@pytest.mark.parametrize(
    ("legacy", "canonical"),
    [
        ("Ts_Max($close,5)", "Max($close,5)"),
        ("Ts_Min($high,9)", "Min($high,9)"),
        ("Ts_Rank($volume,5)", "Rank($volume,5)"),
        ("MA($close,12)", "Mean($close,12)"),
        ("SMEAN($close,12,1)", "Sma($close,12,1)"),
    ],
)
def test_legacy_alias_parses_to_canonical(legacy: str, canonical: str) -> None:
    """历史算子名应折叠到权威算子名，AST 一致。"""
    from qlworks.mining import grammar as G

    assert G.parse(legacy) == G.parse(canonical)


@pytest.mark.parametrize(
    "expr",
    ["Ts_Max($close,5)", "Ts_Min($close,5)", "Ts_Rank($close,5)", "MA($close,5)",
     "SMEAN($close,5,1)"],
)
def test_legacy_alias_values_identical(expr: str) -> None:
    """折叠后求值结果与权威写法逐位一致（别名只改名字，不改口径）。"""
    from qlworks.mining import grammar as G

    panel = _panel()
    alias_wide = G.evaluate(G.parse(expr), panel)
    canonical = re.sub(r"^\w+", lambda m: {"Ts_Max": "Max", "Ts_Min": "Min",
                                           "Ts_Rank": "Rank", "MA": "Mean",
                                           "SMEAN": "Sma"}[m.group(0)], expr)
    base_wide = G.evaluate(G.parse(canonical), panel)
    pd.testing.assert_frame_equal(alias_wide, base_wide)


@pytest.mark.parametrize("name", ["HIGHDAY", "LOWDAY", "SUMAC", "REGBETA", "Neutralize"])
def test_ambiguous_legacy_names_not_aliased(name: str) -> None:
    """语义不确定的历史写法不得静默折叠（HIGHDAY 与 IdxMax 差一个反向）。"""
    from qlworks.mining import grammar as G

    assert name not in G.FUNC_ALIASES


def test_single_arg_rank_raises_readable_error() -> None:
    """单参 Rank 应报"需要 (x, 窗口)"并提示 CSRank，而不是 IndexError。"""
    from qlworks.mining import grammar as G

    node = G.parse("Rank($close)")
    with pytest.raises(ValueError) as exc:
        G.evaluate(node, _panel())
    msg = str(exc.value)
    assert "CSRank" in msg
    assert "两个参数" in msg


def test_csrank_is_cross_section_percentile() -> None:
    """CSRank(x) 是逐日截面百分位，与 duckdb 的 PERCENT_RANK 同口径。"""
    from qlworks.mining import grammar as G

    panel = _panel()
    wide = G.evaluate(G.parse("CSRank($close)"), panel)
    ref = panel["$close"].rank(axis=1, pct=True)
    pd.testing.assert_frame_equal(wide, ref)


def test_library_has_no_single_arg_rank() -> None:
    """库内 qlib 段不得再出现单参 Rank(（rank 需 (x, 窗口)，截面请写 CSRank）。"""
    data = yaml.safe_load((LIB / "momentum_price_factors.yaml").read_text(encoding="utf-8")) or {}
    offenders = []
    for item in data.get("factors") or []:
        expr = ((item.get("expression") or {}).get("qlib") or "")
        if _single_arg_rank_calls(expr):
            offenders.append(item.get("name"))
    assert not offenders, f"仍有单参 Rank: {offenders}"


def test_library_legacy_names_resolve() -> None:
    """库内仍在用的历史算子名都能被 grammar 折叠（不允许未登记算子残留）。"""
    from qlworks.mining import grammar as G

    legacy_re = re.compile(
        r"(?<![A-Za-z0-9_])(Ts_Max|Ts_Min|Ts_Rank|MA|SMEAN)\(")
    data = yaml.safe_load((LIB / "momentum_price_factors.yaml").read_text(encoding="utf-8")) or {}
    checked = 0
    skipped = 0
    for item in data.get("factors") or []:
        expr = ((item.get("expression") or {}).get("qlib") or "")
        if not legacy_re.search(expr):
            continue
        try:
            node = G.parse(expr)      # 解析即完成别名归一
        except G.ParseError:
            # 库内另有一批与别名无关的解析残缺（如 `|` 逻辑或、&BANCHMARK 脏记号），
            # 属独立问题，此处只保证"别名本身不再导致未登记算子"。
            skipped += 1
            continue
        msgs = G.validate(node)
        # 库内另有窗口白名单/深度等搜索空间限制，属预期；这里只要求"别名本身"
        # 不再引发未登记算子（别名折叠后应变成 Max/Min/Rank/Mean/Sma）。
        bad = [m for m in msgs if m.startswith("未登记算子")
               and any(k in m for k in ("Ts_Max", "Ts_Min", "Ts_Rank", "MA", "SMEAN"))]
        assert not bad, f"{item.get('name')}: {bad}"
        checked += 1
    assert checked >= 5, f"覆盖不足（checked={checked}, skipped={skipped}）"
