"""Alpha 因子与国泰君安 191 原式一致性的护栏测试（2026-12-25）。

背景：
    对 momentum_price_factors.yaml 中 188 条 Alpha 因子做了逐条原式比对（审计脚本见
    workspace，报告见 docs/Alpha因子一致性核查_20261225.md），确证 5 条与研报原式不符：
    Alpha9（乘号写成除号、DELAY 项漏除 2）、Alpha101/Alpha123（比较项与 *-1 整体丢失）、
    Alpha159（HGIH 笔误 + 脏串导致不可解析）、Alpha190（表达式混入中文说明且 duckdb 段 ±1 偏差）。
    全部已按原式修正。

覆盖：
    1. 全库静态护栏：188 条 Alpha 的 qlib 段无中文、括号平衡、无被拆碎的脏记号；
    2. 5 条修正因子的关键结构断言（原式片段必须在位，退化式必须消失）；
    3. 语法护栏：5 条 qlib 段可被 qlworks grammar 解析；
    4. 语义护栏：Alpha159/Alpha190 用构造面板跑 duckdb 段，验证按原式计算。
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

LIB = Path(__file__).resolve().parents[2] / "factor_data" / "factor_library"
FIXED = ("Alpha9", "Alpha101", "Alpha123", "Alpha159", "Alpha190")


def _factors() -> list[dict]:
    """读取 momentum_price_factors.yaml 的因子列表。"""
    data = yaml.safe_load((LIB / "momentum_price_factors.yaml").read_text(encoding="utf-8")) or {}
    return data.get("factors") or []


def _alpha(name: str) -> dict:
    """按名称取单条 Alpha 因子条目。"""
    for item in _factors():
        if item.get("name") == name:
            return item
    pytest.fail(f"momentum_price_factors.yaml 中找不到 {name}")


def test_all_alpha_qlib_segments_are_clean():
    """全库护栏：Alpha 的 qlib 段不得含中文、括号必须平衡、不得有 HGIH/CL OSE/D ELAY 脏串。"""
    checked = 0
    for item in _factors():
        name = str(item.get("name") or "")
        if not name.startswith("Alpha"):
            continue
        expr = (item.get("expression") or {}).get("qlib") or ""
        assert not re.search(r"[\u4e00-\u9fff]", expr), f"{name} 的 qlib 段混入中文说明"
        assert expr.count("(") == expr.count(")"), f"{name} 的 qlib 段括号不平衡"
        assert not re.search(r"HGIH|CL\s+OSE|D\s+ELAY", expr), f"{name} 的 qlib 段含脏记号"
        checked += 1
    assert checked >= 180, f"实际只检查到 {checked} 条 Alpha，疑似 YAML 结构被改坏"


def test_alpha9_uses_multiply_and_half_lag():
    """Alpha9 原式为 (...)*(HIGH-LOW)/VOLUME 且 DELAY 项除以 2，历史版本把乘号写成除号。"""
    expr = _alpha("Alpha9")["expression"]["qlib"].replace(" ", "")
    assert "*($high-$low)/$volume" in expr
    assert "(Ref($high,1)+Ref($low,1))/2" in expr
    assert "/($high-$low)/$volume" not in expr


def test_alpha101_keeps_second_rank_and_negation():
    """Alpha101 原式是比较两个截面 RANK 后乘 -1，历史版本只剩前半截单调量。"""
    item = _alpha("Alpha101")["expression"]
    assert item["qlib"].count("CSRank(") == 4
    assert "*-1" in item["qlib"].replace(" ", "")
    assert "RANK() OVER (PARTITION BY trade_date" in item["duckdb"]
    assert "f3 IS NOT NULL AND f4 IS NOT NULL" in item["duckdb"]


def test_alpha123_keeps_second_rank_and_negation():
    """Alpha123 与 Alpha101 同类型：截面 RANK 比较 + 乘 -1 必须完整保留。"""
    item = _alpha("Alpha123")["expression"]
    assert item["qlib"].count("CSRank(") == 2
    assert "*-1" in item["qlib"].replace(" ", "")
    assert "RANK() OVER (PARTITION BY trade_date" in item["duckdb"]
    assert "CORR(low, volume)" in item["duckdb"]


def test_alpha159_is_parseable_and_uses_high():
    """Alpha159 研报原文 HGIH 为笔误，必须落成 $high，且 duckdb 段用 GREATEST(high, ...)。"""
    item = _alpha("Alpha159")["expression"]
    assert "HGIH" not in item["qlib"] and "$high" in item["qlib"]
    assert "GREATEST(high" in item["duckdb"] and "HGIH" not in item["duckdb"]


def test_alpha190_duckdb_uses_lag_term_minus_one():
    """Alpha190 第四阶段被加项应为 (ret - (pow-1))^2，历史版本写成 (ret-pow)-1，差 1。"""
    duck = _alpha("Alpha190")["expression"]["duckdb"].replace(" ", "")
    assert "(POWER((close/NULLIF(f2,0)),(1/NULLIF(20,0)))-1)" in duck
    assert "-1)-POWER(" not in duck


@pytest.mark.parametrize("name", FIXED)
def test_fixed_alpha_qlib_is_parseable(name):
    """5 条修正因子的 qlib 段必须能被 qlworks grammar 解析（此前 159/190 直接报解析错误）。"""
    grammar = pytest.importorskip("qlworks.mining.grammar")
    grammar.parse(_alpha(name)["expression"]["qlib"])


def _panel(periods: int = 40) -> pd.DataFrame:
    """构造单票面板：收盘价按 5% 上行/下行交替，保证 ret 有正有负。"""
    dates = pd.date_range("2026-01-01", periods=periods, freq="B")
    close = 10.0 * np.cumprod(np.where(np.arange(periods) % 3 == 0, 0.95, 1.05))
    return pd.DataFrame({
        "ts_code": "000001.SZ", "trade_date": dates,
        "high": close * 1.02, "low": close * 0.98, "close": close,
        "volume": 1e6, "vwap": close,
    })


def _run_duckdb(expr: str, panel: pd.DataFrame) -> pd.DataFrame:
    """在内存 DuckDB 上执行 duckdb 段表达式。"""
    duckdb = pytest.importorskip("duckdb")
    con = duckdb.connect()
    con.register("_raw", panel)
    return con.execute(expr).df().sort_values("trade_date")


def test_alpha159_duckdb_semantics():
    """Alpha159 语义核对：手算 6/12/24 日窗口的 (CLOSE-ΣMIN)/Σ(MAX-MIN) 加权后一致。"""
    panel = _panel()
    res = _run_duckdb(_alpha("Alpha159")["expression"]["duckdb"], panel)
    prev = panel["close"].shift(1)
    mn = np.minimum(panel["low"], prev)
    mx = np.maximum(panel["high"], prev)
    rng = mx - mn
    num = 0.0
    for w, cw in ((6, 12 * 24), (12, 6 * 24), (24, 6 * 24)):
        num = num + (panel["close"] - mn.rolling(w).sum()) / rng.rolling(w).sum() * cw
    expect = (num * 100 / (6 * 12 + 6 * 24 + 12 * 24)).iloc[-1]
    assert abs(float(res["value"].iloc[-1]) - float(expect)) < 1e-6


def test_alpha190_duckdb_semantics():
    """Alpha190 语义核对：末行应为 log((n1-1)*s1/(n2*s2))，用独立 pandas 复算校验。"""
    panel = _panel()
    res = _run_duckdb(_alpha("Alpha190")["expression"]["duckdb"], panel)
    ret = panel["close"].pct_change()
    thr = (panel["close"] / panel["close"].shift(19)) ** (1 / 20) - 1
    d = ret - thr
    # DuckDB 的 SUM(...) FILTER 会忽略 NULL，等价于 min_periods=1 的滚动求和
    n1 = (d > 0).rolling(20).sum()
    n2 = (d < 0).rolling(20).sum()
    s1 = (d ** 2).where(d < 0).rolling(20, min_periods=1).sum()
    s2 = (d ** 2).where(d > 0).rolling(20, min_periods=1).sum()
    expect = float(np.log((n1.iloc[-1] - 1) * s1.iloc[-1] / (n2.iloc[-1] * s2.iloc[-1])))
    assert abs(float(res["value"].iloc[-1]) - expect) < 1e-6
