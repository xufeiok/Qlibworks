"""Alpha75 公式修正的护栏与语义单测。

背景（2026-12-25）：
    momentum_price_factors.yaml 里的 Alpha75 曾被导入成 Count($close<$open,50)/Count($close<$open,50)，
    分子分母同一条件 → 恒等于 1.0，零信息量；duckdb 段只是"DuckDB暂未实现"占位。
    现按国泰君安原式还原（DolphinDB gtjaAlpha75 实现同源）：
        COUNT(CLOSE>OPEN & BANCHMARKINDEXCLOSE<BANCHMARKINDEXOPEN,50) / COUNT(BANCHMARKINDEXCLOSE<BANCHMARKINDEXOPEN,50)

覆盖：
    1. YAML 静态结构：qlib 段为原式留档、duckdb 段引用 benchmark_close/benchmark_open 且已防零除；
    2. 语义数值：用构造面板跑 duckdb 段，验证"指数下跌日中个股收涨的比例"口径正确；
    3. 退化防护：分母为 0（窗口内指数全涨）时返回 NULL，不返回 1.0。
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
import yaml

LIB = Path(__file__).resolve().parents[2] / "factor_data" / "factor_library"


def _alpha75() -> dict:
    """从家族 YAML 读取 Alpha75 条目。"""
    data = yaml.safe_load((LIB / "momentum_price_factors.yaml").read_text(encoding="utf-8")) or {}
    for item in data.get("factors") or []:
        if item.get("name") == "Alpha75":
            return item
    pytest.fail("momentum_price_factors.yaml 中找不到 Alpha75")


def test_qlib_segment_is_original_formula():
    """qlib 段必须保留国泰君安原式（含基准指数），且不得再是分子分母同条件的退化式。"""
    expr = _alpha75()["expression"]["qlib"]
    assert "BANCHMARKINDEXCLOSE" in expr and "BANCHMARKINDEXOPEN" in expr
    assert "Count($close<$open,50)/Count($close<$open,50)" not in expr
    assert "$close>$open" in expr.replace(" ", "")


def test_duckdb_segment_uses_benchmark_columns():
    """duckdb 段必须真正实现：引用面板基准列、按 50 行窗口计数、且用 NULLIF 防零除。"""
    duck = _alpha75()["expression"]["duckdb"]
    assert "DuckDB暂未实现" not in duck
    assert "benchmark_close" in duck and "benchmark_open" in duck
    assert "49 PRECEDING" in duck and "NULLIF(den, 0)" in duck


def _panel() -> pd.DataFrame:
    """构造 60 个交易日的单票面板：最后 10 天指数收跌，其中 3 天个股收涨。"""
    dates = pd.date_range("2026-01-01", periods=60, freq="B")
    close, open_, bm_close, bm_open = [], [], [], []
    for i, _ in enumerate(dates):
        down = i >= 50           # 最后 10 天指数下跌
        stock_up = down and i in (50, 52, 57)   # 其中只有 3 天个股收涨
        open_.append(10.0)
        close.append(10.5 if stock_up else 9.8)
        bm_open.append(4000.0)
        bm_close.append(3950.0 if down else 4050.0)
    return pd.DataFrame({
        "ts_code": "000001.SZ", "trade_date": dates,
        "open": open_, "close": close,
        "benchmark_close": bm_close, "benchmark_open": bm_open,
    })


def test_semantics_match_gtja_definition():
    """语义核对：窗口内指数下跌 10 天、个股在其中 3 天收涨 → 末行应为 0.3。"""
    duckdb = pytest.importorskip("duckdb")
    con = duckdb.connect()
    con.register("_raw", _panel())
    res = con.execute(_alpha75()["expression"]["duckdb"]).df()
    res = res.sort_values("trade_date")

    assert abs(float(res["value"].iloc[-1]) - 0.3) < 1e-9
    # 预热期（窗口内还没出现指数下跌日）分母为 0，必须是 NULL 而不是 1.0
    head = res["value"].iloc[:50].dropna()
    assert head.empty, "分母为 0 时应返回 NULL，不得退化成常数"
    valid = res["value"].dropna()
    assert valid.between(0.0, 1.0).all()
