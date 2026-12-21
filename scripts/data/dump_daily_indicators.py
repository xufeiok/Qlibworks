"""把 ClickHouse 的日频估值/流动性字段物化为 qlib .bin，扩充挖掘数据轴。

背景
----
挖掘字段白名单只有 8 个量价 + 12 个季频财务，量价家族长期在同一批字段上内卷。
ClickHouse 的 daily_indicators / money_flow 里现成有估值、换手、资金流数据，
接进来是投入最小、搜索空间增量最大的一步。

字段清单与口径
--------------
    pe_ttm        市盈率 TTM        pe_ttm <= 0 置 NaN（亏损公司无 PE，否则 Rank 把它们排到最前）
    pb            市净率            pb <= 0 置 NaN（净资产为负）
    ps_ttm        市销率 TTM        ps_ttm <= 0 置 NaN
    dv_ttm        股息率 TTM        0 是有效值，原样保留
    turnover_rate 换手率            百分比口径，原样
    rzye          融资余额          单位元，量级差异大，建议下游用 Rank/PctChange 消费
    money_flow    主力净流入额       money_flow.net_mf_amount，单位万元

设计要点
--------
1. 日频直连，不做 PIT 前向填充（与 dump_financial_fields.py 的财报口径不同）：
   这类字段每个交易日都有快照，直接按 trade_date 对齐日历，缺失日留 NaN。
2. 逐字段查询而非一次拉全表：18.5M 行 × 7 列一次性 pivot 会吃掉 1GB+ 内存。
3. 1%/99% 横截面缩尾：pe_ttm 这类字段尾部极端值会主导 Corr/Std 的方差。
4. 只给 qlib_data/features 下已存在的标的目录写盘（与既有物化脚本一致）。

用法
----
    python scripts/data/dump_daily_indicators.py --dry-run
    python scripts/data/dump_daily_indicators.py --fields pe_ttm pb
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../src"))
from qlworks.config import QLIB_DATA_DIR  # noqa: E402
from qlworks.data.api import QuantDataAPI  # noqa: E402

# 字段 → (来源表, 源列名, 正值约束)。正值约束为 True 时 <=0 一律置 NaN。
FIELD_SPEC = {
    "pe_ttm":        ("daily_indicators", "pe_ttm", True),
    "pb":            ("daily_indicators", "pb", True),
    "ps_ttm":        ("daily_indicators", "ps_ttm", True),
    "dv_ttm":        ("daily_indicators", "dv_ttm", False),
    "turnover_rate": ("daily_indicators", "turnover_rate", False),
    "rzye":          ("daily_indicators", "rzye", False),
    "money_flow":    ("money_flow", "net_mf_amount", False),
}

START = "2010-01-01"


def load_calendar(qlib_dir: Path) -> pd.DatetimeIndex:
    """读 qlib 全局交易日历。"""
    cal = pd.read_csv(qlib_dir / "calendars" / "day.txt", header=None)[0]
    return pd.DatetimeIndex(pd.to_datetime(cal))


def fetch_field(api: QuantDataAPI, table: str, col: str) -> pd.DataFrame:
    """拉单字段全历史（只取必要三列，控制内存）。"""
    sql = (f"SELECT ts_code, trade_date, {col} "
           f"FROM {table} WHERE trade_date >= '{START}'")
    df = api.query(sql)
    df["trade_date"] = pd.to_datetime(df["trade_date"])
    df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def build_matrix(df: pd.DataFrame, col: str,
                 calendar: pd.DatetimeIndex) -> pd.DataFrame:
    """单字段 → 日历×标的 矩阵。

    非交易日的 trade_date 不该存在，但仍做一次 reindex 对齐，避免索引错位。
    同一 (ts_code, trade_date) 若有多条记录取最后一条（ClickHouse 里偶见重复行）。
    """
    sub = df.dropna(subset=[col]).sort_values(["ts_code", "trade_date"])
    sub = sub.drop_duplicates(subset=["ts_code", "trade_date"], keep="last")
    wide = sub.pivot(index="trade_date", columns="ts_code", values=col)
    wide.columns = [str(c).lower() for c in wide.columns]
    return wide.reindex(calendar)


def winsorize(mat: pd.DataFrame, lo: float = 0.01, hi: float = 0.99) -> pd.DataFrame:
    """逐日横截面缩尾，压住尾部极端值。"""
    q_lo = mat.quantile(lo, axis=1)
    q_hi = mat.quantile(hi, axis=1)
    return mat.clip(lower=q_lo, upper=q_hi, axis=0)


def write_bin(path: Path, series: np.ndarray) -> bool:
    """写 qlib 原生 bin；全 NaN 返回 False。"""
    valid = np.where(~np.isnan(series))[0]
    if len(valid) == 0:
        return False
    start = int(valid[0])
    payload = np.hstack([[start], series[start:]]).astype("<f")
    path.parent.mkdir(parents=True, exist_ok=True)
    payload.tofile(str(path))
    return True


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="日频估值/流动性字段物化为 qlib bin")
    ap.add_argument("--dry-run", action="store_true", help="只统计不写盘")
    ap.add_argument("--fields", nargs="*", default=None,
                    help=f"只处理指定字段，可选: {', '.join(FIELD_SPEC)}")
    ap.add_argument("--no-winsor", action="store_true", help="关闭缩尾")
    args = ap.parse_args(argv)

    fields = tuple(args.fields) if args.fields else tuple(FIELD_SPEC)
    bad = [f for f in fields if f not in FIELD_SPEC]
    if bad:
        print(f"未知字段 {bad}；可选 {list(FIELD_SPEC)}")
        return 2

    qlib_dir = Path(str(QLIB_DATA_DIR))
    features_dir = qlib_dir / "features"
    t0 = time.monotonic()
    calendar = load_calendar(qlib_dir)
    symbols = {d.name for d in features_dir.iterdir() if d.is_dir()}
    print(f"日历 {len(calendar)} 日（{calendar[0].date()} ~ {calendar[-1].date()}）"
          f" | 标的目录 {len(symbols)} 个")

    api = QuantDataAPI()
    written = 0
    summary = []
    for k, field in enumerate(fields, 1):
        table, col, positive_only = FIELD_SPEC[field]
        try:
            df = fetch_field(api, table, col)
        except Exception as exc:
            print(f"[{k}/{len(fields)}] {field}: 拉取失败（{exc}），跳过")
            continue
        n_raw = len(df)
        if positive_only:
            n_nonpos = int((df[col] <= 0).sum())
            df.loc[df[col] <= 0, col] = np.nan
        else:
            n_nonpos = 0

        mat = build_matrix(df, col, calendar)
        if mat.empty:
            print(f"[{k}/{len(fields)}] {field}: 无数据，跳过")
            continue
        if not args.no_winsor:
            mat = winsorize(mat)
        cols = [c for c in mat.columns if c in symbols]
        cover = float(mat[cols].notna().mean().mean()) if cols else 0.0
        n_ok = 0
        if not args.dry_run:
            for sym in cols:
                arr = mat[sym].to_numpy(dtype=np.float64)
                if write_bin(features_dir / sym / f"{field}.day.bin", arr):
                    n_ok += 1
        written += n_ok
        summary.append((field, len(cols), cover, n_ok))
        print(f"[{k}/{len(fields)}] {field:<14} 源行 {n_raw:>9,} | 非正值置空 {n_nonpos:>7,} | "
              f"标的 {len(cols):>5} | 覆盖率 {cover:5.1%} | 写盘 {n_ok:>5}")

    print(f"\n完成：{len(fields)} 字段 / {written:,} 个 bin，耗时 {time.monotonic() - t0:.1f}s")
    if args.dry_run:
        print("（dry-run，未写盘）")
    else:
        print("下一步：把字段登记到 factor_data/field_registry.yaml（参考已有 $pe_ttm 等同名条目）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())