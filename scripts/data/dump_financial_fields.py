"""把 ClickHouse financial_indicators 的财务字段物化为 qlib .bin。

设计要点
--------
1. PIT 口径：以 ann_date（公告日）为生效起点，前向填充到下一期公告前一日。
   绝不用 end_date 对齐——那是前视偏差。
2. 只处理 qlib_data/features 下已存在的标的目录（与 dump_sw_industry.py 一致）。
3. bin 格式与 qlib 原生一致：np.hstack([[start_idx], values]).astype('<f')，
   start_idx 为该标的第一个有效值在全局交易日历中的位置，其后逐日。
4. 极端值处理：按字段做 1%/99% 分位缩尾，避免 roe 这类 std=510 的字段
   在 Corr/Std 算子里主导方差。

用法
----
    python scripts/data/dump_financial_fields.py [--dry-run] [--fields roe roa]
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

# 12 个在 financial_indicators 表里真实存在的字段（stk_holdernumber /
# pledge_ratio / eps_forecast 三个字段在该表中不存在，测试查询会报 code 47）
FIELDS = (
    "roe", "roa", "grossprofit_margin", "netprofit_margin",
    "debt_to_assets", "current_ratio", "eps", "ocfps",
    "netprofit_yoy", "dt_netprofit_yoy", "basic_eps_yoy", "tr_yoy",
)

START = "2010-01-01"


def load_calendar(qlib_dir: Path) -> pd.DatetimeIndex:
    cal = pd.read_csv(qlib_dir / "calendars" / "day.txt", header=None)[0]
    return pd.DatetimeIndex(pd.to_datetime(cal))


def fetch(api: QuantDataAPI) -> pd.DataFrame:
    """一次拉全历史，保留 end_date 用于同公告日多条记录取最新。"""
    cols = ", ".join(FIELDS)
    sql = (
        f"SELECT ts_code, ann_date, end_date, {cols} "
        f"FROM financial_indicators WHERE ann_date >= '{START}' "
        f"ORDER BY ts_code, ann_date, end_date"
    )
    df = api.query(sql)
    df["ann_date"] = pd.to_datetime(df["ann_date"])
    for f in FIELDS:
        df[f] = pd.to_numeric(df[f], errors="coerce")
    return df


def build_field_matrix(df: pd.DataFrame, field: str,
                       calendar: pd.DatetimeIndex) -> pd.DataFrame:
    """单字段 → 日历×标的 矩阵（PIT 前向填充）。"""
    sub = (df[["ts_code", "ann_date", "end_date", field]]
           .dropna(subset=[field])
           .sort_values(["ts_code", "ann_date", "end_date"]))
    # 同一公告日的多期财报：取 end_date 最新的那条
    sub = sub.groupby(["ts_code", "ann_date"], as_index=False).last()
    wide = sub.pivot(index="ann_date", columns="ts_code", values=field)
    wide.columns = [str(c).lower() for c in wide.columns]
    # 公告日可能落在非交易日：并到日历上排序再前向填充，最后对齐交易日
    idx = wide.index.union(calendar).sort_values()
    wide = wide.reindex(idx).ffill().reindex(calendar)
    return wide


def winsorize(mat: pd.DataFrame, lo: float = 0.01, hi: float = 0.99) -> pd.DataFrame:
    """逐行（每个交易日横截面）缩尾，避免单期极端值主导方差。"""
    q_lo = mat.quantile(lo, axis=1)
    q_hi = mat.quantile(hi, axis=1)
    return mat.clip(lower=q_lo, upper=q_hi, axis=0)


def write_bin(path: Path, series: np.ndarray) -> bool:
    """写 qlib 原生 bin；全 NaN 则跳过。"""
    valid = np.where(~np.isnan(series))[0]
    if len(valid) == 0:
        return False
    start = int(valid[0])
    payload = np.hstack([[start], series[start:]]).astype("<f")
    path.parent.mkdir(parents=True, exist_ok=True)
    payload.tofile(str(path))
    return True


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="财务字段物化为 qlib bin")
    ap.add_argument("--dry-run", action="store_true", help="只统计不写盘")
    ap.add_argument("--fields", nargs="*", default=None, help="只处理指定字段")
    ap.add_argument("--no-winsor", action="store_true", help="关闭缩尾")
    args = ap.parse_args(argv)

    fields = tuple(args.fields) if args.fields else FIELDS
    qlib_dir = Path(str(QLIB_DATA_DIR))
    features_dir = qlib_dir / "features"

    t0 = time.monotonic()
    calendar = load_calendar(qlib_dir)
    symbols = {d.name for d in features_dir.iterdir() if d.is_dir()}
    print(f"日历 {len(calendar)} 日（{calendar[0].date()} ~ {calendar[-1].date()}）"
          f" | 标的目录 {len(symbols)} 个")

    api = QuantDataAPI()
    df = fetch(api)
    print(f"拉取财务记录 {len(df):,} 行、{df['ts_code'].nunique()} 只、"
          f"公告日 {df['ann_date'].min().date()} ~ {df['ann_date'].max().date()}")

    written = 0
    for k, field in enumerate(fields, 1):
        mat = build_field_matrix(df, field, calendar)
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
        print(f"[{k}/{len(fields)}] {field:<20} 标的 {len(cols):>5} | "
              f"平均覆盖率 {cover:5.1%} | 写盘 {n_ok:>5}")

    print(f"\n完成：{len(fields)} 字段 / {written:,} 个 bin，"
          f"耗时 {time.monotonic() - t0:.1f}s")
    if args.dry_run:
        print("（dry-run，未写盘）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())