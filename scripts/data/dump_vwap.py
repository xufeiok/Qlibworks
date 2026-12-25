r"""把 vwap（成交量加权均价，前复权口径）物化为 qlib bin。

[用途]
  `factor_data/field_registry.yaml` 里没有 `$vwap`，qlib_data 也没有 `vwap.day.bin`，
  导致 GTJA191 里一批 `$vwap` 因子取数即空（实测覆盖率 0%）。本脚本按与
  `fill_close_open.py` 完全一致的前复权口径派生 vwap 并写入 bin：

      raw_vwap = amount * 10 / vol              # 东财口径：amount 千元、vol 手(100股) → 元/股
      vwap     = raw_vwap * adj_factor / adj_latest   # 前复权，与 close.day.bin 同口径

[用法]
  cd E:\Quant\Qlibworks
  $env:PYTHONPATH="E:\Quant\Qlibworks\src"
  & "E:\Conda_env\Qlib_env\python.exe" scripts\data\dump_vwap.py --codes 000001.sz 600000.sh   # 抽样验证
  & "E:\Conda_env\Qlib_env\python.exe" scripts\data\dump_vwap.py --dry-run                    # 只统计
  & "E:\Conda_env\Qlib_env\python.exe" scripts\data\dump_vwap.py                              # 全量写盘

[入参]
  --codes   只处理这些标的目录名（小写，如 000001.sz）；省略表示全部已有 close.day.bin 的标的
  --limit   只处理前 N 只（冒烟用）
  --dry-run 只打印将要处理的数量与抽样比对结果，不写盘
  --check   抽样比对 vwap/close 比值（默认在写盘后对前 3 只做一次）

[出参]
  stdout 打印处理数量、失败数量、抽样比值；退出码 0 表示无致命错误。
[边界]
  - 只新增 `vwap.day.bin`，不覆盖任何既有字段；
  - 无成交（vol<=0 或 amount 缺失）的日期置 NaN，不做插值；
  - 依赖 ClickHouse（daily_prices + daily_adj_factors），不可用时直接报错退出。
[注意]
  写盘口径必须与 close 一致（前复权），否则 (close - vwap) 类因子会混入复权噪声。
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

_project_root = str(Path(__file__).resolve().parents[2])
sys.path.insert(0, _project_root)
sys.path.insert(0, str(Path(_project_root) / "src"))

from qlworks.config import QLIB_DATA_DIR  # noqa: E402
from qlworks.data.api import QuantDataAPI  # noqa: E402

BATCH = 200          # 单次 SQL 覆盖的标的数，避免单查询过大


def load_calendar(qlib_dir: Path) -> list[str]:
    """读取 qlib 日历 day.txt。

    入参:
        qlib_dir: qlib 数据根目录。
    出参:
        按交易日升序的日期字符串列表。
    异常:
        文件缺失时抛 FileNotFoundError（日历是写 bin 的对齐基准，不能缺省）。
    """
    path = qlib_dir / "calendars" / "day.txt"
    return [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def write_bin(path: Path, cal_map: dict[str, int], series: pd.Series) -> bool:
    """按 qlib 原生 bin 格式（4 字节起始索引 + float32 数组）写盘。

    入参:
        path: 目标 bin 路径。
        cal_map: {日期字符串: 日历索引}。
        series: index 为日期字符串的数值序列。
    出参:
        True 写盘成功；False 表示没有任何有效值（不落盘）。
    边界:
        只写"首个有效日"起的连续区间，区间内缺失日期补 NaN；不做插值。
    """
    valid = [(cal_map[d], float(v)) for d, v in series.items() if d in cal_map and pd.notna(v)]
    if not valid:
        return False
    valid.sort(key=lambda x: x[0])
    si = valid[0][0]
    arr = np.full(valid[-1][0] - si + 1, np.nan, dtype=np.float32)
    for idx, val in valid:
        arr[idx - si] = val
    with open(path, "wb") as f:
        f.write(np.array([si], dtype="<f4").tobytes() + arr.astype("<f4").tobytes())
    return True


def query_vwap(api: QuantDataAPI, codes_upper: list[str]) -> pd.DataFrame:
    """查询一批标的前复权 vwap。

    入参:
        api: ClickHouse 访问对象。
        codes_upper: 大写 ts_code 列表（CH 口径，如 000001.SZ）。
    出参:
        DataFrame[ts_code, trade_date, vwap]，按 ts_code、trade_date 升序。
    边界:
        amount 或 vol 缺失/为 0 的行直接丢弃（vwap 无定义）。
    注意:
        量纲实测口径：amount 为千元、vol 为手（100 股），故 vwap = amount*10/vol 得到元/股；
        该系数经 close 与 amount/vol 比值中位 10.01 实测确认，不可随意改动。
    """
    code_list = ", ".join(f"'{c}'" for c in codes_upper)
    sql = f"""
        SELECT dp.ts_code AS ts_code, dp.trade_date AS trade_date,
            toFloat64(dp.amount) * 10.0 / dp.vol
              * COALESCE(NULLIF(toFloat64(daf.adj_factor), 0), 1) / toFloat64(l.af) AS vwap
        FROM daily_prices dp
        LEFT JOIN daily_adj_factors daf
            ON dp.ts_code = daf.ts_code AND dp.trade_date = daf.trade_date
        LEFT JOIN (
            SELECT ts_code, toFloat64(adj_factor) AS af
            FROM daily_adj_factors
            ORDER BY ts_code, trade_date DESC
            LIMIT 1 BY ts_code
        ) l ON dp.ts_code = l.ts_code
        WHERE dp.ts_code IN ({code_list})
          AND dp.vol > 0 AND dp.amount > 0
        ORDER BY dp.ts_code, dp.trade_date
    """
    return api.query(sql)


def check_ratio(features_dir: Path, codes: list[str]) -> None:
    """抽样比对 vwap 与 close 的 bin 比值，验证两者同量纲同复权口径。

    入参:
        features_dir: qlib features 目录。
        codes: 标的目录名列表（小写）。
    出参:
        无；打印每只标的的比值中位数与 5%/95% 分位。
    边界:
        缺 bin 的标的跳过；比值只用两者同时有效的日期。
    """
    for code in codes:
        d = features_dir / code
        if not (d / "vwap.day.bin").exists() or not (d / "close.day.bin").exists():
            print(f"  {code}: 缺 bin，跳过比对")
            continue
        vw = np.fromfile(d / "vwap.day.bin", dtype="<f4")[1:]
        cl = np.fromfile(d / "close.day.bin", dtype="<f4")[1:]
        n = min(len(vw), len(cl))
        vw, cl = vw[:n], cl[:n]
        ok = np.isfinite(vw) & np.isfinite(cl) & (cl > 0)
        if ok.sum() < 10:
            print(f"  {code}: 有效样本不足（{int(ok.sum())}）")
            continue
        r = vw[ok] / cl[ok]
        print(f"  {code}: n={int(ok.sum())} 比值 中位 {np.median(r):.4f} "
              f"/ 5% {np.percentile(r, 5):.4f} / 95% {np.percentile(r, 95):.4f}")


def main(argv: list[str] | None = None) -> int:
    """脚本入口。"""
    ap = argparse.ArgumentParser(description="vwap 物化为 qlib bin（前复权口径）")
    ap.add_argument("--codes", nargs="*", default=None, help="只处理这些标的目录名（小写）")
    ap.add_argument("--limit", type=int, default=None, help="只处理前 N 只（冒烟）")
    ap.add_argument("--dry-run", action="store_true", help="只统计不写盘")
    args = ap.parse_args(argv)

    t0 = time.monotonic()
    qlib_dir = Path(str(QLIB_DATA_DIR))
    features_dir = qlib_dir / "features"
    cal = load_calendar(qlib_dir)
    cal_map = {d: i for i, d in enumerate(cal)}

    if args.codes:
        targets = [c.lower() for c in args.codes]
    else:
        targets = sorted(d.name for d in features_dir.iterdir()
                         if d.is_dir() and (d / "close.day.bin").exists())
    if args.limit:
        targets = targets[:args.limit]
    print(f"日历 {len(cal)} 日（{cal[0]} ~ {cal[-1]}） | 目标标的 {len(targets)} 只")

    written = failed = 0
    with QuantDataAPI() as api:
        for start in range(0, len(targets), BATCH):
            batch = targets[start:start + BATCH]
            df = query_vwap(api, [c.upper() for c in batch])
            if df.empty:
                print(f"  批次 {start // BATCH + 1}: 无数据")
                continue
            df["trade_date"] = pd.to_datetime(df["trade_date"]).dt.strftime("%Y-%m-%d")
            dir_of = {d.upper(): d for d in batch}
            for code_upper, sub in df.groupby("ts_code"):
                code_dir = dir_of.get(code_upper)
                if code_dir is None:
                    continue
                if args.dry_run:
                    written += 1
                    continue
                series = sub.drop_duplicates("trade_date", keep="last").set_index("trade_date")["vwap"].astype(float)
                if write_bin(features_dir / code_dir / "vwap.day.bin", cal_map, series):
                    written += 1
                else:
                    failed += 1
            print(f"  批次 {start // BATCH + 1}/{max(1, -(-len(targets) // BATCH))} 完成，累计 {written} 只", flush=True)

    print(f"\n{'[dry-run] 可写' if args.dry_run else '已写'} {written} 只，失败 {failed} 只，"
          f"耗时 {time.monotonic() - t0:.0f}s")
    if not args.dry_run:
        print("抽样比对 vwap/close（应接近 1.0）：")
        check_ratio(features_dir, targets[:3])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
