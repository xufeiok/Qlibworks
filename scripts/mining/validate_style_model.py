# -*- coding: utf-8 -*-
"""风格风险模型有效性验证（第 2 步）：各风格定价力 + R² 增量。

功能：
  - 用 main_board 股票池 2018-01-01 ~ 2022-12-31 的月度样本，
    检验 6 列风格暴露（momentum/reversal/volatility/turnover/value/beta）
    对前瞻 5 日收益的定价力（月度 Spearman IC 与 t 值）；
  - 报告加入风格列后截面回归 R² 的平均增量（相对行业+市值基线）。
入参：无（固定窗口与股票池；可选 --start/--end）。
出参：控制台报告；退出码 0（通过）/ 1（不通过）。
边界：min_periods 不足的早期月份自动跳过；缺失暴露填 0（与中性化一致）。
异常：Qlib 初始化或数据拉取失败直接报错退出。
注意事项：本脚本只读 qlib_data，不写任何账本/缓存。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from qlworks.evaluation.label_pipeline import compute_style_exposures

# 候选风格全集：6 列全部参与定价力检验，通过者才进入中性化矩阵
CANDIDATE_STYLE_COLS = (
    "momentum_20", "reversal_5", "volatility_20",
    "turnover_20", "value_ep", "beta_60",
)


def load_panel(start: str, end: str, qlib_dir: Path) -> pd.DataFrame:
    """拉取股票池日线特征与前视 5 日收益，返回扁平 DataFrame。"""
    import qlib
    from qlib.config import REG_CN
    from qlib.data import D

    qlib.init(provider_uri=str(qlib_dir), region=REG_CN,
              joblib_backend="threading", mute_warning=True)
    insts = [ln.split()[0] for ln in
             (qlib_dir / "instruments" / "main_board.txt").read_text().splitlines()
             if ln.strip()]
    fields = [
        "Ref($close,-5)/$close-1",
        "$close", "$turnover_rate", "$pe_ttm", "$circ_mv", "$sw_l1",
    ]
    raw = D.features(insts, fields, start, end)
    if raw is None or raw.empty:
        raise RuntimeError("D.features 返回空")
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.droplevel(1)
    raw.columns = ["fwd5", "close", "turnover_rate", "pe_ttm", "circ_mv", "sw_l1"]
    raw = raw.reset_index()
    raw["instrument"] = raw["instrument"].astype(str).str.lower()
    raw["datetime"] = pd.to_datetime(raw["datetime"])
    raw = raw.rename(columns={"level_0": "instrument"})
    return raw


def month_end_dates(df: pd.DataFrame) -> list[pd.Timestamp]:
    """取每个月最后一个交易日作为抽样截面日期。"""
    return sorted(df.groupby(df["datetime"].dt.to_period("M"))["datetime"].max())


def cross_section_r2(flat: pd.DataFrame, cols: list[str]) -> float:
    """单截面 OLS（行业哑变量由调用方并入 cols）的 R²；样本不足返回 NaN。"""
    sub = flat.dropna(subset=["fwd5"] + cols)
    if len(sub) < 50:
        return np.nan
    x = sub[cols].to_numpy(dtype=float)
    # 行业哑变量
    codes, _ = pd.factorize(sub["sw_l1"])
    dummies = np.zeros((len(sub), max(codes.max() + 1, 1)))
    dummies[np.arange(len(sub)), codes] = 1.0
    x = np.hstack([dummies, x])
    y = sub["fwd5"].to_numpy(dtype=float)
    y = y - y.mean()
    xc = x - x.mean(axis=0)
    try:
        coef, *_ = np.linalg.lstsq(xc, y, rcond=None)
    except np.linalg.LinAlgError:
        return np.nan
    resid = y - xc @ coef
    denom = float((y ** 2).sum())
    return 1.0 - float((resid ** 2).sum()) / denom if denom > 0 else np.nan


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2018-01-01")
    ap.add_argument("--end", default="2022-12-31")
    ap.add_argument("--qlib-dir", default=str(REPO / "qlib_data"))
    args = ap.parse_args()

    raw = load_panel(args.start, args.end, Path(args.qlib_dir))
    # 暴露计算需要回看窗口，从 start 前拉过，这里直接用全量 raw 计算
    styles = compute_style_exposures(raw)
    for c in CANDIDATE_STYLE_COLS:
        raw[c] = styles[c].reindex(raw.index)

    dates = month_end_dates(raw)
    ic_rows: dict[str, list[float]] = {c: [] for c in CANDIDATE_STYLE_COLS}
    r2_base, r2_ext = [], []
    for dt in dates:
        snap = raw[raw["datetime"] == dt]
        if len(snap) < 100 or snap["fwd5"].notna().sum() < 50:
            continue
        # 月度 IC：风格暴露 vs 前视收益的 Spearman 秩相关
        for c in CANDIDATE_STYLE_COLS:
            pair = snap[[c, "fwd5"]].dropna()
            if len(pair) >= 50:
                ic_rows[c].append(pair[c].corr(pair["fwd5"], method="spearman"))
        base_cols = ["__const__"]
        snap = snap.assign(__const__=1.0)
        r2_base.append(cross_section_r2(snap, base_cols))
        r2_ext.append(cross_section_r2(snap, list(CANDIDATE_STYLE_COLS)))

    print(f"样本：{args.start} ~ {args.end}，有效截面月份 {len(r2_base)}")
    print(f"{'风格':<14}{'月数':>6}{'IC均值':>10}{'ICIR':>8}{'同号占比':>10}{'t值':>8}")
    verdict_ok = True
    for c in CANDIDATE_STYLE_COLS:
        ic = np.array([v for v in ic_rows[c] if np.isfinite(v)])
        if len(ic) < 24:
            print(f"{c:<14}{len(ic):>6}  样本不足，剔除评估")
            verdict_ok = False
            continue
        icir = ic.mean() / ic.std() * np.sqrt(12) if ic.std() > 0 else np.nan
        same = max((ic > 0).mean(), (ic < 0).mean())
        t = ic.mean() / ic.std() * np.sqrt(len(ic)) if ic.std() > 0 else np.nan
        # 判据：月度 t 绝对值 >= 2 且同号月份占比 >= 60%
        ok = abs(t) >= 2.0 and same >= 0.6
        verdict_ok &= ok
        flag = "通过" if ok else "不通过"
        print(f"{c:<14}{len(ic):>6}{ic.mean():>10.4f}{icir:>8.2f}"
              f"{same:>10.0%}{t:>8.2f}  [{flag}]")
    rb = np.nanmean(r2_base)
    rx = np.nanmean(r2_ext)
    print(f"\n截面回归平均 R²：基线(行业+常数) {rb:.4f} → 加风格 {rx:.4f}，"
          f"增量 {rx - rb:+.4f}")
    print("结论：", "全部风格通过定价力检验" if verdict_ok else "存在不通过风格，建议剔除后再入矩阵")
    return 0 if verdict_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
