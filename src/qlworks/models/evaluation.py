"""模型预测结果评估工具。

提供逐日 Top-K 股票选择与截面 IC 统计，作为训练/回测脚本的轻量公共层。
"""

from __future__ import annotations

import math
from typing import Dict, List

import numpy as np
import pandas as pd


def select_top_instruments(
    scores: pd.Series,
    top_k: int = 20,
    *,
    ascending: bool = False,
) -> Dict[object, List[object]]:
    """按交易日选取预测得分最高（或最低）的 Top-K 股票。

    入参:
        scores: 预测得分 Series，索引为 MultiIndex(datetime, instrument)。
        top_k: 每日保留股票数量，必须为正整数。
        ascending: False 取最高分，True 取最低分。
    出参:
        {交易日: [股票代码, ...]}，每个列表最多 ``top_k`` 个元素。
    边界:
        缺失/非有限得分不参与排序；某日无有效得分时保留空列表。
    异常:
        输入不是 Series、索引缺少 datetime/instrument 层或 top_k 非正时抛出异常。
    注意:
        同一得分按原始顺序稳定排序，保证结果可复现。
    """
    if not isinstance(scores, pd.Series):
        raise TypeError("scores 必须是 pandas.Series")
    if not isinstance(scores.index, pd.MultiIndex):
        raise ValueError("scores 索引必须是 MultiIndex(datetime, instrument)")
    if "datetime" not in scores.index.names or "instrument" not in scores.index.names:
        raise ValueError("scores 索引必须包含 datetime 和 instrument")
    k = int(top_k)
    if k <= 0:
        raise ValueError("top_k 必须为正整数")

    values = pd.to_numeric(scores, errors="coerce")
    values = values.replace([np.inf, -np.inf], np.nan)
    frame = pd.DataFrame({
        "datetime": values.index.get_level_values("datetime"),
        "instrument": values.index.get_level_values("instrument"),
        "score": values.to_numpy(dtype="float64"),
    })
    result: Dict[object, List[object]] = {}
    for dt, group in frame.groupby("datetime", sort=True):
        valid = group[np.isfinite(group["score"].to_numpy(dtype="float64"))]
        if valid.empty:
            result[dt] = []
            continue
        ordered = valid.sort_values(
            "score", ascending=bool(ascending), kind="mergesort"
        )
        result[dt] = ordered["instrument"].head(k).tolist()
    return result


def _daily_cross_section_corr(
    frame: pd.DataFrame,
    pred_col: str,
    label_col: str,
    method: str,
    min_obs: int,
) -> pd.Series:
    """计算逐日截面相关系数，跳过样本不足和常数列。"""
    if not isinstance(frame.index, pd.MultiIndex) or "datetime" not in frame.index.names:
        date_values = (
            frame["datetime"] if "datetime" in frame.columns
            else pd.Series(pd.Timestamp("1970-01-01"), index=frame.index)
        )
    else:
        date_values = pd.Series(
            frame.index.get_level_values("datetime"), index=frame.index
        )
    corr_values = {}
    for dt, group in frame.groupby(date_values, sort=True):
        clean = group[[pred_col, label_col]].apply(
            pd.to_numeric, errors="coerce"
        ).replace([np.inf, -np.inf], np.nan).dropna()
        if len(clean) < int(min_obs):
            continue
        if clean[pred_col].nunique() < 2 or clean[label_col].nunique() < 2:
            continue
        value = clean[pred_col].corr(clean[label_col], method=method)
        if pd.notna(value) and np.isfinite(float(value)):
            corr_values[dt] = float(value)
    return pd.Series(corr_values, dtype=float, name=f"{method}_ic")


def _series_stats(values: pd.Series, annual_factor: float = 252.0) -> dict:
    """汇总 IC 序列均值、标准差、年化 ICIR 与正比例。"""
    clean = pd.to_numeric(values, errors="coerce").dropna()
    if clean.empty:
        return {
            "mean": 0.0, "std": 0.0, "ir": 0.0,
            "positive_rate": 0.0, "n_days": 0,
        }
    mean = float(clean.mean())
    std = float(clean.std(ddof=1)) if len(clean) > 1 else 0.0
    ir = mean / std * math.sqrt(float(annual_factor)) if std > 1e-12 else 0.0
    return {
        "mean": mean,
        "std": std,
        "ir": ir,
        "positive_rate": float((clean > 0.0).mean()),
        "n_days": int(len(clean)),
    }


def evaluate_prediction_frame(
    pred_frame: pd.DataFrame,
    *,
    pred_col: str = "pred",
    label_col: str = "label",
    min_obs: int = 2,
    annual_factor: float = 252.0,
) -> dict:
    """评估预测值与真实标签的截面预测能力。

    入参:
        pred_frame: 含预测列与标签列的 DataFrame；支持
            MultiIndex(datetime, instrument)、datetime 列或 DatetimeIndex。
        pred_col/label_col: 预测列与标签列名。
        min_obs: 单日最小有效样本数。
        annual_factor: ICIR 年化因子。
    出参:
        含 IC、Rank IC 均值/标准差/ICIR、正比例及有效样本数的字典。
    边界:
        非有限值按缺失处理；样本不足或常数列不纳入统计；空输入返回零值。
    异常:
        输入不是 DataFrame、缺少必要列或 min_obs 非正时抛出异常。
    注意:
        ``ic_positive_rate`` 对应 Pearson IC，``rank_ic_positive_rate`` 对应
        Spearman Rank IC；两者分开记录，避免口径混用。
    """
    if not isinstance(pred_frame, pd.DataFrame):
        raise TypeError("pred_frame 必须是 pandas.DataFrame")
    if pred_col not in pred_frame.columns or label_col not in pred_frame.columns:
        raise ValueError(f"pred_frame 缺少必要列: {pred_col}/{label_col}")
    if int(min_obs) <= 0:
        raise ValueError("min_obs 必须为正整数")

    frame = pred_frame.copy()
    pearson = _daily_cross_section_corr(
        frame, pred_col, label_col, "pearson", int(min_obs)
    )
    spearman = _daily_cross_section_corr(
        frame, pred_col, label_col, "spearman", int(min_obs)
    )
    p_stats = _series_stats(pearson, annual_factor=annual_factor)
    r_stats = _series_stats(spearman, annual_factor=annual_factor)
    valid_rows = frame[[pred_col, label_col]].apply(
        pd.to_numeric, errors="coerce"
    ).replace([np.inf, -np.inf], np.nan).dropna()
    return {
        "ic_mean": p_stats["mean"],
        "ic_std": p_stats["std"],
        "icir": p_stats["ir"],
        "ic_positive_rate": p_stats["positive_rate"],
        "rank_ic_mean": r_stats["mean"],
        "rank_ic_std": r_stats["std"],
        "rank_icir": r_stats["ir"],
        "rank_ic_positive_rate": r_stats["positive_rate"],
        "n_days": max(p_stats["n_days"], r_stats["n_days"]),
        "n_obs": int(len(valid_rows)),
    }
