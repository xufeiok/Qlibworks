"""通用数据清洗工具：分组缺失填充与 MAD 去极值。"""

from __future__ import annotations

import math
from typing import Optional, Sequence

import numpy as np
import pandas as pd


def fill_group_missing(
    df: pd.DataFrame,
    group_level: str = "instrument",
) -> pd.DataFrame:
    """按证券分组填充缺失值，并对残余缺失做列级兜底。

    入参:
        df: 待清洗数据；支持 MultiIndex 或普通 DataFrame。
        group_level: 分组字段，默认按 MultiIndex 的 ``instrument`` 层分组；
            若不存在该层则退回全表前向/后向填充。
    出参:
        清洗后的副本，不修改入参。
    边界:
        空输入返回空副本；仅处理数值列；全缺失列最终填充为 0。
    异常:
        无；异常输入由 pandas 在调用链中直接暴露。
    注意:
        默认优先沿同一证券的时间序列前向填充，再后向填充；不做跨证券均价填充。
    """
    if df is None:
        return pd.DataFrame()
    out = df.copy()
    if out.empty:
        return out
    numeric_cols = list(out.select_dtypes(include=[np.number]).columns)
    if not numeric_cols:
        return out

    grouped = None
    if isinstance(out.index, pd.MultiIndex) and group_level in out.index.names:
        grouped = out[numeric_cols].groupby(level=group_level, sort=False)
    elif group_level in out.columns:
        grouped = out[numeric_cols].groupby(out[group_level], sort=False)
    if grouped is not None:
        out[numeric_cols] = grouped.transform(lambda s: s.ffill().bfill())
    else:
        out[numeric_cols] = out[numeric_cols].ffill().bfill()

    if out[numeric_cols].isna().any().any():
        medians = out[numeric_cols].median(numeric_only=True)
        out[numeric_cols] = out[numeric_cols].fillna(medians).fillna(0.0)
    return out


def winsorize_by_mad(
    df: pd.DataFrame,
    columns: Optional[Sequence[str]] = None,
    n_threshold: float = 3.0,
) -> pd.DataFrame:
    """用中位数绝对偏差（MAD）对指定列缩尾。

    入参:
        df: 待处理 DataFrame。
        columns: 目标数值列；None 时处理全部数值列。
        n_threshold: 上下界距离中位数的稳健标准差倍数，必须为正有限数。
    出参:
        缩尾后的 DataFrame 副本，不修改入参。
    边界:
        MAD 为 0 时退化为标准差；二者均为 0 时保持常数列不变；
        NaN 保持缺失，不参与中位数和 MAD 计算。
    异常:
        n_threshold 非正或非有限时抛出 ValueError；显式列不存在时抛出 KeyError。
    注意:
        稳健尺度按正态一致性常数 1.4826 校准，避免极端值拉高标准差。
    """
    if df is None:
        return pd.DataFrame()
    threshold = float(n_threshold)
    if not math.isfinite(threshold) or threshold <= 0.0:
        raise ValueError(f"n_threshold 必须是正有限数，当前为 {n_threshold!r}")
    out = df.copy()
    target_cols = list(columns) if columns is not None else list(
        out.select_dtypes(include=[np.number]).columns
    )
    for col in target_cols:
        if col not in out.columns:
            raise KeyError(f"待缩尾列不存在: {col}")
        values = pd.to_numeric(out[col], errors="coerce")
        finite = values[np.isfinite(values)]
        if finite.empty:
            continue
        median = float(finite.median())
        mad = float((finite - median).abs().median())
        scale = 1.4826 * mad
        if scale <= 1e-12:
            scale = float(finite.std(ddof=0))
        if scale <= 1e-12:
            continue
        lower = median - threshold * scale
        upper = median + threshold * scale
        out[col] = values.clip(lower=lower, upper=upper)
    return out
