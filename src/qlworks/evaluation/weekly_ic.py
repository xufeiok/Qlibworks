"""日历 W-FRI 周频 IC 聚合单一事实源。

所有快筛、深评、A/B 与 DSR 先验必须复用本模块，禁止任意五交易日块或
周末末值口径混用。每周均值只使用有限日频 IC，并保留每周有效日计数。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Union

import numpy as np
import pandas as pd


WEEKLY_IC_VERSION = "calendar_w_fri_mean_v1"
WEEKLY_IC_BOUNDARY_RULE = (
    "calendar W-FRI buckets; partial first/last weeks included when "
    "valid_count >= min_valid_days; empty weeks omitted"
)


@dataclass(frozen=True)
class WeeklyICBundle:
    """周频 IC 聚合结果。

    入参:
        mean: 每个日历周的有效日 IC 均值，索引为 W-FRI 标签。
        counts: 与 mean 同形状的每周有效日计数。
        version/boundary_week_rule/min_valid_days: 可审计口径元数据。
    出参:
        通过 mean、counts 与元数据供下游报告和账本使用。
    边界:
        只有达到 min_valid_days 的周才会保留；全 NaN 周不伪造零值。
    """

    mean: Union[pd.Series, pd.DataFrame]
    counts: Union[pd.Series, pd.DataFrame]
    version: str
    boundary_week_rule: str
    min_valid_days: int

    def to_numpy(self, dtype: str = "float64"):
        """返回均值数组，兼容既有 numpy 账本存储。"""
        return self.mean.to_numpy(dtype=dtype)


def weekly_index(index) -> pd.DatetimeIndex:
    """返回输入日期覆盖的全部日历 W-FRI 标签，保持升序。"""
    idx = pd.DatetimeIndex(pd.to_datetime(index))
    if len(idx) == 0:
        return idx
    counts = pd.Series(1, index=idx).groupby(
        pd.Grouper(freq="W-FRI")
    ).size()
    return pd.DatetimeIndex(counts.index).sort_values()


def aggregate_weekly_ic(
    daily_ic,
    *,
    min_valid_days: int = 1,
    drop_empty: bool = True,
) -> WeeklyICBundle:
    """按日历 W-FRI 分组计算有效日 IC 均值与每周计数。

    入参:
        daily_ic: 日频 IC Series（索引为日期）或 DataFrame（列为因子）。
        min_valid_days: 一周至少需要多少有效日才保留，默认 1。
        drop_empty: True 时省略有效日不足的周；False 时保留 NaN 行/周。
    出参:
        WeeklyICBundle；mean 与 counts 保持输入类型与列结构。
    边界:
        ±inf 与 NaN 均视为无效观测；所有周均无效时返回空结果。
    异常:
        输入不是 Series/DataFrame、索引不可转日期或 min_valid_days < 1 时抛 ValueError。
    """
    try:
        min_days = int(min_valid_days)
        exact = float(min_valid_days) == min_days
    except (TypeError, ValueError) as exc:
        raise ValueError("min_valid_days 必须为正整数") from exc
    if isinstance(min_valid_days, bool) or not exact or min_days < 1:
        raise ValueError("min_valid_days 必须为正整数")
    if daily_ic is None:
        daily_ic = pd.Series(dtype=float)
    if not isinstance(daily_ic, (pd.Series, pd.DataFrame)):
        raise TypeError("daily_ic 必须为 pandas Series 或 DataFrame")

    is_series = isinstance(daily_ic, pd.Series)
    if daily_ic.empty:
        empty = daily_ic.copy()
        if not is_series:
            empty = empty.astype(float)
        else:
            empty = pd.Series(dtype=float, name=daily_ic.name)
            empty.index = pd.DatetimeIndex([], name="datetime")
        empty_counts = (
            empty.copy()
            if not is_series
            else pd.Series(dtype="int64", name="valid_count", index=empty.index)
        )
        if not is_series:
            empty_counts = empty_counts.astype("int64")
        return WeeklyICBundle(
            mean=empty,
            counts=empty_counts,
            version=WEEKLY_IC_VERSION,
            boundary_week_rule=WEEKLY_IC_BOUNDARY_RULE,
            min_valid_days=min_days,
        )

    try:
        idx = pd.DatetimeIndex(pd.to_datetime(daily_ic.index))
    except Exception as exc:
        raise ValueError("daily_ic 索引必须可转换为日期") from exc
    frame_mode = isinstance(daily_ic, pd.DataFrame)
    if frame_mode:
        values = daily_ic.apply(pd.to_numeric, errors="coerce").astype(float)
        values.index = idx
    else:
        values = pd.to_numeric(daily_ic, errors="coerce").astype(float)
        values = pd.Series(
            values.to_numpy(dtype=float),
            index=idx,
            name=daily_ic.name,
            dtype=float,
        )
    values = values.replace([np.inf, -np.inf], np.nan)
    masked = values.where(np.isfinite(values))
    grouper = pd.Grouper(freq="W-FRI")
    sums = masked.groupby(grouper).sum(min_count=1)
    counts = masked.notna().groupby(grouper).sum().astype("int64")
    means = sums.div(counts.where(counts >= min_days))

    if drop_empty:
        if frame_mode:
            keep = (counts >= min_days).any(axis=1)
        else:
            keep = counts >= min_days
        means = means.loc[keep]
        counts = counts.loc[keep]

    if frame_mode:
        means = means.astype(float)
        counts = counts.astype("int64")
    else:
        means = pd.Series(
            means.to_numpy(dtype=float),
            index=means.index,
            name=daily_ic.name,
            dtype=float,
        )
        counts = pd.Series(
            counts.to_numpy(dtype="int64"),
            index=counts.index,
            name="valid_count",
            dtype="int64",
        )
    return WeeklyICBundle(
        mean=means,
        counts=counts,
        version=WEEKLY_IC_VERSION,
        boundary_week_rule=WEEKLY_IC_BOUNDARY_RULE,
        min_valid_days=min_days,
    )
