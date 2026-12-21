"""训练预测结果的 PIT 股票池与退市过滤工具。"""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def _load_pool_periods(path: Path) -> dict[str, list[tuple[str, str]]]:
    """读取股票池 PIT 区间映射。

    入参:
        path: Qlib instruments 股票池文件路径。
    出参:
        {小写股票代码: [(起始日期, 结束日期), ...]}。
    边界:
        文件不存在或空行自动跳过，不抛异常。
    """
    periods: dict[str, list[tuple[str, str]]] = {}
    if not path.exists():
        return periods
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            parts = line.strip().split("\t")
            if len(parts) < 3:
                continue
            code = parts[0].strip().lower()
            start = parts[1].strip()[:10]
            end = parts[2].strip()[:10]
            if code and start and end:
                periods.setdefault(code, []).append((start, end))
    return periods


def _load_delist_dates(path: Path) -> dict[str, str]:
    """读取股票退市日期映射。

    入参:
        path: Qlib all.txt 文件路径。
    出参:
        {小写股票代码: 退市日期}；仍在上市的股票不写入。
    边界:
        文件不存在时返回空字典。
    """
    delist_dates: dict[str, str] = {}
    if not path.exists():
        return delist_dates
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            parts = line.strip().split("\t")
            if len(parts) < 3:
                continue
            code = parts[0].strip().lower()
            delist_date = parts[2].strip()[:10]
            if code and delist_date and delist_date != "9999-12-31":
                delist_dates[code] = delist_date
    return delist_dates


def filter_predictions_by_pit(
    predictions: pd.DataFrame,
    instruments: str,
    qlib_data_dir: str | Path,
) -> pd.DataFrame:
    """按交易日过滤预测结果中的非股票池成分和已退市股票。

    入参:
        predictions: 含 MultiIndex(instrument, datetime) 或 (datetime, instrument) 的预测表。
        instruments: 股票池名称，对应 qlib_data_dir/instruments/{instruments}.txt。
        qlib_data_dir: Qlib 数据根目录。
    出参:
        过滤后的预测表，保持原始索引层级顺序，股票代码统一为小写。
    边界:
        空表原样返回；索引缺少 instrument/datetime 层级时抛出 ValueError。
    注意:
        不依赖 MultiIndex 元组顺序，避免把 Timestamp 误当股票代码处理。
    """
    if predictions is None or predictions.empty:
        return predictions
    index = predictions.index
    if not isinstance(index, pd.MultiIndex) or not {
        "instrument", "datetime"
    }.issubset(index.names):
        raise ValueError("预测结果索引必须同时包含 instrument 和 datetime 层级")

    normalized = predictions.copy()
    level_values = []
    for level_idx, name in enumerate(index.names):
        values = index.get_level_values(level_idx)
        if name == "instrument":
            values = pd.Index(values.astype(str).str.lower(), name=name)
        level_values.append(values)
    normalized.index = pd.MultiIndex.from_arrays(level_values, names=index.names)

    qlib_root = Path(qlib_data_dir)
    pool_periods = _load_pool_periods(qlib_root / "instruments" / f"{instruments}.txt")
    delist_dates = _load_delist_dates(qlib_root / "instruments" / "all.txt")

    inst_values = normalized.index.get_level_values("instrument")
    date_values = pd.to_datetime(
        normalized.index.get_level_values("datetime")
    ).strftime("%Y-%m-%d")
    keep_mask: list[bool] = []
    for inst, date_str in zip(inst_values, date_values):
        delist_date = delist_dates.get(inst, "9999-12-31")
        if date_str > delist_date:
            keep_mask.append(False)
            continue
        in_pool = any(
            start <= date_str <= end
            for start, end in pool_periods.get(inst, [])
        )
        keep_mask.append(in_pool)

    return normalized.loc[keep_mask].copy()
