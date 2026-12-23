"""基于真实候选池的组合净边际默认值校准。

功能:
    只读加载候选池、因子仓库与共享 A 股行情，按 ADMISSION_CUTOFF_DATE 构造
    无未来数据的行情面板，并复用生产组合评估实现执行预定义网格与时间分块审计。
入参:
    路径、horizon、候选池与网格常量；默认使用仓库标准位置。
出参:
    可 JSON 序列化的校准摘要，以及对应的中文 Markdown 报告。
边界:
    不修改候选池、warehouse、Qlib 数据或缓存；任何标签尾部越过截止日即截断。
    样本数量或数据完整性不足时 fail-closed，保持现有默认值。
异常:
    数据文件缺失或损坏按数据不可用记录，由最终决策保持默认值。
注意:
    所有模拟、资格掩码与交易成本均调用现有生产函数，不另写模拟口径。
"""

from __future__ import annotations

import json
import math
import os
import sqlite3
import warnings
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from qlworks.evaluation import ashare_portfolio as ap
from qlworks.evaluation.factor_stats import (
    _factor_direction_metadata,
    build_admission_window,
    load_warehouse_series,
)
from qlworks.evaluation.sw_mapping import SW_L1
from qlworks.pipeline_config import (
    ADMISSION_CUTOFF_DATE,
    ADMISSION_WINDOW_YEARS,
    HORIZON_SCAN,
    INSTRUMENTS,
    PORTFOLIO_GATE_COST_BPS,
    PORTFOLIO_GATE_INCLUDE_CANDIDATE_STANDALONE,
    PORTFOLIO_GATE_INCLUDE_PERIODS,
    PORTFOLIO_GATE_MAX_INDUSTRY_WEIGHT,
    PORTFOLIO_GATE_MAX_POSITION_WEIGHT,
    PORTFOLIO_GATE_MAX_SUBPERIOD_RETURN_DEGRADATION,
    PORTFOLIO_GATE_MAX_SUBPERIOD_SHARPE_DEGRADATION,
    PORTFOLIO_GATE_MIN_ABSOLUTE_NET_RETURN,
    PORTFOLIO_GATE_MIN_FACTOR_COVERAGE,
    PORTFOLIO_GATE_MIN_MARKET_COVERAGE,
    PORTFOLIO_GATE_MIN_NET_RETURN_MARGINAL,
    PORTFOLIO_GATE_MIN_NET_SHARPE_MARGINAL,
    PORTFOLIO_GATE_MIN_REBALANCE_PERIODS,
    PORTFOLIO_GATE_MIN_RETURN_COVERAGE,
    PORTFOLIO_GATE_MIN_SUBPERIOD_PERIODS,
    PORTFOLIO_GATE_REQUIRE_DIRECTION_CONSISTENCY,
    PORTFOLIO_GATE_TOP_K,
    admission_window_years_for_horizon,
)


CALIBRATION_SCHEMA_VERSION = "portfolio_net_marginal_calibration_v1"
MIN_ADMITTED_FACTORS_PER_HORIZON = 20
MIN_FOLDS_PER_HORIZON = 2
CALIBRATION_COST_BPS = tuple(dict.fromkeys((*PORTFOLIO_GATE_COST_BPS, 75.0)))

CURRENT_PORTFOLIO_CONFIG = {
    "label": "current",
    "top_k": PORTFOLIO_GATE_TOP_K,
    "max_position_weight": PORTFOLIO_GATE_MAX_POSITION_WEIGHT,
    "max_industry_weight": PORTFOLIO_GATE_MAX_INDUSTRY_WEIGHT,
}

PORTFOLIO_CONFIG_GRID = [
    CURRENT_PORTFOLIO_CONFIG,
    {
        "label": "concentrated_5x20",
        "top_k": 5,
        "max_position_weight": 0.20,
        "max_industry_weight": 0.30,
    },
    {
        "label": "tight_industry_20",
        "top_k": 10,
        "max_position_weight": 0.10,
        "max_industry_weight": 0.20,
    },
    {
        "label": "diversified_15",
        "top_k": 15,
        "max_position_weight": 0.10,
        "max_industry_weight": 0.30,
    },
]

_CURRENT_THRESHOLDS = {
    "min_net_return_marginal": PORTFOLIO_GATE_MIN_NET_RETURN_MARGINAL,
    "min_net_sharpe_marginal": PORTFOLIO_GATE_MIN_NET_SHARPE_MARGINAL,
    "max_subperiod_return_degradation": (
        PORTFOLIO_GATE_MAX_SUBPERIOD_RETURN_DEGRADATION
    ),
    "max_subperiod_sharpe_degradation": (
        PORTFOLIO_GATE_MAX_SUBPERIOD_SHARPE_DEGRADATION
    ),
    "coverage_floor": PORTFOLIO_GATE_MIN_FACTOR_COVERAGE,
}

POLICY_GRID = [
    {"label": "current", **_CURRENT_THRESHOLDS},
    {"label": "coverage_0.85", **_CURRENT_THRESHOLDS, "coverage_floor": 0.85},
    {"label": "coverage_0.90", **_CURRENT_THRESHOLDS, "coverage_floor": 0.90},
    {
        "label": "moderate_margin",
        "min_net_return_marginal": 0.005,
        "min_net_sharpe_marginal": 0.05,
        "max_subperiod_return_degradation": 0.01,
        "max_subperiod_sharpe_degradation": 0.05,
        "coverage_floor": 0.80,
    },
    {
        "label": "moderate_margin_high_coverage",
        "min_net_return_marginal": 0.005,
        "min_net_sharpe_marginal": 0.05,
        "max_subperiod_return_degradation": 0.01,
        "max_subperiod_sharpe_degradation": 0.05,
        "coverage_floor": 0.90,
    },
    {
        "label": "strict_margin_high_coverage",
        "min_net_return_marginal": 0.01,
        "min_net_sharpe_marginal": 0.10,
        "max_subperiod_return_degradation": 0.02,
        "max_subperiod_sharpe_degradation": 0.10,
        "coverage_floor": 0.90,
    },
]

TIME_BLOCK_SPECS = {
    5: [
        {
            "fold": "fold_2021",
            "train": ("2020-01-01", "2020-12-31"),
            "validation": ("2021-01-01", "2021-12-31"),
        },
        {
            "fold": "fold_2022",
            "train": ("2020-01-01", "2021-12-31"),
            "validation": ("2022-01-01", "2022-12-31"),
        },
    ],
    20: [
        {
            "fold": "fold_2020",
            "train": ("2018-01-01", "2019-12-31"),
            "validation": ("2020-01-01", "2020-12-31"),
        },
        {
            "fold": "fold_2021",
            "train": ("2018-01-01", "2020-12-31"),
            "validation": ("2021-01-01", "2021-12-31"),
        },
        {
            "fold": "fold_2022",
            "train": ("2018-01-01", "2021-12-31"),
            "validation": ("2022-01-01", "2022-12-31"),
        },
    ],
}


def current_gate_defaults() -> dict:
    """返回当前组合净边际门的规范化默认配置。

    入参: 无。
    出参: 可 JSON 序列化的默认值字典。
    边界: 仅描述当前生产默认值，不据此推断样本充分性。
    异常: 无。
    注意: 默认值单一来源为 qlworks.pipeline_config。
    """
    return {
        "top_k": PORTFOLIO_GATE_TOP_K,
        "max_position_weight": PORTFOLIO_GATE_MAX_POSITION_WEIGHT,
        "max_industry_weight": PORTFOLIO_GATE_MAX_INDUSTRY_WEIGHT,
        "cost_bps": list(PORTFOLIO_GATE_COST_BPS),
        "min_factor_coverage": PORTFOLIO_GATE_MIN_FACTOR_COVERAGE,
        "min_return_coverage": PORTFOLIO_GATE_MIN_RETURN_COVERAGE,
        "min_market_coverage": PORTFOLIO_GATE_MIN_MARKET_COVERAGE,
        "min_rebalance_periods": PORTFOLIO_GATE_MIN_REBALANCE_PERIODS,
        "min_subperiod_periods": PORTFOLIO_GATE_MIN_SUBPERIOD_PERIODS,
        "min_absolute_net_return": PORTFOLIO_GATE_MIN_ABSOLUTE_NET_RETURN,
        "min_absolute_net_sharpe": None,
        "min_net_return_marginal": PORTFOLIO_GATE_MIN_NET_RETURN_MARGINAL,
        "min_net_sharpe_marginal": PORTFOLIO_GATE_MIN_NET_SHARPE_MARGINAL,
        "max_subperiod_return_degradation": (
            PORTFOLIO_GATE_MAX_SUBPERIOD_RETURN_DEGRADATION
        ),
        "max_subperiod_sharpe_degradation": (
            PORTFOLIO_GATE_MAX_SUBPERIOD_SHARPE_DEGRADATION
        ),
        "require_direction_consistency": PORTFOLIO_GATE_REQUIRE_DIRECTION_CONSISTENCY,
        "include_candidate_standalone": PORTFOLIO_GATE_INCLUDE_CANDIDATE_STANDALONE,
        "include_periods": PORTFOLIO_GATE_INCLUDE_PERIODS,
    }


def load_qlib_calendar(qlib_data_dir: Path | str) -> pd.DatetimeIndex:
    """读取 Qlib 交易日历。

    入参: qlib_data_dir 为 Qlib 数据根目录。
    出参: 升序 DatetimeIndex。
    边界: 仅读取 calendars/day.txt，不修改数据。
    异常: 文件缺失或为空时抛出 FileNotFoundError/ValueError。
    注意: 时间隔离和标签尾部截断均以该交易日历为准。
    """
    path = Path(qlib_data_dir) / "calendars" / "day.txt"
    if not path.exists():
        raise FileNotFoundError(f"Qlib 交易日历不存在: {path}")
    values = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not values:
        raise ValueError(f"Qlib 交易日历为空: {path}")
    return pd.DatetimeIndex(pd.to_datetime(values)).sort_values().unique()


def _load_qlib_periods(qlib_data_dir: Path | str, instruments: str) -> list[tuple[str, str, str]]:
    """读取指定股票池的 PIT 区间。

    入参: qlib_data_dir 为数据根目录；instruments 为股票池名。
    出参: [(小写代码, 开始日期, 结束日期), ...]。
    边界: 9999-12-31 表示仍在上市，按字符串保留。
    异常: 文件缺失或为空时抛出异常，禁止静默回退到全市场。
    注意: 代码统一小写，与因子仓库和组合评估索引一致。
    """
    path = Path(qlib_data_dir) / "instruments" / f"{instruments}.txt"
    if not path.exists():
        raise FileNotFoundError(f"股票池文件不存在: {path}")
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if not parts:
            continue
        code = parts[0].lower()
        start = parts[1] if len(parts) > 1 else "1900-01-01"
        end = parts[2] if len(parts) > 2 else "9999-12-31"
        rows.append((code, start, end))
    if not rows:
        raise ValueError(f"股票池为空: {path}")
    return rows


def _read_bin_slice(path: Path, cal_start: int, cal_end: int) -> np.ndarray:
    """只读读取 Qlib .day.bin 并裁剪到指定日历区间。

    入参: path 为 bin 文件；cal_start/cal_end 为左闭右开日历索引。
    出参: 长度 cal_end-cal_start 的 float32 数组，缺失填 NaN。
    边界: 文件不存在视为缺失；头部非法时 fail-closed。
    异常: 头部非有限、负数或越界时抛出 ValueError。
    注意: 不写回数据文件，也不读取日历区间外的值。
    """
    out = np.full(max(cal_end - cal_start, 0), np.nan, dtype=np.float32)
    if cal_end <= cal_start or not path.exists():
        return out
    raw = np.fromfile(path, dtype="<f4")
    if raw.size == 0:
        return out
    header = float(raw[0])
    if not math.isfinite(header) or header < 0.0:
        raise ValueError(f"非法 bin 起始索引: {path}")
    start = int(header)
    values = raw[1:]
    src_start = max(start, cal_start)
    src_end = min(start + len(values), cal_end)
    if src_end > src_start:
        dst_start = src_start - cal_start
        dst_end = src_end - cal_start
        out[dst_start:dst_end] = values[src_start - start:src_end - start]
    return out


def _load_market_arrays(
    qlib_data_dir: Path,
    periods: Sequence[tuple[str, str, str]],
    calendar: pd.DatetimeIndex,
    cal_start: int,
    cal_end: int,
) -> tuple[list[str], dict[str, np.ndarray]]:
    """批量加载主板行情字段矩阵。

    入参: qlib_data_dir、PIT periods、交易日历与日历区间。
    出参: (小写代码列表, 字段矩阵字典)。
    边界: 仅加载与区间有交集的证券；缺失字段填 NaN。
    异常: bin 头部损坏时由 _read_bin_slice 抛出。
    注意: 只读取 open/close/volume/amount/circ_mv/sw_l1，不修改原始文件。
    """
    start_dt = calendar[cal_start]
    end_dt = calendar[cal_end - 1]
    selected = []
    for code, start, end in periods:
        pit_start = pd.Timestamp(start)
        pit_end = (
            pd.Timestamp.max
            if str(end).startswith("9999")
            else pd.Timestamp(end)
        )
        if max(pit_start, start_dt) <= min(pit_end, end_dt):
            selected.append((code, pit_start, pit_end))
    codes = [item[0] for item in selected]
    fields = ("open", "close", "volume", "amount", "circ_mv", "sw_l1")
    arrays = {
        field: np.full((len(selected), cal_end - cal_start), np.nan, dtype=np.float32)
        for field in fields
    }
    features_root = Path(qlib_data_dir) / "features"
    for pos, (code, _start, _end) in enumerate(selected):
        code_dir = features_root / code
        for field, matrix in arrays.items():
            matrix[pos] = _read_bin_slice(
                code_dir / f"{field}.day.bin", cal_start, cal_end
            )
    # 返回 periods 供调用方按 PIT 区间构造掩码。
    arrays["_pit_start"] = np.asarray(
        [item[1].value for item in selected], dtype=np.int64
    )
    arrays["_pit_end"] = np.asarray(
        [
            pd.Timestamp.max.value
            if item[2] == pd.Timestamp.max
            else item[2].value
            for item in selected
        ],
        dtype=np.int64,
    )
    return codes, arrays


def _decode_industry_values(
    values: np.ndarray,
    qlib_data_dir: Path,
) -> tuple[np.ndarray, float]:
    """映射申万一级行业并返回原始覆盖率。

    入参: values 为 sw_l1 原始数值数组；qlib_data_dir 提供编码映射。
    出参: (字符串行业数组, 原始非空覆盖率)。
    边界: 未识别编码归为 Unknown；空值不伪造行业。
    异常: 映射 JSON 损坏时仅使用内置 SW_L1，避免阻断行情审计。
    注意: 生产组合面板最终把 Unknown 视作可用分类，审计保留原始覆盖率。
    """
    mapping: dict[float, str] = {float(code): name for code, name in SW_L1.items()}
    mapping_path = Path(qlib_data_dir) / "sw_industry_mapping.json"
    if mapping_path.exists():
        try:
            payload = json.loads(mapping_path.read_text(encoding="utf-8"))
            for name, code in (payload.get("l1") or {}).items():
                mapping.setdefault(float(code), str(name))
        except Exception:
            pass
    flat = np.asarray(values, dtype=np.float64).reshape(-1)
    raw_coverage = float(np.isfinite(flat).mean()) if len(flat) else 0.0
    out = np.full(len(flat), "Unknown", dtype=object)
    finite = np.isfinite(flat)
    for value in np.unique(flat[finite]):
        out[finite & (flat == value)] = mapping.get(float(value), "Unknown")
    return out, raw_coverage


def build_market_panel(
    qlib_data_dir: Path | str,
    horizon: int,
    window_start: str,
    cutoff_date: str = ADMISSION_CUTOFF_DATE,
    instruments: str = INSTRUMENTS,
    include_prices: bool = False,
) -> dict:
    """构造截止日前共享行情面板与原始远期收益。

    入参:
        qlib_data_dir: Qlib 数据根目录。
        horizon: 持有交易日数。
        window_start: 准入研究窗口起点。
        cutoff_date: 严格不含的准入截止日。
        instruments: 股票池名称。
        include_prices: 为 True 时额外返回信号日收盘价、T+1 开盘价与执行日，
            供离线执行滑点审计；默认关闭以控制生产校准内存占用。
    出参:
        含 forward_returns、market_panel 与数据审计的字典。
    边界:
        只加载 cutoff_date 之前交易日；信号日尾部剔除 horizon 个交易日，
        确保 T+1 开盘买入至 T+horizon 收盘全部在截止日前完成。
    异常:
        窗口倒挂或交易日不足时抛出 ValueError，由上层 fail-closed。
    注意:
        收益与 entry_gap 均由共享 Qlib 行情计算，不读取候选池结果。
    """
    qdir = Path(qlib_data_dir)
    h = int(horizon)
    if h <= 0:
        raise ValueError("horizon 必须为正整数")
    calendar = load_qlib_calendar(qdir)
    cutoff_ts = pd.Timestamp(cutoff_date)
    start_ts = pd.Timestamp(window_start)
    cal_start = int(np.searchsorted(calendar, start_ts, side="left"))
    cal_end = int(np.searchsorted(calendar, cutoff_ts, side="left"))
    if cal_end - cal_start <= h:
        raise ValueError(f"截止日前交易日不足: {window_start} ~ {cutoff_date}")
    dates = calendar[cal_start:cal_end]
    periods = _load_qlib_periods(qdir, instruments)
    codes, arrays = _load_market_arrays(qdir, periods, calendar, cal_start, cal_end)
    if not codes:
        raise ValueError("股票池与准入窗口无交集")

    n_dates = len(dates)
    safe_signal_count = n_dates - h
    signal_dates = dates[:safe_signal_count]
    open_ = arrays["open"].astype(np.float64, copy=False)
    close = arrays["close"].astype(np.float64, copy=False)
    with np.errstate(divide="ignore", invalid="ignore"):
        forward_matrix = np.full((len(codes), n_dates), np.nan, dtype=np.float64)
        forward_matrix[:, :safe_signal_count] = (
            close[:, h:n_dates] / open_[:, 1:safe_signal_count + 1] - 1.0
        )
        entry_gap_matrix = np.full((len(codes), n_dates), np.nan, dtype=np.float64)
        entry_gap_matrix[:, : n_dates - 1] = open_[:, 1:] / close[:, :-1] - 1.0
        change_matrix = np.full((len(codes), n_dates), np.nan, dtype=np.float64)
        change_matrix[:, 1:] = close[:, 1:] / close[:, :-1] - 1.0

    pit_mask = np.zeros((len(codes), safe_signal_count), dtype=bool)
    signal_ns = signal_dates.asi8
    for pos in range(len(codes)):
        start_ns = int(arrays["_pit_start"][pos])
        end_ns = int(arrays["_pit_end"][pos])
        pit_mask[pos] = (signal_ns >= start_ns) & (signal_ns <= end_ns)
    inst_pos, date_pos = np.nonzero(pit_mask)
    inst_arr = np.asarray(codes, dtype=object)[inst_pos]
    dt_arr = signal_dates[date_pos]
    index = pd.MultiIndex.from_arrays(
        [inst_arr, dt_arr], names=["instrument", "datetime"]
    )

    industry, industry_raw_coverage = _decode_industry_values(
        arrays["sw_l1"][inst_pos, date_pos], qdir
    )
    market = pd.DataFrame(
        {
            "industry": industry,
            "volume": arrays["volume"][inst_pos, date_pos].astype(float),
            "change_pct": change_matrix[inst_pos, date_pos],
            "amount": arrays["amount"][inst_pos, date_pos].astype(float),
            "entry_gap": entry_gap_matrix[inst_pos, date_pos],
        },
        index=index,
    )
    if include_prices:
        market["close_price"] = close[inst_pos, date_pos]
        market["next_open_price"] = open_[inst_pos, date_pos + 1]
        market["execution_date"] = dates[date_pos + 1]
    forward = pd.Series(
        forward_matrix[inst_pos, date_pos],
        index=index,
        name=f"LABEL_{h}D",
    )
    market["industry"] = market["industry"].fillna("Unknown").astype(str)
    audit = {
        "horizon": h,
        "window_start": str(window_start),
        "cutoff_date": str(cutoff_date),
        "loaded_first_date": dates[0].date().isoformat(),
        "loaded_last_date": dates[-1].date().isoformat(),
        "safe_signal_first_date": signal_dates[0].date().isoformat(),
        "safe_signal_last_date": signal_dates[-1].date().isoformat(),
        "loaded_trading_days": int(n_dates),
        "safe_signal_days": int(safe_signal_count),
        "rows": int(len(index)),
        "unique_instruments": int(index.get_level_values("instrument").nunique()),
        "last_signal_exit_date": dates[-1].date().isoformat(),
        "labels_settle_before_cutoff": bool(dates[-1] < cutoff_ts),
        "industry_raw_coverage": industry_raw_coverage,
        "includes_execution_prices": bool(include_prices),
    }
    return {
        "forward": forward,
        "market": market,
        "audit": audit,
        "calendar": calendar,
    }


def _percentile_summary(values: Sequence[float]) -> dict:
    """计算覆盖率/指标经验分位摘要。"""
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return {"count": 0, "min": None, "p01": None, "p05": None,
                "p10": None, "p25": None, "p50": None, "mean": None, "max": None}
    return {
        "count": int(len(arr)),
        "min": float(np.min(arr)),
        "p01": float(np.percentile(arr, 1)),
        "p05": float(np.percentile(arr, 5)),
        "p10": float(np.percentile(arr, 10)),
        "p25": float(np.percentile(arr, 25)),
        "p50": float(np.percentile(arr, 50)),
        "mean": float(np.mean(arr)),
        "max": float(np.max(arr)),
    }


def _finite_mean(values) -> float:
    """返回有限值均值；无有效值返回 0。"""
    arr = pd.to_numeric(pd.Series(values), errors="coerce").to_numpy(dtype=float)
    finite = arr[np.isfinite(arr)]
    return float(finite.mean()) if len(finite) else 0.0


def _coverage_by_year(series: pd.Series, name: str) -> list[dict]:
    """按年份计算有限值覆盖率。"""
    values = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
    years = series.index.get_level_values("datetime").year
    rows = []
    for year in sorted(pd.unique(years)):
        pos = np.asarray(years == year)
        rows.append({
            "year": int(year),
            "name": name,
            "rows": int(pos.sum()),
            "coverage": float(np.isfinite(values[pos]).mean()) if pos.any() else 0.0,
        })
    return rows


def _coverage_for_dates(
    target: pd.Series,
    start: str,
    end: str,
) -> float:
    """计算序列在指定日期闭区间内的有限覆盖率。"""
    if target is None or len(target) == 0:
        return 0.0
    dts = target.index.get_level_values("datetime")
    mask = (dts >= pd.Timestamp(start)) & (dts <= pd.Timestamp(end))
    if not mask.any():
        return 0.0
    values = pd.to_numeric(target[mask], errors="coerce").to_numpy(dtype=float)
    return float(np.isfinite(values).mean())


def load_candidate_pool(pool_path: Path | str) -> dict:
    """只读加载真实候选池。

    入参: pool_path 为 candidate_pool.json 路径。
    出参: 原 JSON 数据字典。
    边界: 仅读取 admitted 分组；缺失文件时 fail-closed。
    异常: JSON 损坏或结构非法时抛出异常。
    注意: 不写回候选池或统计字段。
    """
    path = Path(pool_path)
    if not path.exists():
        raise FileNotFoundError(f"候选池不存在: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("候选池 JSON 顶层必须为对象")
    return data


def admitted_candidates_by_horizon(pool: Mapping) -> dict[int, list[dict]]:
    """按 horizon 分组已准入候选并校验预评估方向。

    入参: pool 为候选池 JSON 字典。
    出参: {horizon: [候选元数据, ...]}。
    边界: 仅纳入 status 为空或 admitted 且有合法方向的条目。
    异常: 非字典条目不参与，不中断整体审计。
    注意: 方向来自候选池元数据，禁止由评估区间收益推断。
    """
    grouped: dict[int, list[dict]] = {}
    for item in pool.get("factors") or []:
        if not isinstance(item, dict):
            continue
        if item.get("status") not in (None, "admitted"):
            continue
        name = str(item.get("name") or "").strip()
        direction = _factor_direction_metadata(item)
        if not name or direction is None:
            continue
        try:
            horizon = int(item.get("label_horizon") or 5)
        except (TypeError, ValueError):
            horizon = 5
        grouped.setdefault(horizon, []).append({
            "name": name,
            "horizon": horizon,
            "direction": direction,
            "family": item.get("category") or "",
            "tier": item.get("tier") or "",
            "status": item.get("status") or "admitted",
        })
    for items in grouped.values():
        items.sort(key=lambda row: row["name"])
    return grouped


def _resolve_safe_block(
    calendar: pd.DatetimeIndex,
    start: str,
    end: str,
    cutoff_date: str,
    horizon: int,
) -> Optional[dict]:
    """将自然时间块裁剪为标签可完全结算的信号日区间。

    入参: 交易日历、块起止、准入截止日与 horizon。
    出参: 含 start/end/purged_tail_days/signals 的字典；不足返回 None。
    边界: 结束日严格早于截止日，并向前剔除 horizon 个交易日。
    异常: 无。
    注意: 训练块与后续验证块因此不会共享跨期标签。
    """
    cutoff_ts = pd.Timestamp(cutoff_date)
    start_ts = pd.Timestamp(start)
    end_ts = min(pd.Timestamp(end), cutoff_ts - pd.Timedelta(days=1))
    first_idx = int(np.searchsorted(calendar, start_ts, side="left"))
    cutoff_idx = int(np.searchsorted(calendar, cutoff_ts, side="left"))
    end_idx = min(
        int(np.searchsorted(calendar, end_ts, side="right")) - 1,
        cutoff_idx - 1,
    )
    signal_end_idx = end_idx - int(horizon)
    if first_idx > signal_end_idx or signal_end_idx < 0:
        return None
    return {
        "start": calendar[first_idx].date().isoformat(),
        "end": calendar[signal_end_idx].date().isoformat(),
        "requested_end": str(end),
        "purged_tail_trading_days": int(horizon),
        "signal_days": int(signal_end_idx - first_idx + 1),
        "labels_settle_by": calendar[end_idx].date().isoformat(),
    }


def build_time_folds(
    calendar: pd.DatetimeIndex,
    horizon: int,
    cutoff_date: str = ADMISSION_CUTOFF_DATE,
) -> list[dict]:
    """构造训练块选参、后续块验证的滚动时间分块。

    入参: 交易日历、horizon、准入截止日。
    出参: 每个 fold 含 purged 后的 train/validation 信号区间。
    边界: 所有区间严格早于 cutoff_date；未配置的 horizon 返回空列表。
    异常: 无。
    注意: 最终验证块同样按 horizon 截尾，避免标签尾部触碰截止日后数据。
    """
    specs = TIME_BLOCK_SPECS.get(int(horizon), [])
    folds = []
    for spec in specs:
        train = _resolve_safe_block(
            calendar, *spec["train"], cutoff_date, horizon
        )
        validation = _resolve_safe_block(
            calendar, *spec["validation"], cutoff_date, horizon
        )
        if train is None or validation is None:
            continue
        folds.append({
            "fold": spec["fold"],
            "train": train,
            "validation": validation,
            "strict_time_order": bool(train["end"] < validation["start"]),
        })
    return folds


def build_factor_series(
    warehouse_root: Path | str,
    entries: Sequence[Mapping],
    panel_index: pd.MultiIndex,
    start: str,
    end: str,
) -> tuple[dict[str, pd.Series], list[dict]]:
    """按生产 warehouse 加载器读取候选因子并对齐组合面板。

    入参: warehouse_root、候选条目、组合面板索引与起止日期。
    出参: ({因子名: Series}, 因子审计行列表)。
    边界: 缺失因子保留空序列并显式标记，由上层 fail-closed。
    异常: 生产读取器内部捕获单文件错误并返回 None。
    注意: 因子名称写入 Series.name，供校准进程内精确缓存识别。
    """
    root = Path(warehouse_root)
    series_map: dict[str, pd.Series] = {}
    audit_rows = []
    for entry in entries:
        name = str(entry["name"])
        raw = load_warehouse_series(root, name, start, end)
        if raw is None or raw.empty:
            aligned = pd.Series(np.nan, index=panel_index, name=name, dtype=float)
            status = "missing"
        else:
            aligned = raw.reindex(panel_index).astype(float)
            aligned.name = name
            status = "ok"
        series_map[name] = aligned
        finite = np.isfinite(aligned.to_numpy(dtype=float))
        audit_rows.append({
            "name": name,
            "horizon": int(entry.get("horizon") or 5),
            "direction": entry.get("direction"),
            "family": entry.get("family"),
            "tier": entry.get("tier"),
            "status": status,
            "coverage": float(finite.mean()) if len(finite) else 0.0,
            "warehouse_rows_in_window": int(0 if raw is None else len(raw)),
        })
    return series_map, audit_rows


def audit_market_and_implementability(
    forward: pd.Series,
    market: pd.DataFrame,
    horizon: int,
    qlib_data_dir: Path | str,
) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """审计行情字段覆盖与 T+1 可实施持仓覆盖。

    入参: 对齐后的远期收益、市场面板、horizon 与 Qlib 根目录。
    出参: (审计字典, 执行对齐市场, 共享资格掩码)。
    边界: 仅在组合调仓日检查资格，避免全样本逐日重复昂贵权限计算。
    异常: 共享掩码数据缺失时向上抛出，由上层 fail-closed。
    注意: 资格、停牌、涨跌停全部复用 build_ashare_mask 与生产对齐函数。
    """
    step = max(int(horizon), 1)
    forward_norm = ap._normalise_portfolio_series(forward, name="forward")
    if forward_norm is None:
        raise ValueError("远期收益序列无法规范化为组合索引")
    all_dates = list(
        forward_norm.index.get_level_values("datetime").unique().sort_values()
    )
    rebalance_dates = all_dates[::step]
    normalized_market = ap._normalise_market_panel(market)
    if normalized_market is None:
        raise ValueError("市场面板无法规范化为组合索引")
    execution_market = ap._execution_aligned_market(
        normalized_market, forward_norm.index
    )
    rebalance_set = set(rebalance_dates)
    sim_index = forward_norm.index[
        forward_norm.index.get_level_values("datetime").isin(rebalance_set)
    ]
    base_panel = execution_market.reindex(sim_index).copy()
    base_panel["ret"] = forward_norm.reindex(sim_index).astype(float)
    base_panel["industry"] = base_panel["industry"].fillna("Unknown").astype(str)
    for col in ("amount", "volume"):
        base_panel[col] = pd.to_numeric(base_panel[col], errors="coerce").astype(float)
    mask = ap.build_ashare_mask(
        base_panel,
        data_dir=Path(qlib_data_dir),
        execution_dates=base_panel.get("execution_date"),
    )
    ret_ok = pd.to_numeric(
        forward_norm.reindex(sim_index), errors="coerce"
    ).notna()
    gap_ok = pd.to_numeric(
        base_panel.get("entry_gap"), errors="coerce"
    ).notna()
    can_buy = mask["can_buy"].astype(bool)
    audit = {
        "rows": int(len(base_panel)),
        "rebalance_periods": int(len(rebalance_dates)),
        "rebalance_first_date": (
            rebalance_dates[0].date().isoformat() if rebalance_dates else None
        ),
        "rebalance_last_date": (
            rebalance_dates[-1].date().isoformat() if rebalance_dates else None
        ),
        "research_eligible_rate": float(mask["research_eligible"].mean()),
        "can_buy_rate": float(can_buy.mean()),
        "can_sell_rate": float(mask["can_sell"].mean()),
        "t1_implementable_rate": float((can_buy & ret_ok & gap_ok).mean()),
        "suspended_rate": float(mask["suspended"].mean()),
        "limit_up_rate": float(mask["limit_up"].mean()),
        "limit_down_rate": float(mask["limit_down"].mean()),
    }
    return audit, execution_market, mask


def _coverage_snapshot(
    forward: pd.Series,
    market: pd.DataFrame,
    factor_series: Mapping[str, pd.Series],
    start: str,
    end: str,
) -> dict:
    """计算指定日期闭区间内的生产口径覆盖率。"""
    dts = forward.index.get_level_values("datetime")
    mask = (dts >= pd.Timestamp(start)) & (dts <= pd.Timestamp(end))
    market_cov = {}
    for col in ("industry", "volume", "amount", "entry_gap"):
        if col not in market.columns or not mask.any():
            market_cov[col] = 0.0
            continue
        values = market.loc[mask, col]
        if pd.api.types.is_numeric_dtype(values) and not pd.api.types.is_bool_dtype(values):
            arr = pd.to_numeric(values, errors="coerce").to_numpy(dtype=float)
            market_cov[col] = float(np.isfinite(arr).mean())
        else:
            text = values.astype(str).str.strip()
            market_cov[col] = float((values.notna() & (text != "")).mean())
    return {
        "returns": _coverage_for_dates(forward, start, end),
        "factor": {
            name: _coverage_for_dates(series, start, end)
            for name, series in factor_series.items()
        },
        "market": market_cov,
    }


def _coverage_failure_reasons(coverage: Mapping, floor: float) -> list[str]:
    """按生产门口径返回覆盖率失败原因。"""
    reasons = []
    if float(coverage.get("returns", 0.0)) < float(floor):
        reasons.append("return_coverage_low")
    for name, value in (coverage.get("factor") or {}).items():
        if float(value) < float(floor):
            reasons.append(f"factor_coverage_low:{name}")
    market_cov = coverage.get("market") or {}
    if float(market_cov.get("entry_gap", 0.0)) < float(floor):
        reasons.append("entry_gap_coverage_low")
    if float(market_cov.get("volume", 0.0)) < float(floor):
        reasons.append("suspension_mask_source_missing")
    return reasons


def _audit_eligibility_sources(qlib_data_dir: Path | str) -> dict:
    """审计共享资格数据文件是否存在及是否可读。

    入参: qlib_data_dir 为 Qlib 数据根目录。
    出参: all.txt、st_periods.csv 与交易日历的存在性/行数摘要。
    边界: 只读文件，不修改许可状态或缓存。
    异常: 编码或读取错误记为 error 字段，由调用方 fail-closed。
    注意: 文件存在不代表逐行覆盖率，逐行效果由 implementability 审计给出。
    """
    qdir = Path(qlib_data_dir)
    items = {
        "calendar": qdir / "calendars" / "day.txt",
        "instruments_all": qdir / "instruments" / "all.txt",
        "st_periods": qdir / "instruments" / "st_periods.csv",
    }
    out = {}
    for key, path in items.items():
        try:
            lines = (
                [
                    line
                    for line in path.read_text(encoding="utf-8").splitlines()
                    if line.strip()
                ]
                if path.exists()
                else []
            )
            out[key] = {
                "exists": bool(path.exists()),
                "rows": int(
                    max(len(lines) - (1 if key == "st_periods" else 0), 0)
                ),
                "ready": bool(path.exists() and len(lines) > 0),
            }
        except Exception as exc:
            out[key] = {
                "exists": bool(path.exists()),
                "rows": 0,
                "ready": False,
                "error": f"{type(exc).__name__}: {exc}",
            }
    out["st_mask_source_ready"] = bool(
        out["instruments_all"]["ready"] and out["st_periods"]["exists"]
    )
    return out


def _repo_relative_posix(path: Path | str, repo_root: Path | str) -> str:
    """把路径规范化为相对仓库根目录的 POSIX 字符串。

    入参:
        path: 待记录路径，可为绝对或相对路径。
        repo_root: 仓库根目录。
    出参:
        同一磁盘内返回相对仓库根的 POSIX 路径（可含 `..`）；跨盘无法相对时
        保留 POSIX 绝对路径，避免伪造不存在的相对位置。
    边界:
        使用 abspath 而非 resolve，保留仓库内 junction 的逻辑相对路径。
    异常:
        跨盘路径触发 relpath ValueError 时回退为 POSIX 绝对路径。
    注意:
        报告仅记录稳定路径，不改变实际文件读写行为。
    """
    root_abs = os.path.abspath(os.fspath(repo_root))
    raw = os.fspath(path)
    path_abs = (
        os.path.abspath(raw)
        if os.path.isabs(raw)
        else os.path.abspath(os.path.join(root_abs, raw))
    )
    try:
        rel = os.path.relpath(path_abs, root_abs)
    except ValueError:
        return Path(raw).as_posix()
    return Path(rel).as_posix()


def _source_inventory(
    repo_root: Path,
    qlib_data_dir: Path,
    pool_file: Path,
    warehouse_root: Path,
    candidate_names: Sequence[str],
    instruments: str = INSTRUMENTS,
) -> dict:
    """只读盘点候选池、数据库、仓库、深评缓存与 Qlib 数据截止日。

    入参: 仓库根、数据路径与已准入因子名列表。
    出参: 可 JSON 序列化的数据源清单。
    边界: SQLite 以 mode=ro 打开，缓存仅读取 Parquet 字段元数据。
    异常: 单数据源读取失败记入对应 error 字段，不伪造统计。
    注意: 既有 deep_aux 缓存缺 entry_gap/amount 时，校准改为只读 Qlib bin。
    """
    root = Path(repo_root)
    qlib_root = Path(qlib_data_dir)
    if not qlib_root.is_absolute():
        qlib_root = root / qlib_root
    warehouse = Path(warehouse_root)
    if not warehouse.is_absolute():
        warehouse = root / warehouse
    pool = Path(pool_file)
    if not pool.is_absolute():
        pool = root / pool
    calendar = load_qlib_calendar(qlib_root)
    periods = _load_qlib_periods(qlib_root, instruments)
    pool_payload = load_candidate_pool(pool)
    pool_meta = pool_payload.get("_meta") or {}
    warehouse_present = [
        name
        for name in candidate_names
        if (warehouse / name / "data.parquet").exists()
    ]
    out = {
        "candidate_pool": {
            "path": _repo_relative_posix(pool, root),
            "size_bytes": int(pool.stat().st_size) if pool.exists() else 0,
            "set_version": pool_meta.get("set_version"),
            "updated_at": pool_meta.get("updated_at"),
        },
        "warehouse": {
            "path": _repo_relative_posix(warehouse, root),
            "candidate_count": int(len(candidate_names)),
            "present_count": int(len(warehouse_present)),
            "missing": sorted(set(candidate_names) - set(warehouse_present)),
        },
        "qlib_data": {
            "path": _repo_relative_posix(qlib_root, root),
            "calendar_first_date": calendar[0].date().isoformat(),
            "calendar_last_date": calendar[-1].date().isoformat(),
            "calendar_rows": int(len(calendar)),
            "main_board_instruments": int(len(periods)),
        },
        "deep_eval_cache": {
            "path": _repo_relative_posix(
                root / "factor_data" / "mining" / "cache" / "deep_eval",
                root,
            ),
            "files": [],
            "note": "仅审计既有深评缓存；缺 entry_gap/amount 时由只读 Qlib 字段补足",
        },
        "trials_db": {
            "path": _repo_relative_posix(
                root / "factor_data" / "mining" / "trials.db",
                root,
            ),
        },
    }
    cache_dir = root / "factor_data" / "mining" / "cache" / "deep_eval"
    if cache_dir.exists():
        try:
            import pyarrow.parquet as pq

            for path in sorted(cache_dir.glob("*.parquet")):
                schema = pq.ParquetFile(path).schema
                columns = list(schema.names)
                out["deep_eval_cache"]["files"].append({
                    "name": path.name,
                    "size_bytes": int(path.stat().st_size),
                    "columns": columns,
                    "has_entry_gap": "entry_gap" in columns,
                    "has_amount": "amount" in columns,
                })
        except Exception as exc:
            out["deep_eval_cache"]["error"] = f"{type(exc).__name__}: {exc}"

    db_path = root / "factor_data" / "mining" / "trials.db"
    if db_path.exists():
        try:
            uri = f"file:{db_path.as_posix()}?mode=ro"
            with sqlite3.connect(uri, uri=True) as conn:
                cur = conn.cursor()
                for table in (
                    "factor_assets",
                    "trials",
                    "catalog_runs",
                    "factor_versions",
                ):
                    try:
                        count = cur.execute(
                            f"SELECT COUNT(*) FROM {table}"
                        ).fetchone()[0]
                    except Exception:
                        count = None
                    out["trials_db"][f"{table}_rows"] = count
                try:
                    cutoff = cur.execute(
                        "SELECT MAX(data_cutoff) FROM catalog_runs"
                    ).fetchone()[0]
                except Exception:
                    cutoff = None
                out["trials_db"]["latest_data_cutoff"] = cutoff
            out["trials_db"]["read_only"] = True
        except Exception as exc:
            out["trials_db"]["error"] = f"{type(exc).__name__}: {exc}"
    else:
        out["trials_db"]["exists"] = False
    return out


def _assemble_horizon_audit(
    panel: Mapping,
    factor_series: Mapping[str, pd.Series],
    factor_audit: Sequence[Mapping],
    impl_audit: Mapping,
    fold_specs: Sequence[Mapping],
) -> dict:
    """汇总单个 horizon 的行情、因子与时间块审计。"""
    forward = panel["forward"]
    market = panel["market"]
    factor_coverage_rows = []
    for name, series in factor_series.items():
        finite = np.isfinite(series.to_numpy(dtype=float))
        factor_coverage_rows.append({
            "name": name,
            "coverage": float(finite.mean()) if len(finite) else 0.0,
        })
    market_rows = []
    for col in ("volume", "amount", "entry_gap"):
        values = pd.to_numeric(
            market[col], errors="coerce"
        ).to_numpy(dtype=float)
        market_rows.append({
            "column": col,
            "coverage": float(np.isfinite(values).mean()),
        })
    factor_coverage_by_year = [
        {
            "name": factor_row["name"],
            "year": int(year_row["year"]),
            "coverage": float(year_row["coverage"]),
        }
        for factor_row in factor_audit
        for year_row in _coverage_by_year(
            factor_series[factor_row["name"]],
            factor_row["name"],
        )
    ]
    factor_count_by_year: dict[str, int] = {}
    for row in factor_coverage_by_year:
        if row["coverage"] > 0.0:
            key = str(row["year"])
            factor_count_by_year[key] = factor_count_by_year.get(key, 0) + 1
    return {
        **panel["audit"],
        "factor_audit": list(factor_audit),
        "factor_count_by_year": factor_count_by_year,
        "factor_coverage_by_year": factor_coverage_by_year,
        "factor_coverage_summary": {
            "per_factor": factor_coverage_rows,
            "all_factor_years": _percentile_summary(
                [
                    year_row["coverage"]
                    for factor_row in factor_audit
                    for year_row in _coverage_by_year(
                        factor_series[factor_row["name"]],
                        factor_row["name"],
                    )
                ]
            ),
            "factor_overall": _percentile_summary(
                [row["coverage"] for row in factor_coverage_rows]
            ),
        },
        "return_coverage_by_year": _coverage_by_year(forward, "returns"),
        "return_coverage_summary": _percentile_summary(
            [
                row["coverage"]
                for row in _coverage_by_year(forward, "returns")
            ]
        ),
        "market_coverage_by_year": {
            col: list(_coverage_by_year(market[col], col))
            for col in ("volume", "amount", "entry_gap")
        },
        "market_coverage_summary": {
            col: _percentile_summary(
                [
                    row["coverage"]
                    for row in _coverage_by_year(market[col], col)
                ]
            )
            for col in ("volume", "amount", "entry_gap")
        },
        "market_coverage_overall": market_rows,
        "implementability": dict(impl_audit),
        "time_folds": list(fold_specs),
    }


@contextmanager
def _cached_production_evaluation():
    """在校准进程内缓存与配置无关的相同生产计算结果。

    说明:
        仅缓存 _execution_aligned_market、build_ashare_mask、逐日排名与逐日 IC；
        模拟本体、交易成本与全部门控仍由 evaluate_portfolio_net_marginal 执行。
        退出上下文后恢复原函数，不污染其他调用方。
    """
    originals = {
        "exec": ap._execution_aligned_market,
        "mask": ap.build_ashare_mask,
        "rank": ap._percentile_rank_by_date,
        "ic": ap._daily_ic,
    }
    caches = {"exec": {}, "mask": {}, "rank": {}, "ic": {}}

    def cached_exec(market, index):
        key = (
            len(market),
            len(index),
            str(index[0]) if len(index) else "",
            str(index[-1]) if len(index) else "",
            tuple(market.columns),
        )
        if key not in caches["exec"]:
            caches["exec"][key] = originals["exec"](market, index)
        return caches["exec"][key]

    def cached_mask(panel, **kwargs):
        execution_dates = kwargs.get("execution_dates")
        if isinstance(execution_dates, pd.Series):
            exec_first = str(execution_dates.iloc[0])
            exec_last = str(execution_dates.iloc[-1])
        else:
            exec_first = exec_last = str(execution_dates)
        key = (
            len(panel),
            str(panel.index[0]) if len(panel) else "",
            str(panel.index[-1]) if len(panel) else "",
            tuple(panel.columns),
            exec_first,
            exec_last,
        )
        if key not in caches["mask"]:
            caches["mask"][key] = originals["mask"](panel, **kwargs)
        return caches["mask"][key]

    def cached_rank(series):
        key = (
            str(series.name),
            len(series),
            str(series.index[0]) if len(series) else "",
            str(series.index[-1]) if len(series) else "",
        )
        if key not in caches["rank"]:
            caches["rank"][key] = originals["rank"](series)
        return caches["rank"][key]

    def cached_ic(signal, forward_returns, *, min_cross_section):
        key = (
            str(signal.name),
            len(signal),
            str(signal.index[0]) if len(signal) else "",
            str(signal.index[-1]) if len(signal) else "",
            int(min_cross_section),
        )
        if key not in caches["ic"]:
            caches["ic"][key] = originals["ic"](
                signal, forward_returns, min_cross_section=min_cross_section
            )
        return caches["ic"][key]

    ap._execution_aligned_market = cached_exec
    ap.build_ashare_mask = cached_mask
    ap._percentile_rank_by_date = cached_rank
    ap._daily_ic = cached_ic
    try:
        yield caches
    finally:
        ap._execution_aligned_market = originals["exec"]
        ap.build_ashare_mask = originals["mask"]
        ap._percentile_rank_by_date = originals["rank"]
        ap._daily_ic = originals["ic"]


def _run_production_evaluation(
    pool_series: Mapping[str, pd.Series],
    candidate_name: str,
    candidate_series: pd.Series,
    directions: Mapping[str, str],
    forward: pd.Series,
    market: pd.DataFrame,
    qlib_data_dir: Path | str,
    horizon: int,
    portfolio_config: Mapping,
) -> dict:
    """调用生产组合净边际评估并提取配置/策略网格所需指标。"""
    pool_directions = {
        name: directions[name]
        for name in pool_series
        if name in directions
    }
    candidate_named = candidate_series.copy()
    candidate_named.name = candidate_name
    return ap.evaluate_portfolio_net_marginal(
        pool_series,
        candidate_named,
        forward,
        market_panel=market,
        pool_directions=pool_directions,
        candidate_direction=directions.get(candidate_name),
        qlib_data_dir=Path(qlib_data_dir),
        horizon=int(horizon),
        rebalance_days=int(horizon),
        top_k=int(portfolio_config["top_k"]),
        max_position_weight=float(portfolio_config["max_position_weight"]),
        max_industry_weight=float(portfolio_config["max_industry_weight"]),
        cost_bps_scenarios=tuple(CALIBRATION_COST_BPS),
        min_factor_coverage=0.0,
        min_return_coverage=0.0,
        min_market_coverage=0.0,
        min_rebalance_periods=PORTFOLIO_GATE_MIN_REBALANCE_PERIODS,
        min_subperiod_periods=PORTFOLIO_GATE_MIN_SUBPERIOD_PERIODS,
        min_absolute_net_return=-1.0,
        min_absolute_net_sharpe=None,
        min_net_return_marginal=0.0,
        min_net_sharpe_marginal=0.0,
        max_subperiod_return_degradation=0.0,
        max_subperiod_sharpe_degradation=0.0,
        require_direction_consistency=PORTFOLIO_GATE_REQUIRE_DIRECTION_CONSISTENCY,
        include_candidate_standalone=False,
        include_periods=True,
    )


def _periods_frame(periods: Optional[Sequence[Mapping]]) -> pd.DataFrame:
    """将生产评估返回的逐期明细转为 DataFrame。"""
    if not periods:
        return pd.DataFrame()
    frame = pd.DataFrame(periods).copy()
    frame["datetime"] = pd.to_datetime(frame["datetime"])
    for col in (
        "gross_return", "net_return", "cost", "turnover", "gross_exposure",
    ):
        if col not in frame.columns:
            frame[col] = 0.0
        frame[col] = pd.to_numeric(frame[col], errors="coerce").fillna(0.0)
    return frame.sort_values("datetime").reset_index(drop=True)


def _slice_periods(frame: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    """按日期闭区间切取逐期组合明细。"""
    if frame.empty:
        return frame.copy()
    mask = (frame["datetime"] >= pd.Timestamp(start)) & (
        frame["datetime"] <= pd.Timestamp(end)
    )
    return frame.loc[mask].copy()


def _block_metrics(
    report: Mapping,
    cost_key: str,
    start: str,
    end: str,
    horizon: int,
) -> Optional[dict]:
    """从生产报告逐期明细计算指定时间块指标与子区间稳定性。"""
    scenario = (report.get("cost_scenarios") or {}).get(cost_key) or {}
    pool_periods = _periods_frame((scenario.get("pool") or {}).get("periods"))
    combined_periods = _periods_frame(
        (scenario.get("combined") or {}).get("periods")
    )
    pool_slice = _slice_periods(pool_periods, start, end)
    combined_slice = _slice_periods(combined_periods, start, end)
    if pool_slice.empty or combined_slice.empty:
        return None
    annual_factor = 252.0 / float(horizon)
    pool_metrics = ap._period_metrics(pool_slice, annualization_factor=annual_factor)
    combined_metrics = ap._period_metrics(
        combined_slice, annualization_factor=annual_factor
    )
    rebalance_dates = list(combined_slice["datetime"].sort_values().unique())
    sub_periods = ap._resolve_sub_periods(
        rebalance_dates, None, int(PORTFOLIO_GATE_MIN_SUBPERIOD_PERIODS)
    )
    records, _worst = ap._subperiod_reports(
        pool_slice,
        combined_slice,
        sub_periods=sub_periods,
        min_subperiod_periods=int(PORTFOLIO_GATE_MIN_SUBPERIOD_PERIODS),
        annualization_factor=annual_factor,
        empty_pool=False,
        max_return_degradation=0.0,
        max_sharpe_degradation=0.0,
    )
    valid_records = [item for item in records if item.get("valid")]
    worst_return = (
        min(float(item["net_return_marginal"]) for item in valid_records)
        if valid_records else None
    )
    worst_sharpe = (
        min(float(item["net_sharpe_marginal"]) for item in valid_records)
        if valid_records else None
    )
    return {
        "rebalance_periods": int(len(combined_slice)),
        "pool_net_return": float(pool_metrics["net_return"]),
        "combined_net_return": float(combined_metrics["net_return"]),
        "net_return_marginal": float(
            combined_metrics["net_return"] - pool_metrics["net_return"]
        ),
        "pool_net_sharpe": float(pool_metrics["net_sharpe"]),
        "combined_net_sharpe": float(combined_metrics["net_sharpe"]),
        "net_sharpe_marginal": float(
            combined_metrics["net_sharpe"] - pool_metrics["net_sharpe"]
        ),
        "turnover": float(combined_metrics["turnover"]),
        "max_single_weight": scenario.get("combined", {}).get("metrics", {}).get(
            "max_single_weight"
        ),
        "max_industry_weight": scenario.get("combined", {}).get("metrics", {}).get(
            "max_industry_weight"
        ),
        "subperiods": records,
        "subperiods_valid": bool(records and len(valid_records) == len(records)),
        "worst_subperiod_return_marginal": worst_return,
        "worst_subperiod_sharpe_marginal": worst_sharpe,
    }


def _classify_policy_result(
    report: Mapping,
    cost_key: str,
    coverage: Mapping,
    block_metrics: Optional[Mapping],
    policy: Mapping,
) -> dict:
    """按生产门口径评估单个候选/时间块在策略参数下的通过与否。"""
    reasons: list[str] = []
    scenario = (report.get("cost_scenarios") or {}).get(cost_key) or {}
    if (
        not scenario
        or not (scenario.get("combined") or {}).get("periods")
        or not (scenario.get("pool") or {}).get("periods")
    ):
        gate_reasons = [
            str(item) for item in ((report.get("gate") or {}).get("reasons") or [])
        ]
        if any(
            token in reason
            for reason in gate_reasons
            for token in (
                "direction_",
                "pool_direction",
                "candidate_direction",
            )
        ):
            reasons.append("direction_gate_failed")
        else:
            reasons.append("data_unavailable")
    reasons.extend(
        _coverage_failure_reasons(coverage, float(policy["coverage_floor"]))
    )
    if block_metrics is None:
        reasons.append("block_metrics_missing")
        return {
            "passed": False,
            "primary_reason": (
                "direction_gate_failed"
                if "direction_gate_failed" in reasons
                else "data_unavailable"
            ),
            "reasons": list(dict.fromkeys(reasons)),
        }
    if float(block_metrics.get("combined_net_return", 0.0)) <= (
        PORTFOLIO_GATE_MIN_ABSOLUTE_NET_RETURN
    ):
        reasons.append("absolute_net_return_not_positive")
    if float(block_metrics.get("net_return_marginal", 0.0)) < float(
        policy["min_net_return_marginal"]
    ):
        reasons.append("marginal_net_return_below_threshold")
    if float(block_metrics.get("net_sharpe_marginal", 0.0)) < float(
        policy["min_net_sharpe_marginal"]
    ):
        reasons.append("marginal_net_sharpe_below_threshold")
    if not bool(block_metrics.get("subperiods_valid")):
        reasons.append("subperiod_insufficient")
    worst_return = block_metrics.get("worst_subperiod_return_marginal")
    worst_sharpe = block_metrics.get("worst_subperiod_sharpe_marginal")
    if worst_return is None or float(worst_return) < -float(
        policy["max_subperiod_return_degradation"]
    ):
        reasons.append("subperiod_return_degraded")
    if worst_sharpe is None or float(worst_sharpe) < -float(
        policy["max_subperiod_sharpe_degradation"]
    ):
        reasons.append("subperiod_sharpe_degraded")
    priority = (
        "direction_gate_failed",
        "data_unavailable",
        "block_metrics_missing",
        "return_coverage_low",
        "factor_coverage_low",
        "entry_gap_coverage_low",
        "suspension_mask_source_missing",
        "absolute_net_return_not_positive",
        "marginal_net_return_below_threshold",
        "marginal_net_sharpe_below_threshold",
        "subperiod_insufficient",
        "subperiod_return_degraded",
        "subperiod_sharpe_degraded",
    )
    primary = "pass"
    for token in priority:
        if any(reason == token or reason.startswith(token + ":") for reason in reasons):
            primary = token
            break
    return {
        "passed": not reasons,
        "primary_reason": primary,
        "reasons": list(dict.fromkeys(reasons)),
    }


def _aggregate_block_results(rows: Sequence[Mapping]) -> dict:
    """聚合候选/时间块指标与拒因分布。"""
    total = len(rows)
    passed = sum(1 for row in rows if row.get("passed"))
    reason_counts: dict[str, int] = {}
    primary_counts: dict[str, int] = {}
    for row in rows:
        primary = str(row.get("primary_reason") or "unknown")
        primary_counts[primary] = primary_counts.get(primary, 0) + 1
        for reason in row.get("reasons") or []:
            reason_counts[reason] = reason_counts.get(reason, 0) + 1
    metrics = [row for row in rows if row.get("metrics")]
    marginal_returns = [float(row["metrics"]["net_return_marginal"]) for row in metrics]
    marginal_sharpes = [float(row["metrics"]["net_sharpe_marginal"]) for row in metrics]
    returns = [float(row["metrics"]["combined_net_return"]) for row in metrics]
    sharpes = [float(row["metrics"]["combined_net_sharpe"]) for row in metrics]
    turnovers = [float(row["metrics"]["turnover"]) for row in metrics]
    return {
        "count": int(total),
        "passed": int(passed),
        "pass_rate": float(passed / total) if total else 0.0,
        "mean_combined_net_return": float(np.mean(returns)) if returns else None,
        "median_combined_net_return": float(np.median(returns)) if returns else None,
        "mean_combined_net_sharpe": float(np.mean(sharpes)) if sharpes else None,
        "mean_net_return_marginal": float(np.mean(marginal_returns)) if marginal_returns else None,
        "median_net_return_marginal": float(np.median(marginal_returns)) if marginal_returns else None,
        "mean_net_sharpe_marginal": float(np.mean(marginal_sharpes)) if marginal_sharpes else None,
        "mean_turnover": float(np.mean(turnovers)) if turnovers else None,
        "primary_reason_counts": primary_counts,
        "reason_counts": reason_counts,
    }


def _evaluate_policy_grid(
    reports_by_candidate: Mapping[str, Mapping],
    factors: Mapping[str, pd.Series],
    forward: pd.Series,
    market: pd.DataFrame,
    horizon: int,
    folds: Sequence[Mapping],
) -> dict:
    """在预定义时间块上评估策略网格，并严格只用训练块决定是否切换。"""
    candidate_names = sorted(factors)
    fold_results = {}
    for fold in folds:
        fold_out = {"train": {}, "validation": {}}
        for split in ("train", "validation"):
            block = fold[split]
            factor_series = {name: factors[name] for name in candidate_names}
            block_coverage = _coverage_snapshot(
                forward,
                market,
                factor_series,
                block["start"],
                block["end"],
            )
            for policy in POLICY_GRID:
                rows = []
                for candidate in candidate_names:
                    report = reports_by_candidate[candidate]
                    metrics_25 = _block_metrics(
                        report, "25bp", block["start"], block["end"], horizon
                    )
                    result_25 = _classify_policy_result(
                        report,
                        "25bp",
                        block_coverage,
                        metrics_25,
                        policy,
                    )
                    metrics_50 = _block_metrics(
                        report, "50bp", block["start"], block["end"], horizon
                    )
                    result_50 = _classify_policy_result(
                        report,
                        "50bp",
                        block_coverage,
                        metrics_50,
                        policy,
                    )
                    reasons = list(
                        dict.fromkeys(
                            (result_25.get("reasons") or [])
                            + (result_50.get("reasons") or [])
                        )
                    )
                    rows.append({
                        "candidate": candidate,
                        "passed": bool(
                            result_25["passed"] and result_50["passed"]
                        ),
                        "primary_reason": (
                            "pass"
                            if result_25["passed"] and result_50["passed"]
                            else (
                                result_25["primary_reason"]
                                if result_25["primary_reason"] != "pass"
                                else result_50["primary_reason"]
                            )
                        ),
                        "reasons": reasons,
                        "metrics": metrics_25,
                        "metrics_50bp": metrics_50,
                        "coverage": block_coverage,
                    })
                fold_out[split][policy["label"]] = _aggregate_block_results(rows)
        fold_results[fold["fold"]] = fold_out
    return fold_results


def _select_policy_from_training(
    horizon_results: Mapping[int, Mapping],
    factor_counts: Mapping[int, int],
) -> dict:
    """仅依据训练折选择策略；样本不足时 fail-closed 保持当前默认。"""
    eligible_horizons = [
        int(h)
        for h in HORIZON_SCAN
        if int(factor_counts.get(int(h), 0)) >= MIN_ADMITTED_FACTORS_PER_HORIZON
    ]
    if not eligible_horizons:
        return {
            "decision": "keep_current",
            "evidence_status": "insufficient_sample",
            "selected_policy": "current",
            "selection_source": "fail_closed_insufficient_sample",
            "training_pass_rates": {},
        }
    train_pass = {}
    for horizon, payload in horizon_results.items():
        if int(horizon) not in eligible_horizons:
            continue
        folds = (
            payload.get("folds")
            if isinstance(payload, Mapping) and "folds" in payload
            else payload
        )
        if not isinstance(folds, Mapping):
            continue
        for policy in POLICY_GRID:
            values = [
                float(fold_out["train"].get(policy["label"], {}).get("pass_rate", 0.0))
                for fold_out in folds.values()
            ]
            train_pass.setdefault(policy["label"], []).extend(values)
    current_rate = float(np.mean(train_pass.get("current") or [0.0]))
    selected = "current"
    # 从更严格策略中挑选训练通过率与当前差距不超过 5 个百分点的保守平台。
    for policy in reversed(POLICY_GRID):
        rate = float(np.mean(train_pass.get(policy["label"]) or [0.0]))
        if rate >= current_rate - 0.05:
            selected = policy["label"]
            break
    return {
        "decision": "candidate_policy_available",
        "evidence_status": "sufficient_sample_for_training_selection",
        "selected_policy": selected,
        "selection_source": "training_blocks_only",
        "training_pass_rates": train_pass,
    }


def _decide_final_defaults(
    factor_counts: Mapping[int, int],
    horizon_results: Mapping[int, Mapping],
    data_errors: Sequence[str],
) -> dict:
    """汇总证据充分性并给出默认值决策。"""
    shortfalls = {
        int(h): max(
            MIN_ADMITTED_FACTORS_PER_HORIZON - int(factor_counts.get(int(h), 0)),
            0,
        )
        for h in HORIZON_SCAN
    }
    fold_counts = {
        int(h): len(horizon_results.get(int(h), {}))
        for h in HORIZON_SCAN
    }
    insufficient_horizons = [
        int(h)
        for h in HORIZON_SCAN
        if int(factor_counts.get(int(h), 0)) < MIN_ADMITTED_FACTORS_PER_HORIZON
        or fold_counts[int(h)] < MIN_FOLDS_PER_HORIZON
    ]
    if data_errors:
        return {
            "decision": "keep_current",
            "evidence_status": "data_unavailable",
            "reason": "数据加载或结构完整性不足，按 fail-closed 保持当前默认值",
            "insufficient_horizons": insufficient_horizons,
            "factor_shortfalls": shortfalls,
            "required_min_factors_per_horizon": MIN_ADMITTED_FACTORS_PER_HORIZON,
            "required_min_folds_per_horizon": MIN_FOLDS_PER_HORIZON,
            "errors": list(data_errors),
        }
    if insufficient_horizons:
        return {
            "decision": "keep_current",
            "evidence_status": "insufficient_sample",
            "reason": (
                "候选池或有效时间窗口低于可信门槛，禁止用有限样本放宽或收窄默认值"
            ),
            "insufficient_horizons": insufficient_horizons,
            "factor_shortfalls": shortfalls,
            "required_min_factors_per_horizon": MIN_ADMITTED_FACTORS_PER_HORIZON,
            "required_min_folds_per_horizon": MIN_FOLDS_PER_HORIZON,
            "errors": [],
        }
    return {
        "decision": "keep_current",
        "evidence_status": "sufficient_sample_but_no_change_proven",
        "reason": "当前默认值已位于保守边界，未找到必须切换的稳定证据",
        "insufficient_horizons": [],
        "factor_shortfalls": shortfalls,
        "required_min_factors_per_horizon": MIN_ADMITTED_FACTORS_PER_HORIZON,
        "required_min_folds_per_horizon": MIN_FOLDS_PER_HORIZON,
        "errors": [],
    }


def run_calibration(
    *,
    repo_root: Path | str,
    qlib_data_dir: Path | str,
    instruments: str = INSTRUMENTS,
    cutoff_date: str = ADMISSION_CUTOFF_DATE,
    pool_path: Optional[Path | str] = None,
    warehouse_root: Optional[Path | str] = None,
) -> dict:
    """执行真实候选池组合净边际校准并返回可序列化摘要。

    入参:
        repo_root: 仓库根目录。
        qlib_data_dir: 共享 Qlib 行情目录。
        instruments: 股票池名称，默认与生产一致。
        cutoff_date: 准入截止日，默认 ADMISSION_CUTOFF_DATE。
        pool_path/warehouse_root: 可选真实数据路径覆盖。
    出参:
        JSON 友好的校准摘要，包含数据审计、组合网格、时间分块和默认值决策。
    边界:
        所有真实数据只读；不写入仓库缓存；样本不足时保持当前默认。
    异常:
        单个 horizon 数据异常会记录到 data_errors 并继续，最终 fail-closed。
    注意:
        网格与策略均在模拟前预定义，测试不得按结果追加参数。
    """
    root = Path(repo_root)
    qdir = Path(qlib_data_dir)
    pool_file = Path(pool_path) if pool_path else root / "factor_data" / "registry" / "candidate_pool.json"
    warehouse = (
        Path(warehouse_root)
        if warehouse_root
        else root / "factor_data" / "warehouse"
    )
    warnings.filterwarnings("ignore", category=FutureWarning)
    pool = load_candidate_pool(pool_file)
    grouped = admitted_candidates_by_horizon(pool)

    factor_counts = {
        int(h): len(grouped.get(int(h), []))
        for h in HORIZON_SCAN
    }
    horizon_audits = {}
    horizon_reports = {}
    portfolio_grid_summary = []
    data_errors: list[str] = []
    calendar = load_qlib_calendar(qdir)
    admitted_names = sorted(
        item["name"] for items in grouped.values() for item in items
    )
    try:
        source_inventory = _source_inventory(
            root,
            qdir,
            pool_file,
            warehouse,
            admitted_names,
            instruments,
        )
    except Exception as exc:
        source_inventory = {"error": f"{type(exc).__name__}: {exc}"}
        data_errors.append(f"source_inventory:{type(exc).__name__}:{exc}")

    with _cached_production_evaluation():
        for horizon in sorted(set(HORIZON_SCAN) | set(grouped)):
            entries = grouped.get(int(horizon), [])
            if not entries:
                continue
            try:
                years = admission_window_years_for_horizon(
                    int(horizon), ADMISSION_WINDOW_YEARS
                )
                window = build_admission_window(cutoff_date, years)
                panel = build_market_panel(
                    qdir,
                    int(horizon),
                    window["corr_start"],
                    cutoff_date,
                    instruments,
                )
                forward = panel["forward"]
                market = panel["market"]
                factor_series, factor_audit = build_factor_series(
                    warehouse,
                    entries,
                    forward.index,
                    panel["audit"]["safe_signal_first_date"],
                    panel["audit"]["safe_signal_last_date"],
                )
                impl_audit, _exec_market, _mask = audit_market_and_implementability(
                    forward, market, int(horizon), qdir
                )
                fold_specs = build_time_folds(calendar, int(horizon), cutoff_date)
                audit = _assemble_horizon_audit(
                    panel,
                    factor_series,
                    factor_audit,
                    impl_audit,
                    fold_specs,
                )
                audit["eligibility_sources"] = _audit_eligibility_sources(qdir)
                horizon_audits[str(int(horizon))] = audit
                directions = {
                    item["name"]: item["direction"] for item in entries
                }
                candidate_names = sorted(
                    name for name, series in factor_series.items()
                    if series.notna().any()
                )
                missing = sorted(set(factor_series) - set(candidate_names))
                blocking_errors = []
                if missing:
                    blocking_errors.append(
                        f"h{horizon}_missing_factor_series:{','.join(missing)}"
                    )
                return_coverage = float(
                    np.isfinite(forward.to_numpy(dtype=float)).mean()
                )
                entry_gap_coverage = float(
                    np.isfinite(
                        pd.to_numeric(
                            market["entry_gap"], errors="coerce"
                        ).to_numpy(dtype=float)
                    ).mean()
                )
                volume_coverage = float(
                    np.isfinite(
                        pd.to_numeric(
                            market["volume"], errors="coerce"
                        ).to_numpy(dtype=float)
                    ).mean()
                )
                if return_coverage <= 0.0:
                    blocking_errors.append(f"h{horizon}_forward_returns_missing")
                if entry_gap_coverage <= 0.0:
                    blocking_errors.append(f"h{horizon}_entry_gap_missing")
                if volume_coverage <= 0.0:
                    blocking_errors.append(f"h{horizon}_volume_missing")
                if len(candidate_names) < 2:
                    blocking_errors.append(
                        f"h{horizon}_insufficient_factor_series:{len(candidate_names)}"
                    )
                if blocking_errors:
                    data_errors.extend(blocking_errors)
                    horizon_audits[str(int(horizon))]["data_errors"] = blocking_errors
                    continue

                reports_for_current = {}
                for candidate in candidate_names:
                    pool_series = {
                        name: factor_series[name]
                        for name in candidate_names
                        if name != candidate
                    }
                    if not pool_series:
                        continue
                    reports_for_current[candidate] = _run_production_evaluation(
                        pool_series,
                        candidate,
                        factor_series[candidate],
                        directions,
                        forward,
                        market,
                        qdir,
                        int(horizon),
                        CURRENT_PORTFOLIO_CONFIG,
                    )
                if candidate_names and not any(
                    bool(report.get("cost_scenarios"))
                    for report in reports_for_current.values()
                ):
                    data_errors.append(
                        f"h{horizon}_portfolio_evaluation_failed_closed"
                    )
                if candidate_names:
                    simulated_candidates = [
                        name
                        for name, report in reports_for_current.items()
                        if report.get("cost_scenarios")
                    ]
                    representative = (
                        simulated_candidates[0]
                        if simulated_candidates
                        else candidate_names[0]
                    )
                    # 空池只用于读取当前完整候选池的绝对组合表现，不用于阈值选择。
                    representative_pool = {
                        name: factor_series[name]
                        for name in candidate_names
                        if name != representative
                    }
                    for config in PORTFOLIO_CONFIG_GRID:
                        report = (
                            reports_for_current.get(representative)
                            if config["label"] == CURRENT_PORTFOLIO_CONFIG["label"]
                            else _run_production_evaluation(
                                representative_pool,
                                representative,
                                factor_series[representative],
                                directions,
                                forward,
                                market,
                                qdir,
                                int(horizon),
                                config,
                            )
                        )
                        if report is None:
                            continue
                        cost_rows = {}
                        for bps in CALIBRATION_COST_BPS:
                            key = f"{bps:g}bp"
                            scenario = (report.get("cost_scenarios") or {}).get(key) or {}
                            combined = (scenario.get("combined") or {}).get("metrics") or {}
                            cost_rows[key] = {
                                "net_return": combined.get("net_return"),
                                "net_sharpe": combined.get("net_sharpe"),
                                "turnover": combined.get("turnover"),
                                "total_cost_rate": combined.get("total_cost_rate"),
                                "max_single_weight": combined.get("max_single_weight"),
                                "max_industry_weight": combined.get("max_industry_weight"),
                            }
                        coverage_payload = report.get("coverage") or {}
                        factor_covs = list(
                            (coverage_payload.get("pool_factor") or {}).values()
                        )
                        if coverage_payload.get("candidate_factor") is not None:
                            factor_covs.append(
                                coverage_payload.get("candidate_factor")
                            )
                        market_covs = coverage_payload.get("market") or {}
                        compact_coverage = {
                            "returns": coverage_payload.get("returns"),
                            "min_factor": (
                                min(float(value) for value in factor_covs)
                                if factor_covs
                                else None
                            ),
                            "entry_gap": market_covs.get("entry_gap"),
                            "volume": market_covs.get("volume"),
                            "amount": market_covs.get("amount"),
                            "industry": market_covs.get("industry"),
                            "rebalance_periods": coverage_payload.get(
                                "rebalance_periods"
                            ),
                            "pool_invested_periods": coverage_payload.get(
                                "pool_invested_periods"
                            ),
                            "combined_invested_periods": coverage_payload.get(
                                "combined_invested_periods"
                            ),
                        }
                        portfolio_grid_summary.append({
                            "horizon": int(horizon),
                            "config": dict(config),
                            "representative_candidate": representative,
                            "cost_scenarios": cost_rows,
                            "coverage": compact_coverage,
                        })

                if reports_for_current and fold_specs:
                    policy_results = _evaluate_policy_grid(
                        reports_for_current,
                        {
                            name: factor_series[name]
                            for name in candidate_names
                        },
                        forward,
                        market,
                        int(horizon),
                        fold_specs,
                    )
                    horizon_reports[int(horizon)] = {
                        "candidate_count": int(len(candidate_names)),
                        "folds": policy_results,
                    }
            except Exception as exc:
                data_errors.append(f"h{horizon}:{type(exc).__name__}:{exc}")
                existing = horizon_audits.get(str(int(horizon))) or {
                    "horizon": int(horizon),
                    "candidate_count": int(len(entries)),
                }
                existing["data_error"] = f"{type(exc).__name__}: {exc}"
                existing["candidate_count"] = int(len(entries))
                horizon_audits[str(int(horizon))] = existing

    selection = _select_policy_from_training(horizon_reports, factor_counts)
    decision = _decide_final_defaults(factor_counts, horizon_reports, data_errors)
    defaults_before = current_gate_defaults()
    return {
        "schema_version": CALIBRATION_SCHEMA_VERSION,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "admission_cutoff_date": str(cutoff_date),
        "source_paths": {
            "candidate_pool": _repo_relative_posix(pool_file, root),
            "warehouse": _repo_relative_posix(warehouse, root),
            "qlib_data": _repo_relative_posix(qdir, root),
        },
        "source_inventory": source_inventory,
        "assumptions": {
            "instruments": instruments,
            "cost_bps_grid": list(CALIBRATION_COST_BPS),
            "default_cost_bps": list(PORTFOLIO_GATE_COST_BPS),
            "cost_never_lowered": True,
            "direction_source": "candidate_pool_pre_evaluation_metadata",
            "cutoff_rule": "signal_date_plus_horizon_strictly_before_cutoff",
            "minimum_admitted_factors_per_horizon": MIN_ADMITTED_FACTORS_PER_HORIZON,
            "minimum_folds_per_horizon": MIN_FOLDS_PER_HORIZON,
        },
        "candidate_pool_summary": {
            "admitted_total": int(sum(factor_counts.values())),
            "by_horizon": {str(h): int(c) for h, c in factor_counts.items()},
            "required_by_horizon": {
                str(h): MIN_ADMITTED_FACTORS_PER_HORIZON for h in HORIZON_SCAN
            },
            "shortfalls": decision["factor_shortfalls"],
        },
        "data_audit": horizon_audits,
        "portfolio_config_grid": PORTFOLIO_CONFIG_GRID,
        "policy_grid": POLICY_GRID,
        "portfolio_grid_results": portfolio_grid_summary,
        "time_block_results": {
            str(h): results for h, results in horizon_reports.items()
        },
        "selection": selection,
        "decision": decision,
        "defaults": {
            "before": defaults_before,
            "after": defaults_before,
            "changed": [],
        },
    }


def _safe_audit_for_json(report: Mapping) -> dict:
    """清理不可序列化的审计中间对象并保留摘要字段。"""
    cleaned = json.loads(json.dumps(report, ensure_ascii=False, default=str))
    for horizon_audit in (cleaned.get("data_audit") or {}).values():
        horizon_audit.pop("market_panel", None)
        horizon_audit.pop("factor_series", None)
    return cleaned


def _fmt_pct(value) -> str:
    """格式化百分比。"""
    try:
        return f"{float(value):.2%}"
    except (TypeError, ValueError):
        return "N/A"


def _fmt_num(value, digits: int = 3) -> str:
    """格式化浮点数。"""
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return "N/A"


def render_markdown(report: Mapping) -> str:
    """将校准摘要渲染为中文 Markdown。

    入参: report 为 run_calibration 返回的摘要。
    出参: 精简 Markdown 文本，不含逐期大体积原始明细。
    边界: 表格仅展示聚合结果与关键分位。
    异常: 缺失字段显示 N/A。
    注意: 样本不足结论必须在文档显著位置展示。
    """
    lines = [
        "# 组合净边际默认值校准报告",
        "",
        f"- 生成时间：{report.get('generated_at')}",
        f"- 准入截止日：`{report.get('admission_cutoff_date')}`（严格不含）",
        f"- 最终决策：`{report.get('decision', {}).get('decision')}`",
        f"- 证据状态：`{report.get('decision', {}).get('evidence_status')}`",
        f"- 原因：{report.get('decision', {}).get('reason')}",
        "",
        "## 数据源与截止日",
        "",
    ]
    inventory = report.get("source_inventory") or {}
    pool_info = inventory.get("candidate_pool") or {}
    warehouse_info = inventory.get("warehouse") or {}
    qlib_info = inventory.get("qlib_data") or {}
    db_info = inventory.get("trials_db") or {}
    cache_info = inventory.get("deep_eval_cache") or {}
    cache_files = cache_info.get("files") or []
    cache_columns = {
        col for item in cache_files for col in (item.get("columns") or [])
    }
    lines.extend([
        f"- 候选池：`{pool_info.get('path')}`，版本 `{pool_info.get('set_version')}`，"
        f"大小 {pool_info.get('size_bytes', 0)} bytes",
        f"- 因子仓库：`{warehouse_info.get('path')}`，候选落盘 "
        f"{warehouse_info.get('present_count', 0)}/{warehouse_info.get('candidate_count', 0)}",
        f"- `trials.db`：`{db_info.get('path')}`，factor_assets="
        f"{db_info.get('factor_assets_rows')}、trials={db_info.get('trials_rows')}、"
        f"catalog_runs={db_info.get('catalog_runs_rows')}、"
        f"latest_data_cutoff={db_info.get('latest_data_cutoff')}",
        f"- 共享行情：`{qlib_info.get('path')}`，日历 "
        f"{qlib_info.get('calendar_first_date')} ~ {qlib_info.get('calendar_last_date')}，"
        f"主池证券 {qlib_info.get('main_board_instruments')} 只",
        f"- 深评缓存：{len(cache_files)} 个 Parquet，字段集合含 "
        f"`entry_gap={'entry_gap' in cache_columns}`、`amount={'amount' in cache_columns}`；"
        "校准缺失字段由只读 Qlib bin 补足",
        "",
        "## 候选池与样本量",
        "",
        "| Horizon | 已准入因子 | 可信门槛 | 缺口 |",
        "|---:|---:|---:|---:|",
    ])
    pool_summary = report.get("candidate_pool_summary") or {}
    for h in HORIZON_SCAN:
        count = (pool_summary.get("by_horizon") or {}).get(str(h), 0)
        shortfall = (pool_summary.get("shortfalls") or {}).get(str(h), 0)
        lines.append(f"| {h} | {count} | {MIN_ADMITTED_FACTORS_PER_HORIZON} | {shortfall} |")
    lines.extend([
        "",
        "## 数据审计",
        "",
        "| Horizon | 行情加载区间 | 安全信号终点 | 截面行数 | 证券数 | 收益覆盖率 | entry_gap 覆盖率 | T+1 可实施率 |",
        "|---:|---|---|---:|---:|---:|---:|---:|",
    ])
    for h, audit in sorted(
        (report.get("data_audit") or {}).items(), key=lambda item: int(item[0])
    ):
        if audit.get("data_error"):
            lines.append(f"| {h} | 数据异常 | N/A | 0 | 0 | N/A | N/A | N/A |")
            continue
        return_cov = (audit.get("return_coverage_summary") or {}).get("p05")
        gap_cov = (
            (audit.get("market_coverage_summary") or {}).get("entry_gap") or {}
        ).get("p05")
        impl = (audit.get("implementability") or {}).get("t1_implementable_rate")
        lines.append(
            f"| {h} | {audit.get('window_start')} ~ {audit.get('cutoff_date')} | "
            f"{audit.get('safe_signal_last_date')} | {audit.get('rows', 0)} | "
            f"{audit.get('unique_instruments', 0)} | {_fmt_pct(return_cov)} | "
            f"{_fmt_pct(gap_cov)} | {_fmt_pct(impl)} |"
        )
    lines.extend([
        "",
        "| Horizon | 分年有效因子数 | all.txt 行数 | st_periods 行数 | 研究资格率 | T+1 可实施率 |",
        "|---:|---|---:|---:|---:|---:|",
    ])
    for h, audit in sorted(
        (report.get("data_audit") or {}).items(), key=lambda item: int(item[0])
    ):
        if audit.get("data_error"):
            lines.append(f"| {h} | 数据异常 | N/A | N/A | N/A | N/A |")
            continue
        year_counts = "; ".join(
            f"{year}:{count}"
            for year, count in sorted(
                (audit.get("factor_count_by_year") or {}).items()
            )
        )
        sources = audit.get("eligibility_sources") or {}
        all_rows = (sources.get("instruments_all") or {}).get("rows")
        st_rows = (sources.get("st_periods") or {}).get("rows")
        impl_payload = audit.get("implementability") or {}
        lines.append(
            f"| {h} | {year_counts or 'N/A'} | {all_rows} | {st_rows} | "
            f"{_fmt_pct(impl_payload.get('research_eligible_rate'))} | "
            f"{_fmt_pct(impl_payload.get('t1_implementable_rate'))} |"
        )
    lines.extend([
        "",
        "## 组合权重与成本网格",
        "",
        "| Horizon | 配置 | 25bp 净收益 | 25bp Sharpe | 25bp 换手 | 50bp 净收益 | 75bp 净收益 | 最大行业权重 |",
        "|---:|---|---:|---:|---:|---:|---:|---:|",
    ])
    for row in report.get("portfolio_grid_results") or []:
        cfg = row.get("config") or {}
        costs = row.get("cost_scenarios") or {}
        c25 = costs.get("25bp") or {}
        c50 = costs.get("50bp") or {}
        c75 = costs.get("75bp") or {}
        label = (
            f"{cfg.get('label')} (K={cfg.get('top_k')}, "
            f"单票≤{_fmt_pct(cfg.get('max_position_weight'))}, "
            f"行业≤{_fmt_pct(cfg.get('max_industry_weight'))})"
        )
        lines.append(
            f"| {row.get('horizon')} | {label} | {_fmt_pct(c25.get('net_return'))} | "
            f"{_fmt_num(c25.get('net_sharpe'))} | {_fmt_pct(c25.get('turnover'))} | "
            f"{_fmt_pct(c50.get('net_return'))} | {_fmt_pct(c75.get('net_return'))} | "
            f"{_fmt_pct(c25.get('max_industry_weight'))} |"
        )
    lines.extend([
        "",
        "## 时间分块与策略网格",
        "",
        "| Horizon | Fold | 训练通过率(current) | 验证通过率(current) | 训练通过率(严格) | 验证通过率(严格) | 训练边际收益均值 | 验证边际收益均值 |",
        "|---:|---|---:|---:|---:|---:|---:|---:|",
    ])
    for h, payload in sorted(
        (report.get("time_block_results") or {}).items(), key=lambda item: int(item[0])
    ):
        for fold_name, fold in (payload.get("folds") or {}).items():
            train_cur = (fold.get("train") or {}).get("current") or {}
            val_cur = (fold.get("validation") or {}).get("current") or {}
            train_strict = (
                (fold.get("train") or {}).get("strict_margin_high_coverage") or {}
            )
            val_strict = (
                (fold.get("validation") or {}).get("strict_margin_high_coverage") or {}
            )
            lines.append(
                f"| {h} | {fold_name} | {_fmt_pct(train_cur.get('pass_rate'))} | "
                f"{_fmt_pct(val_cur.get('pass_rate'))} | "
                f"{_fmt_pct(train_strict.get('pass_rate'))} | "
                f"{_fmt_pct(val_strict.get('pass_rate'))} | "
                f"{_fmt_pct(train_cur.get('mean_net_return_marginal'))} | "
                f"{_fmt_pct(val_cur.get('mean_net_return_marginal'))} |"
            )
    lines.extend([
        "",
        "## 最终默认值",
        "",
        "```json",
        json.dumps(report.get("defaults", {}).get("after", {}), ensure_ascii=False, indent=2),
        "```",
        "",
        "### 保持默认的原因",
        "",
        f"- {report.get('decision', {}).get('reason')}",
        "- 成本档位保持 25/50bp，未因通过率或收益下调。",
        "- 负边际与子区间恶化耐受度保持 0，未用有限样本放宽。",
        "- 覆盖率下限保持 0.80；当前样本不足以支持将经验分位直接固化为更高门槛。",
        "",
        "### 重跑所需数据",
        "",
        f"- 每个 horizon 至少 {MIN_ADMITTED_FACTORS_PER_HORIZON} 个已准入因子，"
        f"至少 {MIN_FOLDS_PER_HORIZON} 个前推时间折。",
        "- 5/10 日因子至少 3 年截止日前历史，20/40/60 日因子至少 5 年截止日前历史。",
        "- 覆盖 10/40/60 日周期的真实候选因子，以及完整 entry_gap/volume/amount 行情。",
        "",
        "## 复现命令",
        "",
        "```powershell",
        "E:\\Conda_env\\Qlib_env\\python.exe scripts\\research\\calibrate_portfolio_net_marginal.py",
        "```",
    ])
    return "\n".join(lines) + "\n"


def write_calibration_reports(
    report: Mapping,
    *,
    json_path: Path | str,
    markdown_path: Path | str,
) -> tuple[Path, Path]:
    """写出 JSON 与 Markdown 摘要报告。

    入参: report 与两个输出路径。
    出参: (JSON 路径, Markdown 路径)。
    边界: 仅写摘要文件，不写逐期原始明细。
    异常: 路径不可写时向上抛出。
    注意: 输出目录不存在时自动创建。
    """
    out_json = Path(json_path)
    out_md = Path(markdown_path)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    cleaned = _safe_audit_for_json(report)
    out_json.write_text(
        json.dumps(cleaned, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    out_md.write_text(render_markdown(cleaned), encoding="utf-8")
    return out_json, out_md
