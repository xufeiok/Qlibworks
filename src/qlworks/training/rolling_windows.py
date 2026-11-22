# -*- coding: utf-8 -*-
"""
功能概述：
- 统一生成 walk-forward（滚动窗口）切分配置，覆盖高频/短线、中低频、低频三类调仓频率。
- 供 scripts/training 下各训练脚本按策略频率调用，替代脚本内硬编码的 rolling_windows。
- 可直接作为命令行工具运行，查看/导出某个频率档位的窗口方案。

设计要点：
- 窗口长度由「标签持有天数 label_days + 策略频率」共同决定，不绑定具体数据区间；
- train/valid/test 三段之间统一插入 embargo（默认 >= 2 倍标签跨度），杜绝跨段标签重叠；
- 所有段末端先对齐到「<= 目标日的最后一个交易日」，避免周末/节假日导致回撤静默失效；
- 支持 rolling（固定长度滑窗）与 expanding（锚定扩展窗）两种训练段模式；
- 数据不足时直接抛出可读异常，不做静默降级。

用法（库调用）：
    from qlworks.training.rolling_windows import build_rolling_windows, apply_rolling_windows

    spec = build_rolling_windows(
        profile="mid_low",           # 高频 high_freq / 中低频 mid_low / 低频 low_freq
        data_start="2012-01-01",     # 可用数据起点（可早于训练起点，用于因子预热）
        data_end="2026-11-19",       # 可用数据终点
        label_days=5,                # 标签持有交易日（覆盖 profile 默认值）
        calendar_path="qlib_data/calendars/day.txt",
    )
    CONFIG = apply_rolling_windows(CONFIG, spec)

    # 或一步到位（训练脚本推荐）：生成窗口 + 写入配置 + 同步 start_time
    CONFIG, spec = apply_profile_to_config(CONFIG, "mid_low", data_start="2010-01-01")

用法（命令行）：
    python -m qlworks.training.rolling_windows --list-profiles
    python -m qlworks.training.rolling_windows --profile mid_low --label-days 5 \
        --start 2012-01-01 --end 2026-11-19 --format table
"""

from __future__ import annotations

import argparse
import bisect
import copy
import json
from pathlib import Path
from typing import Any, Sequence

import pandas as pd

__all__ = [
    "PROFILES",
    "build_rolling_windows",
    "apply_rolling_windows",
    "apply_profile_to_config",
    "validate_rolling_windows",
    "list_profiles",
]

# 默认日历（相对项目根目录），文件不存在时可退化为工作日历
DEFAULT_CALENDAR_REL = Path("qlib_data") / "calendars" / "day.txt"

# ==============================================================================
# [频率档位] 三类策略的窗口默认口径
# ------------------------------------------------------------------------------
# 字段说明：
# - train_months/min_train_months: 训练段长度/最短长度（自然月）
# - valid_months/test_months/step_months: 验证段、测试段、滚动步长（自然月）
# - train_mode: rolling=固定长度滑窗；expanding=锚定扩展窗
# - warmup_days: 数据起点到训练起点之间预留的因子预热交易日数
# - embargo_mult/min_embargo_days: 段间禁运期 = max(min_embargo, mult*label_days)
# - purge_mult: Purged K-Fold 的 purge 建议值 = purge_mult*label_days
# - min_test_days/min_valid_days: 单个测试/验证段的最少交易日数
# - final_partial_min_ratio: 数据末端残留的最后一折，至少占完整窗口的比例
# ==============================================================================
PROFILES: dict[str, dict[str, Any]] = {
    "high_freq": {
        "desc": "高频/短线：T+1~T+3 持有、日频或周频调仓，alpha 半衰期短，需快速重训",
        "label_days": 1,
        "train_months": 12,
        "min_train_months": 6,
        "valid_months": 2,
        "test_months": 3,
        "step_months": 3,
        "train_mode": "rolling",
        "warmup_days": 120,
        "embargo_mult": 2,
        "min_embargo_days": 3,
        "purge_mult": 5,
        "min_test_days": 40,
        "min_valid_days": 20,
        "final_partial_min_ratio": 0.5,
    },
    "mid_low": {
        "desc": "中低频/周频：T+5 持有、周频调仓，alpha 半衰期数月，按季度~半年重训",
        "label_days": 5,
        "train_months": 36,
        "min_train_months": 24,
        "valid_months": 6,
        "test_months": 6,
        "step_months": 6,
        "train_mode": "rolling",
        "warmup_days": 250,
        "embargo_mult": 2,
        "min_embargo_days": 10,
        "purge_mult": 5,
        "min_test_days": 60,
        "min_valid_days": 60,
        "final_partial_min_ratio": 0.5,
    },
    "low_freq": {
        "desc": "低频/月频：T+20 持有、月度调仓，alpha 半衰期最长，按年度重训",
        "label_days": 20,
        "train_months": 60,
        "min_train_months": 36,
        "valid_months": 12,
        "test_months": 12,
        "step_months": 12,
        "train_mode": "rolling",
        "warmup_days": 250,
        "embargo_mult": 2,
        "min_embargo_days": 20,
        "purge_mult": 5,
        "min_test_days": 120,
        "min_valid_days": 120,
        "final_partial_min_ratio": 0.5,
    },
}


def list_profiles() -> dict[str, dict[str, Any]]:
    """返回全部频率档位的深拷贝，避免调用方误改模块级常量。"""
    return copy.deepcopy(PROFILES)


# ==============================================================================
# [日历工具]
# ==============================================================================
def _fmt(date: Any) -> str:
    """把任意日期对象统一成 YYYY-MM-DD 字符串。"""
    return pd.Timestamp(date).strftime("%Y-%m-%d")


def _shift_months(date: str, months: int) -> str:
    """自然月偏移（正数向后、负数向前），返回 YYYY-MM-DD。"""
    return (pd.Timestamp(date) + pd.DateOffset(months=months)).strftime("%Y-%m-%d")


def _shift_days(date: str, days: int) -> str:
    """自然日偏移，返回 YYYY-MM-DD。"""
    return (pd.Timestamp(date) + pd.Timedelta(days=days)).strftime("%Y-%m-%d")


def _first_idx_geq(cal: Sequence[str], date: str) -> int | None:
    """返回 >= date 的第一个交易日下标；越界返回 None。"""
    idx = bisect.bisect_left(cal, date)
    return idx if idx < len(cal) else None


def _last_idx_leq(cal: Sequence[str], date: str) -> int | None:
    """返回 <= date 的最后一个交易日下标；越界返回 None。"""
    idx = bisect.bisect_right(cal, date) - 1
    return idx if idx >= 0 else None


def _months_between(start: str, end: str) -> int:
    """两个日期之间的自然月数（向下取整），用于校验最短训练长度。"""
    start_ts, end_ts = pd.Timestamp(start), pd.Timestamp(end)
    return (end_ts.year - start_ts.year) * 12 + (end_ts.month - start_ts.month)


def _load_calendar(
    calendar_path: str | Path | None,
    calendar_dates: Sequence[Any] | None,
    data_start: str,
    data_end: str,
) -> tuple[list[str], str]:
    """加载并裁剪交易日历。

    入参：
    - calendar_path: 交易日历文件路径；None 时尝试项目默认 qlib 日历
    - calendar_dates: 显式传入的交易日序列，优先级最高
    - data_start/data_end: 数据区间，返回的日历只保留该区间内的交易日

    返回：
    - (升序交易日列表, 日历来源说明)

    边界：
    - 无日历文件时退化为「工作日历」（不含节假日），仅用于设计/预估，实盘回测应传入真实日历
    """
    if calendar_dates is not None:
        cal_full = sorted({_fmt(d) for d in calendar_dates})
        source = "explicit"
    else:
        path = Path(calendar_path) if calendar_path else DEFAULT_CALENDAR_REL
        if path.exists():
            with path.open("r", encoding="utf-8") as file:
                cal_full = sorted({line.strip() for line in file if line.strip()})
            source = f"file:{path}"
        else:
            cal_full = [_fmt(d) for d in pd.bdate_range(start=data_start, end=data_end)]
            source = "synthetic(工作日历，未剔除节假日)"

    start_idx = _first_idx_geq(cal_full, data_start)
    end_idx = _last_idx_leq(cal_full, data_end)
    if start_idx is None or end_idx is None or end_idx < start_idx:
        raise ValueError(
            f"日历无法覆盖数据区间 {data_start} ~ {data_end}（日历范围 "
            f"{cal_full[0] if cal_full else '空'} ~ {cal_full[-1] if cal_full else '空'}）"
        )
    return cal_full[start_idx:end_idx + 1], source


# ==============================================================================
# [窗口构建]
# ==============================================================================
def _resolve_spec(profile: str, label_days: int | None, overrides: dict[str, Any]) -> dict[str, Any]:
    """合并 profile 默认值与调用方覆盖项，并派生 embargo/purge。"""
    if profile not in PROFILES:
        raise ValueError(f"未知频率档位: {profile}，可选: {sorted(PROFILES)}")

    spec = copy.deepcopy(PROFILES[profile])
    if label_days is not None:
        spec["label_days"] = int(label_days)
    if spec["label_days"] <= 0:
        raise ValueError(f"label_days 必须为正整数，收到: {spec['label_days']}")

    unknown = sorted(set(overrides) - set(spec))
    if unknown:
        raise ValueError(f"未知参数: {unknown}")
    spec.update(overrides)

    if spec["train_mode"] not in ("rolling", "expanding"):
        raise ValueError(f"train_mode 仅支持 rolling/expanding，收到: {spec['train_mode']}")
    for key in ("train_months", "min_train_months", "valid_months", "test_months", "step_months"):
        if int(spec[key]) <= 0:
            raise ValueError(f"{key} 必须为正整数，收到: {spec[key]}")
    if spec["min_train_months"] > spec["train_months"]:
        raise ValueError("min_train_months 不能大于 train_months")
    if spec["step_months"] < spec["test_months"]:
        raise ValueError(
            f"step_months({spec['step_months']}) 不能小于 test_months({spec['test_months']})，"
            "否则测试段相互重叠"
        )

    spec["embargo_days"] = int(
        max(spec["min_embargo_days"], spec["embargo_mult"] * spec["label_days"])
    )
    spec["purge_days"] = int(max(spec["purge_mult"] * spec["label_days"], spec["label_days"]))
    return spec


def _build_fold(
    cal: Sequence[str],
    test_start_idx: int,
    spec: dict[str, Any],
    warmup_end_idx: int,
) -> dict[str, Any] | None:
    """按单个测试段起点构建一折窗口；不满足约束返回 None。

    约束（全部按交易日下标计算）：
    - 测试段长度 >= max(min_test_days, 3*label_days)，末端残留不足则丢弃
    - valid_end 与 test_start、train_end 与 valid_start 之间各留 embargo_days 个交易日
    - 训练段起点 >= 数据起点 + warmup_days（因子预热）
    - 训练段自然月长度 >= min_train_months
    """
    label_days = int(spec["label_days"])
    embargo = int(spec["embargo_days"])

    test_start = cal[test_start_idx]
    test_end_raw = _shift_days(_shift_months(test_start, int(spec["test_months"])), -1)
    full_end_idx = _last_idx_leq(cal, test_end_raw)
    if full_end_idx is None or full_end_idx < test_start_idx:
        return None
    test_end_idx = min(full_end_idx, len(cal) - 1)

    test_days = test_end_idx - test_start_idx + 1
    required_test_days = max(int(spec["min_test_days"]), 3 * label_days)
    if test_days < required_test_days:
        return None
    full_days = full_end_idx - test_start_idx + 1
    if test_end_idx < full_end_idx and test_days < spec["final_partial_min_ratio"] * full_days:
        return None

    valid_end_idx = test_start_idx - embargo - 1
    if valid_end_idx < 0:
        return None
    valid_start_idx = _first_idx_geq(cal, _shift_months(cal[valid_end_idx], -int(spec["valid_months"])))
    if valid_start_idx is None or valid_start_idx > valid_end_idx:
        return None
    if (valid_end_idx - valid_start_idx + 1) < max(int(spec["min_valid_days"]), 3 * label_days):
        return None

    train_end_idx = valid_start_idx - embargo - 1
    if train_end_idx < 0:
        return None
    if spec["train_mode"] == "expanding":
        train_start_idx = warmup_end_idx
    else:
        train_start_idx = _first_idx_geq(
            cal, _shift_months(cal[train_end_idx], -int(spec["train_months"]))
        )
        if train_start_idx is None:
            return None
    if train_start_idx < warmup_end_idx or train_start_idx > train_end_idx:
        return None
    if _months_between(cal[train_start_idx], cal[train_end_idx]) < spec["min_train_months"]:
        return None

    return {
        "train": (cal[train_start_idx], cal[train_end_idx]),
        "valid": (cal[valid_start_idx], cal[valid_end_idx]),
        "test": (cal[test_start_idx], cal[test_end_idx]),
    }


def validate_rolling_windows(
    windows: Sequence[dict[str, Any]],
    label_days: int,
    embargo_days: int,
    calendar_dates: Sequence[str],
) -> list[str]:
    """校验窗口集合的时序合法性，返回问题列表（空列表=通过）。

    检查项：段内顺序、测试段不重叠、段间交易日间隔 >= embargo、
    训练/验证段末端标签在下一段开始前已实现。
    """
    pos = {date: idx for idx, date in enumerate(calendar_dates)}
    issues: list[str] = []
    prev_test_end: str | None = None

    for window in windows:
        name = window.get("name", "?")
        train_start, train_end = window["train"]
        valid_start, valid_end = window["valid"]
        test_start, test_end = window["test"]

        if not (train_start <= train_end < valid_start <= valid_end < test_start <= test_end):
            issues.append(f"{name}: 段顺序或边界不合法")
            continue
        missing = [d for d in (train_start, train_end, valid_start, valid_end, test_start, test_end)
                   if d not in pos]
        if missing:
            issues.append(f"{name}: 以下日期不在交易日历中 {missing}")
            continue

        tr_end, va_start, va_end, te_start = (pos[train_end], pos[valid_start],
                                              pos[valid_end], pos[test_start])
        if va_start - tr_end - 1 < embargo_days:
            issues.append(f"{name}: train→valid 间隔 {va_start - tr_end - 1} < embargo {embargo_days}")
        if te_start - va_end - 1 < embargo_days:
            issues.append(f"{name}: valid→test 间隔 {te_start - va_end - 1} < embargo {embargo_days}")
        if tr_end + label_days >= va_start:
            issues.append(f"{name}: 训练末端标签跨入验证段")
        if va_end + label_days >= te_start:
            issues.append(f"{name}: 验证末端标签跨入测试段")
        if prev_test_end is not None and test_start <= prev_test_end:
            issues.append(f"{name}: 测试段与上一折重叠（{prev_test_end} ~ {test_start}）")
        prev_test_end = test_end

    return issues


def build_rolling_windows(
    profile: str = "mid_low",
    *,
    data_start: str,
    data_end: str,
    label_days: int | None = None,
    calendar_path: str | Path | None = None,
    calendar_dates: Sequence[Any] | None = None,
    max_folds: int | None = None,
    **overrides: Any,
) -> dict[str, Any]:
    """生成指定频率档位的滚动窗口方案。

    入参：
    - profile: high_freq / mid_low / low_freq
    - data_start/data_end: 可用数据区间（含端点，字符串 YYYY-MM-DD）
    - label_days: 标签持有交易日，None 时用档位默认值（1/5/20）
    - calendar_path/calendar_dates: 交易日历来源，二选一；都为空时尝试项目默认日历
    - max_folds: 只保留最近 N 折（None=全部）
    - overrides: 覆盖档位字段，如 train_months=48、train_mode="expanding"

    返回：
    - 字典，含 rolling_windows（name/train/valid/test）、embargo_days、purge_days、
      profile、label_days、折数与 OOS 区间等元信息，可直接 apply 到训练配置

    异常：
    - 数据区间不足、日历缺失、参数非法时抛出 ValueError
    """
    spec = _resolve_spec(profile, label_days, overrides)
    calendar, calendar_source = _load_calendar(calendar_path, calendar_dates, data_start, data_end)

    warmup_end_idx = int(spec["warmup_days"])
    if warmup_end_idx >= len(calendar) - int(spec["label_days"]):
        raise ValueError(
            f"数据区间 {calendar[0]} ~ {calendar[-1]} 仅 {len(calendar)} 个交易日，"
            f"不足以提供 {warmup_end_idx} 天因子预热 + 训练/验证/测试段"
        )

    # 测试段起点按自然月对齐，从数据起点所在月开始向后滚动；
    # 下一折起点强制落在上一折测试结束日之后，避免端点被两折共用
    cursor_month = pd.Timestamp(calendar[0]).replace(day=1)
    step_months = int(spec["step_months"])
    folds: list[dict[str, Any]] = []
    prev_test_end_idx = -1
    k = 0
    while True:
        candidate = (cursor_month + pd.DateOffset(months=k * step_months)).strftime("%Y-%m-%d")
        if candidate > calendar[-1]:
            break
        candidate_idx = _first_idx_geq(calendar, candidate)
        if candidate_idx is None:
            break
        test_start_idx = max(candidate_idx, prev_test_end_idx + 1)
        if test_start_idx >= len(calendar):
            break
        fold = _build_fold(calendar, test_start_idx, spec, warmup_end_idx)
        if fold is not None:
            folds.append(fold)
            prev_test_end_idx = _last_idx_leq(calendar, fold["test"][1])
        k += 1
        if k > 5000:  # 防御异常步长导致死循环
            raise RuntimeError("滚动窗口生成超过 5000 次迭代，请检查 step_months/data 区间")

    if not folds:
        raise ValueError(
            "没有满足约束的窗口：请提前 data_start（提供更多训练历史）、缩短 "
            "train_months/warmup_days，或放宽 min_train_months"
        )

    if max_folds is not None:
        if max_folds <= 0:
            raise ValueError(f"max_folds 必须为正整数，收到: {max_folds}")
        folds = folds[-max_folds:]

    windows = [
        {
            "name": f"Test_{fold['test'][0].replace('-', '')[:6]}",
            "train": fold["train"],
            "valid": fold["valid"],
            "test": fold["test"],
        }
        for fold in folds
    ]

    issues = validate_rolling_windows(
        windows,
        label_days=int(spec["label_days"]),
        embargo_days=int(spec["embargo_days"]),
        calendar_dates=calendar,
    )
    if issues:
        raise ValueError("窗口校验失败:\n- " + "\n- ".join(issues))

    return {
        "profile": profile,
        "profile_desc": spec["desc"],
        "label_days": int(spec["label_days"]),
        "train_months": int(spec["train_months"]),
        "valid_months": int(spec["valid_months"]),
        "test_months": int(spec["test_months"]),
        "step_months": step_months,
        "train_mode": spec["train_mode"],
        "warmup_days": int(spec["warmup_days"]),
        "embargo_days": int(spec["embargo_days"]),
        "purge_days": int(spec["purge_days"]),
        "calendar_source": calendar_source,
        "data_start": calendar[0],
        "data_end": calendar[-1],
        "n_folds": len(windows),
        "oos_start": windows[0]["test"][0],
        "oos_end": windows[-1]["test"][1],
        "rolling_windows": windows,
    }


def apply_rolling_windows(config: dict[str, Any], spec: dict[str, Any]) -> dict[str, Any]:
    """把窗口方案写入训练配置（深拷贝，不改原配置）。

    - 覆盖 config["rolling_windows"]
    - 若存在 purged_kfold，则同步 purge_days 到方案建议值
    """
    cfg = copy.deepcopy(config)
    cfg["rolling_windows"] = copy.deepcopy(spec["rolling_windows"])
    if isinstance(cfg.get("purged_kfold"), dict):
        cfg["purged_kfold"]["purge_days"] = int(spec["purge_days"])
    return cfg


def apply_profile_to_config(
    config: dict[str, Any],
    profile: str = "mid_low",
    *,
    data_start: str | Path | None = None,
    data_end: str | Path | None = None,
    label_days: int | None = None,
    calendar_path: str | Path | None = None,
    max_folds: int | None = None,
    sync_start_time: bool = True,
    **overrides: Any,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """生成窗口方案并写入训练配置，供训练脚本一步调用。

    入参：
    - config: 训练配置字典，默认从 start_time/end_time 读取数据区间
    - profile: high_freq / mid_low / low_freq
    - data_start/data_end: 覆盖数据区间；None 时取 config["start_time"]/["end_time"]
    - label_days/calendar_path/max_folds: 透传给 build_rolling_windows
    - sync_start_time: 是否把 config["start_time"] 同步为实际数据起点；
      特征缓存必须覆盖最早训练段，否则早期的折会缺特征
    - overrides: 覆盖档位字段，如 train_months=48、train_mode="expanding"

    返回：
    - (新配置, 窗口方案 spec)；新配置为深拷贝，原配置不被修改

    异常：
    - 参数非法、数据区间不足、日历缺失时抛出 ValueError
    """
    spec = build_rolling_windows(
        profile=profile,
        data_start=str(data_start or config["start_time"]),
        data_end=str(data_end or config["end_time"]),
        label_days=label_days,
        calendar_path=calendar_path,
        max_folds=max_folds,
        **overrides,
    )
    cfg = apply_rolling_windows(config, spec)
    if sync_start_time:
        cfg["start_time"] = spec["data_start"]
    return cfg, spec


# ==============================================================================
# [命令行] 查看 / 导出窗口方案
# ==============================================================================
def _fmt_window_table(spec: dict[str, Any]) -> str:
    """把方案渲染成等宽表格文本。"""
    lines = [
        f"=== 滚动窗口方案: {spec['profile']}（{spec['profile_desc']}）===",
        f"标签跨度: {spec['label_days']}D | 训练 {spec['train_months']}m | "
        f"验证 {spec['valid_months']}m | 测试 {spec['test_months']}m | "
        f"步长 {spec['step_months']}m | 模式 {spec['train_mode']}",
        f"Embargo: {spec['embargo_days']} 交易日 | Purge: {spec['purge_days']} 交易日 | "
        f"预热: {spec['warmup_days']} 交易日",
        f"数据区间: {spec['data_start']} ~ {spec['data_end']}（日历: {spec['calendar_source']}）",
        f"折数: {spec['n_folds']} | OOS: {spec['oos_start']} ~ {spec['oos_end']}",
        "",
        f"{'#':>3}  {'窗口名':<12} {'训练':<25} {'验证':<25} {'测试':<25}",
    ]
    for idx, window in enumerate(spec["rolling_windows"], 1):
        train = f"{window['train'][0]} ~ {window['train'][1]}"
        valid = f"{window['valid'][0]} ~ {window['valid'][1]}"
        test = f"{window['test'][0]} ~ {window['test'][1]}"
        lines.append(f"{idx:>3}  {window['name']:<12} {train:<25} {valid:<25} {test:<25}")
    return "\n".join(lines)


def _build_arg_parser() -> argparse.ArgumentParser:
    """构造命令行参数解析器。"""
    parser = argparse.ArgumentParser(
        description="生成高频/中低频/低频三类策略的滚动窗口方案",
    )
    parser.add_argument("--list-profiles", action="store_true", help="列出全部频率档位后退出")
    parser.add_argument("--profile", default="mid_low", help="频率档位: high_freq/mid_low/low_freq")
    parser.add_argument("--label-days", type=int, default=None, help="标签持有交易日（覆盖档位默认值）")
    parser.add_argument("--start", default=None, help="可用数据起点 YYYY-MM-DD")
    parser.add_argument("--end", default=None, help="可用数据终点 YYYY-MM-DD")
    parser.add_argument("--calendar", default=None, help="交易日历文件；缺省尝试 qlib_data/calendars/day.txt")
    parser.add_argument("--max-folds", type=int, default=None, help="只保留最近 N 折")
    parser.add_argument("--train-months", type=int, default=None)
    parser.add_argument("--min-train-months", type=int, default=None)
    parser.add_argument("--valid-months", type=int, default=None)
    parser.add_argument("--test-months", type=int, default=None)
    parser.add_argument("--step-months", type=int, default=None)
    parser.add_argument("--train-mode", choices=["rolling", "expanding"], default=None)
    parser.add_argument("--warmup-days", type=int, default=None)
    parser.add_argument("--embargo-mult", type=int, default=None)
    parser.add_argument("--min-embargo-days", type=int, default=None)
    parser.add_argument("--purge-mult", type=int, default=None)
    parser.add_argument("--min-test-days", type=int, default=None)
    parser.add_argument("--format", choices=["table", "json", "yaml"], default="table")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """命令行入口。"""
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    if args.list_profiles:
        for name, profile in PROFILES.items():
            print(f"{name:<10} label={profile['label_days']}D | "
                  f"train={profile['train_months']}m valid={profile['valid_months']}m "
                  f"test={profile['test_months']}m step={profile['step_months']}m | "
                  f"{profile['desc']}")
        return 0

    if not args.start or not args.end:
        parser.error("--start 与 --end 为必填（查看档位请用 --list-profiles）")

    override_keys = (
        "train_months", "min_train_months", "valid_months", "test_months", "step_months",
        "train_mode", "warmup_days", "embargo_mult", "min_embargo_days", "purge_mult",
        "min_test_days",
    )
    overrides = {key: getattr(args, key) for key in override_keys if getattr(args, key) is not None}

    try:
        spec = build_rolling_windows(
            profile=args.profile,
            data_start=args.start,
            data_end=args.end,
            label_days=args.label_days,
            calendar_path=args.calendar,
            max_folds=args.max_folds,
            **overrides,
        )
    except ValueError as exc:
        print(f"[ERROR] {exc}")
        return 2

    if args.format == "json":
        print(json.dumps(spec, ensure_ascii=False, indent=2, default=str))
    elif args.format == "yaml":
        import yaml

        payload = copy.deepcopy(spec)
        payload["rolling_windows"] = [
            {**window, "train": list(window["train"]),
             "valid": list(window["valid"]), "test": list(window["test"])}
            for window in payload["rolling_windows"]
        ]
        print(yaml.safe_dump(payload, allow_unicode=True, sort_keys=False))
    else:
        print(_fmt_window_table(spec))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
