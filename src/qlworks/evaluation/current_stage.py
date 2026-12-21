"""当前阶段监控：对已入池因子做近期有效性复核。

研究准入仍严格使用 2023-01-01 之前的数据；本模块使用最近 12~24 个月的
行情做衰减监测，只产出监控报告，不回写历史准入结论，避免选择泄漏。
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Dict, Optional

import pandas as pd

from qlworks.pipeline_config import FAMILY_CORE_THRESHOLDS
from qlworks.evaluation.factor_stats import (
    _resolve_factor_horizon,
    daily_ic_series,
    load_warehouse_series,
    normalize_factor_family,
    nw_icir,
    slice_period,
)


def evaluate_current_stage(
    candidate_pool: dict,
    warehouse_root: Path,
    label_frames: Dict[int, Optional[pd.Series]],
    *,
    start: str,
    end: str,
    min_obs: int = 10,
    statuses: tuple[str, ...] = ("admitted",),
) -> dict:
    """评估候选池已入池因子的当前阶段状态。

    入参:
        candidate_pool: candidate_pool.json 内容。
        warehouse_root: 因子仓库根目录。
        label_frames: {horizon: 最近监控窗口标签}。
        start/end: 监控窗口。
        min_obs: 最低有效 IC 天数。
        statuses: 纳入监控的资产状态；默认仅 Alpha 候选池 admitted，
            训练监控可额外传入 selected 以覆盖自定义 factor set 成员。
    出参:
        监控报告字典，含 active/watch/insufficient_data 汇总和逐因子明细。
    """
    entries = [
        f for f in (candidate_pool.get("factors") or [])
        if isinstance(f, dict) and f.get("status", "admitted") in set(statuses)
    ]
    rows = []
    for entry in entries:
        name = str(entry.get("name") or "")
        if not name:
            continue
        horizon = _resolve_factor_horizon(entry, entry.get("label_horizon"))
        family = normalize_factor_family(entry.get("category", ""))
        floor = (FAMILY_CORE_THRESHOLDS.get(family) or {}).get("icir_min")
        series = load_warehouse_series(warehouse_root, name, start, end)
        label = label_frames.get(horizon)
        row = {
            "name": name,
            "family": family,
            "label_horizon": horizon,
            "suggested_rebalance_days": entry.get("suggested_rebalance_days") or horizon,
            "direction": entry.get("direction"),
            "status": "insufficient_data",
        }
        if series is None or label is None:
            row["reason"] = "warehouse series or label missing"
            rows.append(row)
            continue
        ic = daily_ic_series(
            slice_period(series, start, end),
            slice_period(label, start, end),
        )
        n_obs = int(len(ic))
        if n_obs < int(min_obs or 10):
            row["n_obs"] = n_obs
            row["reason"] = "insufficient IC observations"
            rows.append(row)
            continue
        ic_mean = float(ic.mean())
        icir = float(nw_icir(ic, horizon=horizon))
        expected_dir = str(entry.get("direction") or "").lower()
        direction_ok = (
            ic_mean > 0 if expected_dir == "positive"
            else ic_mean < 0 if expected_dir == "negative"
            else True
        )
        threshold_ok = True if floor is None else abs(icir) >= float(floor)
        row.update({
            "n_obs": n_obs,
            "ic_mean": round(ic_mean, 6),
            "icir_nw": round(icir, 4),
            "positive_ic_ratio": round(float((ic > 0).mean()), 4),
            "icir_floor": floor,
            "direction_ok": bool(direction_ok),
            "status": "active" if threshold_ok and direction_ok else "watch",
        })
        if not threshold_ok:
            row["reason"] = "ICIR below family floor"
        elif not direction_ok:
            row["reason"] = "direction flipped"
        rows.append(row)

    counts = {
        "active": sum(1 for r in rows if r["status"] == "active"),
        "watch": sum(1 for r in rows if r["status"] == "watch"),
        "insufficient_data": sum(1 for r in rows if r["status"] == "insufficient_data"),
    }
    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "window": {"start": start, "end": end},
        "total": len(rows),
        "counts": counts,
        "note": "当前阶段监控用于观察衰减，不修改历史准入口径",
        "factors": rows,
    }
