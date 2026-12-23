"""真实本地行情的离线验收：只读 Qlib 与因子仓库，生成完整离线证据。

本模块不连接实盘、不修改候选池、注册表或共享数据。它把真实历史行情、
已物化因子、可实施多头、容量情景、组合净边际、前向监测和研究卡串成
一份可审计的离线报告；所有结论均标记为离线情景，不代表实盘能力。
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from qlworks.evaluation import ashare_portfolio as ap
from qlworks.evaluation.factor_stats import (
    _factor_direction_metadata,
    qlib_source_signature,
)
from qlworks.evaluation.forward_monitor import (
    ForwardMonitorData,
    ForwardMonitorSpec,
    run_forward_monitor,
)
from qlworks.evaluation.portfolio_calibration import build_market_panel
from qlworks.evaluation.research_card import (
    build_research_card,
    validate_research_card,
)
from qlworks.evaluation.shadow import run_shadow_comparison
from qlworks.experiment_identity import build_experiment_identity
from qlworks.factors.filter_utils import build_ashare_mask
from qlworks.mining import grammar as G
from qlworks.models.ablation import FrozenAblationSpec
from qlworks.pipeline_config import TransactionCostModel
from qlworks.runtime_manifest import collect_runtime_manifest


ROOT = Path(__file__).resolve().parents[3]


@dataclass(frozen=True)
class LocalOfflineSpec:
    """真实本地历史离线验收配置。"""

    qlib_data_dir: Path
    warehouse_root: Path
    factor_set_path: Path
    start_time: str = "2020-01-02"
    end_time: str = "2024-12-31"
    horizon: int = 5
    n_instruments: int = 40
    max_factors: int = 4
    top_k: int = 10
    max_position_weight: float = 0.10
    max_industry_weight: float = 0.35
    min_instruments: int = 20
    min_coverage: float = 0.70
    cost_bps_scenarios: tuple[float, ...] = (25.0, 50.0)
    aum_levels: tuple[float, ...] = (1e8, 5e8, 1e9)
    max_participation: float = 0.10
    impact_coeff_bps: float = 10.0
    seed: int = 7
    factor_name: str = "OFFLINE_LOCAL"
    forward_training_end: str = "2022-12-31"
    last_processed_date: str = "2022-12-31"

    def __post_init__(self) -> None:
        """规范化路径并在进入数据读取前校验数值边界。"""
        object.__setattr__(self, "qlib_data_dir", Path(self.qlib_data_dir))
        object.__setattr__(self, "warehouse_root", Path(self.warehouse_root))
        object.__setattr__(self, "factor_set_path", Path(self.factor_set_path))
        if pd.Timestamp(self.start_time) >= pd.Timestamp(self.end_time):
            raise ValueError("start_time 必须早于 end_time")
        if int(self.horizon) <= 0:
            raise ValueError("horizon 必须为正整数")
        if int(self.n_instruments) < 10 or int(self.min_instruments) < 10:
            raise ValueError("n_instruments/min_instruments 至少为 10")
        if int(self.max_factors) < 2:
            raise ValueError("至少需要 2 个因子完成 shadow 与组合边际验收")
        if int(self.top_k) <= 0:
            raise ValueError("top_k 必须为正整数")
        if not (0.0 < float(self.max_position_weight) <= 1.0):
            raise ValueError("max_position_weight 必须在 (0, 1]")
        if not (0.0 < float(self.max_industry_weight) <= 1.0):
            raise ValueError("max_industry_weight 必须在 (0, 1]")
        if not (0.0 < float(self.min_coverage) <= 1.0):
            raise ValueError("min_coverage 必须在 (0, 1]")
        if not self.cost_bps_scenarios or any(
            not math.isfinite(float(x)) or float(x) < 0.0
            for x in self.cost_bps_scenarios
        ):
            raise ValueError("cost_bps_scenarios 必须是非负有限数序列")
        if not self.aum_levels or any(
            not math.isfinite(float(x)) or float(x) < 0.0
            for x in self.aum_levels
        ):
            raise ValueError("aum_levels 必须是非负有限数序列")
        if not (0.0 < float(self.max_participation) <= 1.0):
            raise ValueError("max_participation 必须在 (0, 1]")
        if not math.isfinite(float(self.impact_coeff_bps)) or float(self.impact_coeff_bps) < 0:
            raise ValueError("impact_coeff_bps 必须为非负有限数")


def _relative_path(path: Path) -> str:
    """尽量以仓库相对路径记录来源，便于复现且避免暴露绝对目录。"""
    try:
        return Path(path).resolve().relative_to(ROOT.resolve()).as_posix()
    except Exception:
        return Path(path).name


def _normalise_multiindex(obj):
    """统一为 (datetime, instrument) MultiIndex，证券代码转小写。"""
    if not isinstance(obj.index, pd.MultiIndex):
        raise ValueError("离线数据索引必须为 MultiIndex")
    if not {"datetime", "instrument"} <= set(obj.index.names):
        raise ValueError("离线数据索引必须含 datetime 与 instrument")
    out = obj.copy()
    inst_pos = out.index.names.index("instrument")
    dt_pos = out.index.names.index("datetime")
    levels = list(out.index.levels)
    levels[inst_pos] = pd.Index(
        [str(v).strip().lower() for v in levels[inst_pos]], name="instrument"
    )
    levels[dt_pos] = pd.to_datetime(levels[dt_pos])
    out.index = out.index.set_levels(levels)
    out.index = out.index.reorder_levels(["datetime", "instrument"])
    out = out.sort_index()
    if out.index.has_duplicates:
        out = out[~out.index.duplicated(keep="last")]
    return out


def _extract_expression(raw: Mapping[str, Any], meta: Mapping[str, Any]) -> str:
    """从因子集或仓库元数据提取 Qlib 表达式。"""
    value = raw.get("expression")
    if isinstance(value, Mapping):
        value = value.get("qlib")
    if not value:
        value = (meta.get("expression") or {}).get("qlib") if isinstance(
            meta.get("expression"), Mapping
        ) else ""
    return str(value or raw.get("name") or "")


def _load_factor_entries(spec: LocalOfflineSpec) -> list[dict]:
    """读取因子集并按预评估方向筛选可用仓库因子。"""
    path = Path(spec.factor_set_path)
    if not path.exists():
        raise FileNotFoundError(f"因子集不存在: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    entries: list[dict] = []
    missing: list[str] = []
    for raw in payload.get("factors") or []:
        if not isinstance(raw, dict):
            continue
        if str(raw.get("status") or "admitted").lower() != "admitted":
            continue
        name = str(raw.get("name") or "").strip()
        if not name:
            continue
        parquet = Path(spec.warehouse_root) / name / "data.parquet"
        if not parquet.exists():
            missing.append(name)
            continue
        direction = _factor_direction_metadata(raw)
        if direction is None:
            raise ValueError(f"因子 {name} 缺少预评估方向，不能进入离线验收")
        meta_path = Path(spec.warehouse_root) / name / "meta.json"
        meta = {}
        if meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except Exception:
                meta = {}
        entries.append({
            "name": name,
            "direction": direction,
            "direction_value": 1 if direction == "positive" else -1,
            "direction_source": str(
                raw.get("direction_source")
                or (meta.get("direction_source") if isinstance(meta, dict) else "")
                or "pre_evaluation_metadata"
            ),
            "family": str(
                raw.get("category") or (meta.get("category") if isinstance(meta, dict) else "")
                or "other"
            ),
            "expression": _extract_expression(raw, meta),
            "parquet": parquet,
            "metadata": meta,
        })
        if len(entries) >= int(spec.max_factors):
            break
    if len(entries) < 2:
        raise ValueError(
            f"可用且有方向的仓库因子不足 2 个（缺仓库: {missing[:5]}）"
        )
    return entries


def _hash_order(codes: Sequence[str], seed: int) -> list[str]:
    """生成确定性股票抽样顺序，避免按代码段或收益截断。"""
    salt = f"qlibworks_offline_local_v1:{int(seed)}"
    return sorted(
        codes,
        key=lambda code: hashlib.sha1(
            f"{salt}:{str(code).lower()}".encode("utf-8")
        ).hexdigest(),
    )


def _load_filtered_factor(
    path: Path,
    codes: Sequence[str],
    index: pd.MultiIndex,
    start_time: str,
    end_time: str,
) -> pd.Series:
    """按股票和日期下推过滤读取仓库因子，避免加载全市场全历史。"""
    upper_codes = sorted({str(code).upper() for code in codes})
    try:
        frame = pd.read_parquet(
            path,
            columns=["value"],
            filters=[
                ("instrument", "in", upper_codes),
                ("datetime", ">=", pd.Timestamp(start_time)),
                ("datetime", "<=", pd.Timestamp(end_time)),
            ],
        )
    except Exception:
        from qlworks.evaluation.factor_store import read_warehouse_parquet

        frame = read_warehouse_parquet(
            path, start_date=start_time, end_date=end_time, columns=["value"]
        )
    if frame is None or frame.empty or "value" not in frame.columns:
        return pd.Series(np.nan, index=index, dtype=float)
    frame = frame.reset_index()
    if "instrument" not in frame.columns or "datetime" not in frame.columns:
        return pd.Series(np.nan, index=index, dtype=float)
    frame["instrument"] = frame["instrument"].astype(str).str.strip().str.lower()
    frame["datetime"] = pd.to_datetime(frame["datetime"])
    frame = frame[frame["instrument"].isin([str(c).lower() for c in codes])]
    if frame.empty:
        return pd.Series(np.nan, index=index, dtype=float)
    series = (
        frame.set_index(["datetime", "instrument"])["value"]
        .astype(float)
        .sort_index()
        .reindex(index)
    )
    return series.replace([np.inf, -np.inf], np.nan)


def _select_complete_instruments(
    market: pd.DataFrame,
    forward: pd.Series,
    exec_market: pd.DataFrame,
    rebalance_dates: Sequence[pd.Timestamp],
    spec: LocalOfflineSpec,
) -> tuple[list[str], dict]:
    """按确定性抽样与完整覆盖筛选可回放股票样本。"""
    codes = sorted(market.index.get_level_values("instrument").unique())
    hash_order = _hash_order(codes, spec.seed)
    candidate_count = min(len(hash_order), max(int(spec.n_instruments) * 3, 120))
    candidate_codes = hash_order[:candidate_count]
    mask = market.index.get_level_values("instrument").isin(candidate_codes)
    sig = market.loc[mask]
    ex = exec_market.reindex(sig.index)
    ret = forward.reindex(sig.index)
    reb_mask = sig.index.get_level_values("datetime").isin(rebalance_dates)
    if not reb_mask.any():
        raise ValueError("候选股票在调仓日没有可用行情")
    sig = sig.loc[reb_mask]
    ex = ex.loc[reb_mask]
    ret = ret.loc[reb_mask]
    required = ("entry_gap", "amount", "volume", "close_price", "next_open_price")
    missing_cols = [col for col in required if col not in sig.columns]
    if missing_cols:
        raise ValueError(f"行情面板缺少执行字段: {missing_cols}")
    valid = pd.Series(True, index=sig.index, dtype=bool)
    for col in ("entry_gap", "amount", "volume", "close_price", "next_open_price"):
        valid &= np.isfinite(pd.to_numeric(sig[col], errors="coerce").to_numpy(float))
    valid &= np.isfinite(pd.to_numeric(ex["volume"], errors="coerce").to_numpy(float))
    valid &= ex["execution_date"].notna().to_numpy()
    valid &= np.isfinite(pd.to_numeric(ret, errors="coerce").to_numpy(float))
    valid_s = pd.Series(valid, index=sig.index)
    complete_counts = valid_s.groupby(level="instrument").sum()
    observed_counts = sig.groupby(level="instrument").size()
    complete = [
        code for code in candidate_codes
        if int(observed_counts.get(code, 0)) == len(rebalance_dates)
        and int(complete_counts.get(code, 0)) == len(rebalance_dates)
    ]
    if len(complete) < int(spec.min_instruments):
        raise ValueError(
            f"调仓日完整覆盖股票不足: {len(complete)} < {spec.min_instruments}"
        )
    selected = complete[: int(spec.n_instruments)]
    coverage = {
        "candidate_count": int(len(candidate_codes)),
        "complete_count": int(len(complete)),
        "selected_count": int(len(selected)),
        "rebalance_date_count": int(len(rebalance_dates)),
        "selection_rule": "sha1_hash_deterministic_complete_case",
        "min_instruments": int(spec.min_instruments),
    }
    return selected, coverage


def _build_forward_monitor(
    daily: pd.DataFrame,
    period_panel: pd.DataFrame,
    period_base: pd.DataFrame,
    market_sel: pd.DataFrame,
    exec_sel: pd.DataFrame,
    factor_names: Sequence[str],
    rebalance_dates: Sequence[pd.Timestamp],
    spec: LocalOfflineSpec,
) -> dict:
    """从真实历史面板构造前向监测输入并运行顾问性监测。"""
    cutoff = pd.Timestamp(spec.forward_training_end)
    fwd_dates = [d for d in rebalance_dates if pd.Timestamp(d) > cutoff]
    if len(fwd_dates) < 20:
        raise ValueError("前向监测新增调仓期不足 20 期")
    fwd_period = period_panel.loc[
        period_panel.index.get_level_values("datetime").isin(fwd_dates)
    ].copy()
    fwd_sig = period_base.reindex(fwd_period.index)
    fwd_exec = exec_sel.reindex(fwd_period.index)
    price_frame = market_sel[["close_price", "next_open_price"]].reindex(fwd_sig.index)
    fwd_prices = pd.concat([price_frame, fwd_exec[["execution_date"]]], axis=1)
    mask = build_ashare_mask(
        fwd_period,
        data_dir=spec.qlib_data_dir,
        execution_dates=fwd_period["execution_date"],
    )
    holdings_rows: list[dict] = []
    execution_rows: list[dict] = []
    prev_weights: dict[str, float] = {}
    for dt, group in fwd_period.groupby(level="datetime", sort=True):
        day = group.droplevel("datetime")
        group_mask = mask.reindex(group.index)
        buyable = (
            group_mask["can_buy"].fillna(False).to_numpy(bool)
            & np.isfinite(pd.to_numeric(day["score"], errors="coerce").to_numpy(float))
            & np.isfinite(pd.to_numeric(day["ret"], errors="coerce").to_numpy(float))
        )
        candidates = day.loc[buyable].sort_values("score", ascending=False).head(
            int(spec.top_k)
        )
        weight = (
            min(1.0 / len(candidates), float(spec.max_position_weight))
            if len(candidates) else 0.0
        )
        current = {
            str(name): float(weight)
            for name in candidates.index
            if weight > 0.0
        }
        for name, w in current.items():
            holdings_rows.append({
                "datetime": pd.Timestamp(dt),
                "instrument": str(name),
                "weight": float(w),
            })
        for name in sorted(set(prev_weights) | set(current)):
            delta = float(current.get(name, 0.0)) - float(prev_weights.get(name, 0.0))
            if abs(delta) <= 1e-12:
                continue
            price_key = (pd.Timestamp(dt), str(name))
            try:
                price = fwd_prices.loc[price_key]
            except KeyError:
                continue
            arrival = float(price["close_price"])
            fill = float(price["next_open_price"])
            exec_dt = price["execution_date"]
            if (
                not np.isfinite(arrival) or arrival <= 0.0
                or not np.isfinite(fill) or fill <= 0.0
                or pd.isna(exec_dt)
            ):
                continue
            execution_rows.append({
                "datetime": pd.Timestamp(exec_dt),
                "instrument": str(name),
                "arrival_price": arrival,
                "fill_price": fill,
                "quantity": abs(delta) * 1e8 / arrival,
                "side": "buy" if delta > 0.0 else "sell",
            })
        prev_weights = current
    if not holdings_rows or not execution_rows:
        raise ValueError("前向监测没有构造出有效持仓或执行明细")
    holdings = pd.DataFrame(holdings_rows).set_index(["datetime", "instrument"])
    executions = pd.DataFrame(execution_rows).sort_values("datetime").reset_index(drop=True)
    if executions.empty:
        raise ValueError("前向监测执行明细为空")

    # 真实前向收益标签用于 IC；持有贡献使用上一调仓期的已知实现收益。
    period_ret = pd.to_numeric(period_base["ret"], errors="coerce")
    realized = period_ret.groupby(level="instrument").shift(1).reindex(holdings.index)
    forward_mask = daily.index.get_level_values("datetime") > cutoff
    fwd_daily = daily.loc[forward_mask]
    factor_all = fwd_daily["score"].rename("factor")
    label_all = fwd_daily["ret"].rename("label")
    peers_all = fwd_daily[list(factor_names)].rename(
        columns={name: f"peer_{name}" for name in factor_names}
    )
    market_return = fwd_daily.groupby(level="datetime")["change_pct"].mean().rename("mkt")
    fwd_data = ForwardMonitorData(
        factor=factor_all,
        label=label_all,
        returns=realized,
        holdings=holdings,
        executions=executions,
        peer_factors=peers_all,
        market_return=market_return,
    )
    fwd_spec = ForwardMonitorSpec(
        factor_name=spec.factor_name,
        expected_direction=1,
        training_end=spec.forward_training_end,
        rolling_window=20,
        min_new_periods=20,
        downgrade_icir=0.20,
        direction_realization_min=0.55,
        turnover_max=0.80,
        slippage_bps_max=30.0,
        crowding_max=0.70,
        conditional_corr_max=0.70,
    )
    return run_forward_monitor(
        fwd_data, fwd_spec, last_processed_date=spec.last_processed_date
    )


def _build_local_sections(spec: LocalOfflineSpec) -> dict:
    """构造真实本地数据的全部离线验收段。"""
    entries = _load_factor_entries(spec)
    factor_names = [item["name"] for item in entries]
    directions = {item["name"]: int(item["direction_value"]) for item in entries}
    cutoff = (
        pd.Timestamp(spec.end_time) + pd.Timedelta(days=1)
    ).strftime("%Y-%m-%d")
    panel = build_market_panel(
        spec.qlib_data_dir,
        horizon=int(spec.horizon),
        window_start=spec.start_time,
        cutoff_date=cutoff,
        instruments="main_board",
        include_prices=True,
    )
    market = _normalise_multiindex(panel["market"])
    forward = _normalise_multiindex(panel["forward"])
    # Qlib daily_prices.amount 为千元；组合参与率按元计量，进入模拟前统一换算。
    if "amount" in market.columns:
        market["amount"] = pd.to_numeric(market["amount"], errors="coerce") * 1000.0
    dates = pd.DatetimeIndex(market.index.get_level_values("datetime").unique()).sort_values()
    rebalance_dates = dates[:: int(spec.horizon)]
    if len(rebalance_dates) < 20:
        raise ValueError("真实历史调仓期不足 20 期，无法完成离线验收")
    codes = sorted(market.index.get_level_values("instrument").unique())
    hash_order = _hash_order(codes, spec.seed)
    candidate_codes = hash_order[: min(len(hash_order), max(spec.n_instruments * 3, 120))]
    market_cand = market.loc[
        market.index.get_level_values("instrument").isin(candidate_codes)
    ]
    exec_cand = ap._execution_aligned_market(
        market_cand.drop(
            columns=["close_price", "next_open_price", "execution_date"],
            errors="ignore",
        ),
        market_cand.index,
    )
    selected, selection = _select_complete_instruments(
        market_cand, forward, exec_cand, rebalance_dates, spec
    )
    market_sel = market.loc[
        market.index.get_level_values("instrument").isin(selected)
    ].copy()
    exec_sel = exec_cand.reindex(market_sel.index)
    signal_end = str(market_sel.index.get_level_values("datetime").max().date())
    factor_frame = pd.DataFrame(
        {
            item["name"]: _load_filtered_factor(
                item["parquet"], selected, market_sel.index, spec.start_time, signal_end
            )
            for item in entries
        },
        index=market_sel.index,
    )
    ranked = factor_frame.groupby(level="datetime").rank(pct=True)
    direction_series = pd.Series(directions, dtype=float)
    score = ranked.mul(direction_series, axis=1).mean(axis=1)
    daily = market_sel.join(factor_frame)
    daily["ret"] = forward.reindex(daily.index)
    daily["score"] = score
    period_mask = daily.index.get_level_values("datetime").isin(rebalance_dates)
    period_base = daily.loc[period_mask].copy()
    period_exec = exec_sel.reindex(period_base.index)
    period_panel = pd.DataFrame(index=period_base.index)
    period_panel["score"] = period_base["score"]
    period_panel["ret"] = period_base["ret"]
    period_panel["industry"] = period_base["industry"]
    period_panel["amount"] = period_base["amount"]
    period_panel["volume"] = period_exec["volume"]
    period_panel["entry_gap"] = period_base["entry_gap"]
    period_panel["execution_date"] = period_exec["execution_date"]
    if period_panel.isna().any().any():
        raise ValueError("调仓面板仍存在缺失必需字段，不能进入组合验收")
    benchmark_period = period_panel.groupby(level="datetime")["ret"].mean()
    annual_factor = 252.0 / float(spec.horizon)

    shadow_frame = period_base[list(factor_names) + ["ret"]].dropna()
    shadow_dates = pd.DatetimeIndex(
        shadow_frame.index.get_level_values("datetime").unique()
    ).sort_values()
    if len(shadow_dates) < 20:
        raise ValueError("shadow 样本日期不足")
    train_end = shadow_dates[int(len(shadow_dates) * 0.40)]
    valid_end = shadow_dates[int(len(shadow_dates) * 0.65)]
    oos_start = shadow_dates[int(len(shadow_dates) * 0.70)]
    oos_end = shadow_dates[-1]
    champion = list(factor_names[:-1]) if len(factor_names) > 2 else [factor_names[0]]
    champion = champion or [factor_names[0]]
    shadow = run_shadow_comparison(
        panel=shadow_frame[list(factor_names)],
        label=shadow_frame["ret"],
        champion_features=champion,
        challenger_features=list(factor_names),
        spec=FrozenAblationSpec(
            train_end=str(train_end.date()),
            valid_end=str(valid_end.date()),
            oos_start=str(oos_start.date()),
            oos_end=str(oos_end.date()),
            seeds=(7, 11),
            cost_bps=25.0,
            top_k=min(int(spec.top_k), max(1, len(selected) // 2)),
            annualization_factor=annual_factor,
            label_horizon=1,
            embargo_days=1,
        ),
        model_config={"alpha": 0.1},
    )
    shadow["limitations"] = list(shadow.get("limitations") or []) + [
        "本地真实历史离线抽样结果，不代表实盘或线上前向表现",
    ]

    common = {
        "aum_levels": tuple(float(x) for x in spec.aum_levels),
        "max_participation": float(spec.max_participation),
        "top_k": int(spec.top_k),
        "max_position_weight": float(spec.max_position_weight),
        "max_industry_weight": float(spec.max_industry_weight),
        "rebalance_days": 1,
        "impact_coeff_bps": float(spec.impact_coeff_bps),
        "qlib_data_dir": spec.qlib_data_dir,
        "annualization_factor": annual_factor,
    }
    capacity = ap.run_capacity_curve(
        period_panel, benchmark_period, cost_bps=25.0, **common
    )
    portfolio_study = ap.run_implementable_study(
        period_panel,
        benchmark_period,
        cost_bps_scenarios=tuple(float(x) for x in spec.cost_bps_scenarios),
        **common,
    )
    gate_market = market_sel[["industry", "volume", "amount", "entry_gap"]].copy()
    pool_names = list(factor_names[:-1])
    candidate_name = factor_names[-1]
    marginal = ap.evaluate_portfolio_net_marginal(
        {name: daily[name] for name in pool_names},
        daily[candidate_name],
        daily["ret"],
        market_panel=gate_market,
        benchmark_returns=benchmark_period,
        pool_directions={name: directions[name] for name in pool_names},
        candidate_direction=directions[candidate_name],
        qlib_data_dir=spec.qlib_data_dir,
        horizon=int(spec.horizon),
        rebalance_days=int(spec.horizon),
        top_k=int(spec.top_k),
        max_position_weight=float(spec.max_position_weight),
        max_industry_weight=float(spec.max_industry_weight),
        cost_bps_scenarios=tuple(float(x) for x in spec.cost_bps_scenarios),
        min_factor_coverage=float(spec.min_coverage),
        min_return_coverage=float(spec.min_coverage),
        min_market_coverage=float(spec.min_coverage),
    )
    forward_report = _build_forward_monitor(
        daily,
        period_panel,
        period_base,
        market_sel,
        exec_sel,
        factor_names,
        rebalance_dates,
        spec,
    )

    composite_text = "|".join(
        f"{item['name']}:{item['direction']}:{item['expression']}" for item in entries
    )
    composite_fp = hashlib.sha1(composite_text.encode("utf-8")).hexdigest()[:16]
    manifest = collect_runtime_manifest(data_cutoff=spec.end_time)
    source_sig = qlib_source_signature(spec.qlib_data_dir, "main_board")
    universe_hash = hashlib.sha1("|".join(selected).encode("utf-8")).hexdigest()[:12]
    identity = build_experiment_identity(
        composite_fp,
        data_snapshot_id=str(manifest.get("data_snapshot_id") or ""),
        qlib_source_sig=str(source_sig or ""),
        panel_version=f"local_main_board_{len(selected)}",
        label_version=f"LABEL_{int(spec.horizon)}D",
        universe_version=f"main_board:{universe_hash}",
        searcher="offline_local_acceptance",
        trial_kind="offline_validation",
        engine="offline_local",
        window_start=spec.start_time,
        window_end=spec.end_time,
        horizon=int(spec.horizon),
    )
    registry = G.load_registry()
    fields_used = {"$open", "$close", "$volume", "$amount", "$circ_mv", "$sw_l1"}
    for item in entries:
        fields_used.update(re.findall(r"\$\w+", str(item.get("expression") or "")))
    data_fields = [registry[key] for key in sorted(fields_used) if key in registry]
    if not data_fields:
        raise ValueError("研究卡没有可用的数据字段规格")
    card = build_research_card(
        factor_name=spec.factor_name,
        identity=identity,
        mechanism_hypothesis=(
            "方向对齐的多因子组合在真实本地历史行情中仍具有可实施净收益增量；"
            "本次仅作离线验收，不作实盘收益假设"
        ),
        expected_direction=1,
        applicable_states=["normal", "high_uncertainty"],
        invalidation_states=["行业政策冲击", "样本外换手或冲击成本恶化"],
        data_fields=data_fields,
        ex_ante={
            "research_window": f"{spec.start_time}~{spec.end_time}",
            "factor_names": list(factor_names),
            "directions": dict(directions),
            "horizon": int(spec.horizon),
            "cost_model": "single_leg_round_trip_25bp",
            "selection_rule": selection["selection_rule"],
            "pre_registered": True,
        },
        ex_post={
            "evidence": "offline_local_real_history",
            "not_tuned_on_oos": True,
            "generated_at": datetime.now().isoformat(timespec="seconds"),
        },
        falsifiability=[
            "加入候选后组合净收益边际为负",
            "2023+ 新增数据方向兑现率持续低于 55%",
        ],
        exit_conditions=[
            "连续滚动窗口 ICIR 低于 0.20 且方向兑现显著恶化",
            "真实执行滑点、停牌递延或参与率约束持续超限",
        ],
        limitations=[
            "仅基于本地真实历史行情做离线回放，不启动实盘执行",
            "样本为确定性 hash 抽样的主板完整覆盖子集，不等同完整生产股票池",
            "执行按 T+1 开盘价模拟，未包含券商撮合、盘口深度与逐笔冲击",
            "2023+ 仅作 touched validation 监测，不自动降权或退役",
        ],
        created_at=datetime.now().date().isoformat(),
    )
    provenance = {
        "mode": "local_real_history",
        "evidence_status": "offline_local_real_history",
        "factor_set": _relative_path(spec.factor_set_path),
        "factor_names": list(factor_names),
        "directions": dict(directions),
        "factor_metadata": [
            {
                "name": item["name"],
                "direction": item["direction"],
                "direction_source": item["direction_source"],
                "family": item["family"],
                "expression": item["expression"],
            }
            for item in entries
        ],
        "qlib_data_dir": _relative_path(spec.qlib_data_dir),
        "warehouse_root": _relative_path(spec.warehouse_root),
        "start_time": spec.start_time,
        "end_time": spec.end_time,
        "horizon": int(spec.horizon),
        "data_snapshot_id": str(manifest.get("data_snapshot_id") or ""),
        "qlib_source_sig": str(source_sig or ""),
        "market_audit": panel.get("audit") or {},
        "sample": {
            **selection,
            "instruments": selected,
            "universe_hash": universe_hash,
        },
        "factor_feature_coverage": {
            name: float(np.isfinite(factor_frame[name].to_numpy(float)).mean())
            for name in factor_names
        },
        "cost_model_version": TransactionCostModel().version(),
        "data_quality": {
            "market_rows": int(len(market_sel)),
            "shadow_rows": int(len(shadow_frame)),
            "portfolio_rows": int(len(period_panel)),
            "forward_rows": int(forward_report.get("input_rows_used") or 0),
            "amount_unit": "CNY",
            "source_amount_unit": "thousand_CNY",
            "market_columns": list(market_sel.columns),
        },
        "limitations": list(card.to_dict().get("limitations") or []),
    }
    return {
        "shadow": shadow,
        "capacity": capacity,
        "portfolio_study": portfolio_study,
        "portfolio_net_marginal": marginal,
        "forward_monitor": forward_report,
        "research_card": card.to_dict(),
        "provenance": provenance,
    }


def run_local_offline_sections(spec: LocalOfflineSpec) -> dict:
    """公开入口：运行真实本地行情离线验收并返回报告各段。"""
    return _build_local_sections(spec)


def validate_offline_report(payload: Mapping[str, Any]) -> dict:
    """对离线报告做跨模块契约校验，区分系统完整性与因子是否通过门槛。"""
    checks: dict[str, dict] = {}
    blockers: list[str] = []

    def _add(name: str, passed: bool, detail: str) -> None:
        ok = bool(passed)
        checks[name] = {"passed": ok, "detail": str(detail)}
        if not ok:
            blockers.append(f"{name}: {detail}")

    shadow = payload.get("shadow") or {}
    _add(
        "shadow_reproducible",
        shadow.get("reproducible") is True and shadow.get("same_data") is True
        and shadow.get("same_model") is True and shadow.get("same_trading_rules") is True,
        "shadow 两臂需同数据/模型/交易规则且可复现",
    )
    _add(
        "shadow_no_auto_promote",
        shadow.get("auto_promote_allowed") is False
        and str(shadow.get("evidence_status") or "").startswith("offline_"),
        "shadow 只能输出离线证据，不得自动晋升",
    )
    capacity = payload.get("capacity") or {}
    rows = capacity.get("rows") or []
    _add(
        "capacity_offline_only",
        capacity.get("evidence_status") == "offline_scenario_only" and bool(rows),
        "容量曲线必须标记 offline_scenario_only 且至少包含一个资金情景",
    )
    required_cap_keys = {"aum", "net_return", "turnover", "participation_violations"}
    _add(
        "capacity_rows_complete",
        bool(rows) and all(required_cap_keys <= set(row) for row in rows),
        "每条容量情景需包含资金规模、净收益、换手与参与率违约",
    )
    forward = payload.get("forward_monitor") or {}
    _add(
        "forward_evidence_complete",
        forward.get("status") == "ok",
        f"前向监测状态={forward.get('status')!r}，需要完整可用证据",
    )
    _add(
        "forward_no_auto_retire",
        forward.get("auto_retire_allowed") is False,
        "前向监测不得自动退役",
    )
    card = payload.get("research_card") or {}
    try:
        validate_research_card(card)
        card_ok = True
        card_detail = "研究卡 schema 与实验身份校验通过"
    except Exception as exc:  # noqa: BLE001
        card_ok = False
        card_detail = f"研究卡非法: {exc}"
    _add("research_card_valid", card_ok, card_detail)
    _add(
        "factor_identity_consistent",
        bool(forward.get("factor_name"))
        and str(forward.get("factor_name")) == str(card.get("factor_name")),
        "前向监测与研究卡必须指向同一因子",
    )
    if "portfolio_study" in payload:
        study = payload.get("portfolio_study") or {}
        _add(
            "portfolio_study_offline_only",
            study.get("capacity_evidence_status") == "offline_scenario_only"
            and bool(study.get("long_only"))
            and (study.get("long_short_research") or {}).get("reported_separately") is True,
            "可实施多头、研究多空与容量情景必须分栏并标记离线",
        )
    if "portfolio_net_marginal" in payload:
        marginal = payload.get("portfolio_net_marginal") or {}
        _add(
            "portfolio_net_marginal_evaluated",
            marginal.get("evidence_status") == "offline_scenario_only"
            and isinstance(marginal.get("gate"), Mapping),
            "组合净边际必须产出结构化 gate 且标记离线证据",
        )
    if "provenance" in payload:
        prov = payload.get("provenance") or {}
        _add(
            "local_provenance_complete",
            prov.get("evidence_status") == "offline_local_real_history"
            and bool(prov.get("data_snapshot_id"))
            and bool(prov.get("qlib_source_sig"))
            and bool((prov.get("sample") or {}).get("selected_count")),
            "本地真实行情需记录数据快照、Qlib 签名与样本来源",
        )
    _add(
        "no_live_or_auto_action_claims",
        not any(
            bool((payload.get(section) or {}).get(key))
            for section in ("shadow", "capacity", "forward_monitor")
            for key in ("auto_promote_allowed", "auto_retire_allowed")
        ),
        "离线报告不得声明自动晋升或自动退役",
    )
    return {
        "schema_version": "offline_validation_checks_v1",
        "offline_ready": not blockers,
        "live_ready": False,
        "evidence_status": "offline_validation_only",
        "checks": checks,
        "blocking_issues": blockers,
    }
