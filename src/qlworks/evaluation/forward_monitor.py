"""前向监测：只消费新到来数据，输出降权/人工复核建议。

本模块不启动真实服务、不改候选池或注册表。2023+ touched validation 只作
顾问性降权依据，禁止作为自动或反复退役依据。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

from qlworks.evaluation import factor_stats as fs
from qlworks.pipeline_config import ADMISSION_CUTOFF_DATE


@dataclass(frozen=True)
class ForwardMonitorSpec:
    """前向监测的预注册阈值与窗口。"""

    factor_name: str
    expected_direction: int = 1
    training_end: str = "2022-12-31"
    rolling_window: int = 20
    min_new_periods: int = 10
    min_cross: int = 5
    downgrade_icir: float = 0.20
    direction_realization_min: float = 0.55
    turnover_max: float = 0.80
    slippage_bps_max: float = 30.0
    crowding_max: float = 0.70
    conditional_corr_max: float = 0.70
    touched_validation_start: str = ADMISSION_CUTOFF_DATE

    def __post_init__(self) -> None:
        """校验方向与阈值，避免无效监测口径。"""
        if not self.factor_name:
            raise ValueError("factor_name 不能为空")
        if int(self.expected_direction) not in (-1, 1):
            raise ValueError("expected_direction 必须为 +1 或 -1")
        if self.rolling_window < 3 or self.min_new_periods < 3:
            raise ValueError("滚动窗口与最少新增期数至少为 3")
        for name in (
            "downgrade_icir", "direction_realization_min", "turnover_max",
            "slippage_bps_max", "crowding_max", "conditional_corr_max",
        ):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} 必须为非负有限数")


@dataclass(frozen=True)
class ForwardMonitorData:
    """前向监测输入包；所有指标所需输入均显式提供。"""

    factor: pd.Series
    label: pd.Series
    returns: pd.Series
    holdings: pd.DataFrame
    executions: pd.DataFrame
    peer_factors: pd.DataFrame
    market_return: pd.Series


def _require_multiindex(
    obj: pd.Series | pd.DataFrame,
    name: str,
    *,
    require_instrument: bool = True,
) -> pd.Series | pd.DataFrame:
    """校验 MultiIndex 包含 datetime/instrument 并统一层级顺序。"""
    if obj is None or len(obj) == 0:
        raise ValueError(f"缺少前向监测输入: {name}")
    if not isinstance(obj.index, pd.MultiIndex):
        raise ValueError(f"{name} 索引必须为 MultiIndex")
    needed = {"datetime", "instrument"} if require_instrument else {"datetime"}
    if not needed <= set(obj.index.names):
        raise ValueError(f"{name} 索引缺少层级: {sorted(needed)}")
    out = obj.copy()
    if require_instrument and out.index.names[0] != "datetime":
        out = out.swaplevel()
    out = out.sort_index()
    return out


def _filter_after(obj, cutoff: pd.Timestamp):
    """按 datetime 层级严格保留 cutoff 之后的新数据。"""
    if obj is None or len(obj) == 0:
        return obj
    if isinstance(obj.index, pd.MultiIndex) and "datetime" in obj.index.names:
        dts = pd.to_datetime(obj.index.get_level_values("datetime"))
        return obj.loc[dts > cutoff]
    if isinstance(obj.index, pd.DatetimeIndex):
        return obj.loc[pd.to_datetime(obj.index) > cutoff]
    return obj


def _finite_count(values) -> int:
    """统计有限观测数，避免把全 NaN 当作零证据。"""
    if values is None:
        return 0
    arr = pd.to_numeric(pd.Series(values), errors="coerce").to_numpy(dtype=float)
    return int(np.isfinite(arr).sum())


def _turnover(holdings: pd.DataFrame) -> Optional[float]:
    """按连续快照权重计算单边换手均值：0.5 * Σ|w_t-w_{t-1}|。"""
    if holdings is None or len(holdings) == 0 or "weight" not in holdings.columns:
        return None
    weights = pd.to_numeric(holdings["weight"], errors="coerce").replace(
        [np.inf, -np.inf], np.nan
    )
    if not weights.notna().any():
        return None
    valid_dates = weights.notna().groupby(level="datetime").any()
    valid_index = valid_dates[valid_dates].index
    if len(valid_index) < 2:
        return None
    dt_level = weights.index.get_level_values("datetime")
    wide = weights.loc[dt_level.isin(valid_index)].unstack("instrument").fillna(0.0)
    if len(wide) < 2:
        return None
    return float(0.5 * wide.diff().iloc[1:].abs().sum(axis=1).mean())


def _slippage(executions: pd.DataFrame) -> Optional[float]:
    """按买卖方向把成交价相对到达价的偏差折算为正成本 bps。"""
    required = {"datetime", "arrival_price", "fill_price", "side"}
    missing = sorted(required - set(executions.columns))
    if missing:
        raise ValueError(f"executions 缺少列: {missing}")
    arrival = pd.to_numeric(executions["arrival_price"], errors="coerce").to_numpy(float)
    fill = pd.to_numeric(executions["fill_price"], errors="coerce").to_numpy(float)
    sides = executions["side"].astype(str).str.lower().to_numpy()
    signs = np.where(sides == "buy", 1.0, np.where(sides == "sell", -1.0, np.nan))
    if len(executions) == 0:
        return None
    if not np.isfinite(signs).all():
        raise ValueError("executions.side 仅支持 buy/sell")
    valid = np.isfinite(arrival) & np.isfinite(fill)
    if not valid.any():
        return None
    if not (valid.all() and (arrival > 0).all()):
        raise ValueError("executions 价格非法")
    return float(np.mean(signs * (fill / arrival - 1.0) * 10000.0))


def _holding_contribution(holdings: pd.DataFrame, returns: pd.Series) -> dict:
    """用上一快照权重乘下一期收益，计算持仓贡献（避免同日前视）。"""
    def _unavailable(reason: str) -> dict:
        return {
            "status": "unavailable",
            "reason": reason,
            "total": None,
            "top": [],
            "bottom": [],
        }

    if holdings is None or len(holdings) == 0 or "weight" not in holdings.columns:
        return _unavailable("holdings_empty")
    if returns is None or len(returns) == 0:
        return _unavailable("returns_empty")
    weights = pd.to_numeric(holdings["weight"], errors="coerce").replace(
        [np.inf, -np.inf], np.nan
    )
    rets = pd.to_numeric(returns, errors="coerce").replace(
        [np.inf, -np.inf], np.nan
    )
    if not weights.notna().any():
        return _unavailable("holdings_weight_no_finite_observations")
    if not rets.notna().any():
        return _unavailable("returns_no_finite_observations")
    dates = sorted(set(holdings.index.get_level_values("datetime")))
    parts = []
    for prev_dt, curr_dt in zip(dates[:-1], dates[1:]):
        try:
            prev_w = weights.xs(prev_dt, level="datetime")
            curr_r = rets.xs(curr_dt, level="datetime")
        except KeyError:
            continue
        names = prev_w.index.intersection(curr_r.index)
        if len(names) == 0:
            continue
        part = (prev_w.reindex(names) * curr_r.reindex(names)).replace(
            [np.inf, -np.inf], np.nan
        ).dropna()
        if len(part):
            parts.append(part)
    if not parts:
        return _unavailable("no_valid_holding_return_pairs")
    contrib = pd.concat(parts).groupby(level=0).sum()
    top = contrib.sort_values(ascending=False).head(5)
    bottom = contrib.sort_values(ascending=True).head(5)
    return {
        "status": "ok",
        "reason": "",
        "total": round(float(contrib.sum()), 8),
        "top": [
            {"instrument": str(k), "contribution": round(float(v), 8)}
            for k, v in top.items()
        ],
        "bottom": [
            {"instrument": str(k), "contribution": round(float(v), 8)}
            for k, v in bottom.items()
        ],
    }


def _corr(left: pd.Series, right: pd.Series) -> Optional[float]:
    """对齐后计算 Pearson 相关；样本不足或无方差返回 None。"""
    aligned = pd.concat({"a": left, "b": right}, axis=1).dropna()
    if len(aligned) < 4:
        return None
    if (
        float(aligned["a"].std(ddof=0)) <= 1e-12
        or float(aligned["b"].std(ddof=0)) <= 1e-12
    ):
        return None
    value = aligned["a"].corr(aligned["b"])
    return float(value) if np.isfinite(value) else None


def _crowding_and_conditional(
    factor: pd.Series,
    label: pd.Series,
    peers: pd.DataFrame,
    market_return: pd.Series,
    *,
    min_cross: int,
) -> tuple[Optional[float], dict]:
    """计算与同池 peer 的拥挤相关及高波动条件相关。

    缺失语义:
        无有效 peer IC 序列或重叠不足时 crowding/unconditional 返回 None，
        不得用 0 伪装成“低拥挤”；市场压力样本不足时条件相关返回 None。
    """
    factor_ic = fs.daily_ic_series(factor, label, min_cross=min_cross)
    market = pd.to_numeric(market_return, errors="coerce").dropna()
    market.index = pd.to_datetime(market.index)
    aligned_market = market.reindex(factor_ic.index).dropna()
    if aligned_market.empty:
        stress_dates: set = set()
    else:
        threshold = float(aligned_market.abs().quantile(0.75))
        stress_dates = set(aligned_market.index[aligned_market.abs() >= threshold])

    crowding_values: list[float] = []
    unconditional_values: list[float] = []
    stress_values: list[float] = []
    valid_peer_count = 0
    for col in peers.columns:
        peer_s = peers[col]
        peer_ic = fs.daily_ic_series(peer_s, label, min_cross=min_cross)
        corr = _corr(factor_ic, peer_ic)
        if corr is not None:
            crowding_values.append(abs(corr))
            unconditional_values.append(abs(corr))
            valid_peer_count += 1
        if stress_dates:
            stress_ic = factor_ic[factor_ic.index.isin(stress_dates)]
            peer_stress = peer_ic[peer_ic.index.isin(stress_dates)]
            stress_corr = _corr(stress_ic, peer_stress)
            if stress_corr is not None:
                stress_values.append(abs(stress_corr))
    crowding = float(np.mean(crowding_values)) if crowding_values else None
    unconditional = float(np.mean(unconditional_values)) if unconditional_values else None
    stress = float(np.mean(stress_values)) if stress_values else None
    if crowding is None:
        status = "unavailable"
        reason = "peer_ic_correlation_unavailable"
    elif stress is None:
        status = "partial"
        reason = (
            "market_return_overlap_insufficient"
            if len(aligned_market) < 4
            else "stress_conditional_corr_unavailable"
        )
    else:
        status = "ok"
        reason = ""
    return crowding, {
        "status": status,
        "reason": reason,
        "unconditional_corr": (
            round(unconditional, 8) if unconditional is not None else None
        ),
        "stress_conditional_corr": round(stress, 8) if stress is not None else None,
        "stress_days": int(len(stress_dates)),
        "valid_peer_count": int(valid_peer_count),
        "peer_count": int(len(peers.columns)),
    }


def run_forward_monitor(
    data: ForwardMonitorData,
    spec: ForwardMonitorSpec,
    *,
    last_processed_date: Optional[str],
) -> dict:
    """运行只基于新增数据的前向监测并输出顾问性建议。

    入参:
        data: 因子、标签、收益、持仓快照、成交、peer 因子与市场收益。
        spec: 预注册阈值与窗口。
        last_processed_date: 上次已处理日期；必填，用于严格截断已消费数据。
    出参:
        状态、新增数据行数、处理终点、滚动指标、建议与退役禁令标记。
    边界:
        1) 只处理 datetime > max(training_end, last_processed_date) 的数据；
        2) 新增数据不足 min_new_periods 时返回 insufficient_new_data；
        3) 2023+ touched validation 永不触发自动退役，且严重退化只给降权建议。
        4) peer IC 或市场压力样本缺失时返回 missing_evidence/partial_evidence，
           crowding/条件相关为 None，不得据此判定低拥挤或安全。
    异常:
        缺少任一指标输入、最后处理日期或非法成交数据时 fail-closed。
    """
    if not last_processed_date:
        raise ValueError("last_processed_date 必填，不能重复消费已处理窗口")
    if not isinstance(data, ForwardMonitorData):
        raise TypeError("data 必须为 ForwardMonitorData")

    factor_all = _require_multiindex(data.factor, "factor")
    label_all = _require_multiindex(data.label, "label")
    returns_all = _require_multiindex(data.returns, "returns")
    holdings_all = _require_multiindex(data.holdings, "holdings")
    if "weight" not in holdings_all.columns:
        raise ValueError("holdings 缺少 weight 列")
    if data.executions is None or len(data.executions) == 0:
        raise ValueError("缺少滑点监测所需的 executions")
    peers_all = _require_multiindex(data.peer_factors, "peer_factors（拥挤/条件相关）")
    if peers_all.shape[1] == 0:
        raise ValueError("缺少拥挤与条件相关所需的 peer_factors")
    market_all = data.market_return
    if market_all is None or len(market_all) == 0:
        raise ValueError("缺少条件相关所需 market_return")
    market_all = market_all.copy()
    market_all.index = pd.to_datetime(market_all.index)

    cutoff = max(pd.Timestamp(str(spec.training_end)[:10]),
                 pd.Timestamp(str(last_processed_date)[:10]))
    factor = _filter_after(factor_all, cutoff)
    label = _filter_after(label_all, cutoff)
    returns = _filter_after(returns_all, cutoff)
    holdings = _filter_after(holdings_all, cutoff)
    peers = _filter_after(peers_all, cutoff)
    market = market_all.loc[market_all.index > cutoff]
    executions = data.executions.copy()
    exec_dates = pd.to_datetime(executions["datetime"])
    executions = executions.loc[exec_dates > cutoff].copy()

    dates = pd.DatetimeIndex(
        factor.index.get_level_values("datetime")
    ).unique().sort_values() if len(factor) else pd.DatetimeIndex([])
    if len(factor) == 0:
        return {
            "schema_version": "forward_monitor_v1",
            "factor_name": spec.factor_name,
            "status": "insufficient_new_data",
            "input_rows_used": 0,
            "processed_through": str(last_processed_date)[:10],
            "validation_status": "insufficient_new_data",
            "suggested_action": "none",
            "retirement_suggestion": False,
            "retirement_block_reason": "新增数据不足，不形成任何处置建议",
            "auto_retire_allowed": False,
            "missing_evidence": ["new_data: no_rows_after_cutoff"],
            "metrics": None,
        }
    if len(dates) < spec.min_new_periods:
        return {
            "schema_version": "forward_monitor_v1",
            "factor_name": spec.factor_name,
            "status": "insufficient_data",
            "input_rows_used": int(len(factor)),
            "processed_through": pd.Timestamp(dates[-1]).date().isoformat(),
            "validation_status": "insufficient_data",
            "suggested_action": "freeze",
            "retirement_suggestion": False,
            "retirement_block_reason": "新增数据期数不足，冻结并人工复核，不输出正常持有建议",
            "auto_retire_allowed": False,
            "missing_evidence": [
                f"new_periods: {len(dates)} < min_new_periods {spec.min_new_periods}"
            ],
            "metrics": None,
        }

    daily_ic = fs.daily_ic_series(factor, label, min_cross=spec.min_cross)
    if len(daily_ic) < 3:
        reasons = []
        if _finite_count(factor) == 0:
            reasons.append("factor: no_finite_observations")
        if _finite_count(label) == 0:
            reasons.append("label: no_finite_observations")
        if not reasons:
            reasons.append(
                f"daily_ic: insufficient_valid_observations ({len(daily_ic)} < 3)"
            )
        return {
            "schema_version": "forward_monitor_v1",
            "factor_name": spec.factor_name,
            "status": "insufficient_data",
            "input_rows_used": int(len(factor)),
            "processed_through": pd.Timestamp(dates[-1]).date().isoformat(),
            "validation_status": "insufficient_data",
            "suggested_action": "freeze",
            "retirement_suggestion": False,
            "retirement_block_reason": "有效 IC 截面不足，冻结并人工复核，不输出正常持有建议",
            "auto_retire_allowed": False,
            "missing_evidence": reasons,
            "metrics": None,
        }

    window = min(int(spec.rolling_window), len(daily_ic))
    rolling_ic_s = daily_ic.rolling(window, min_periods=max(3, window // 2)).mean()
    rolling_std_s = daily_ic.rolling(window, min_periods=max(3, window // 2)).std(ddof=1)
    rolling_icir_s = rolling_ic_s / rolling_std_s.where(rolling_std_s > 1e-12)
    rolling_ic = (
        float(rolling_ic_s.dropna().iloc[-1])
        if rolling_ic_s.notna().any() else None
    )
    raw_icir = (
        float(rolling_icir_s.dropna().iloc[-1])
        if rolling_icir_s.notna().any() else None
    )
    aligned_icir = (
        float(spec.expected_direction) * raw_icir
        if raw_icir is not None else None
    )
    direction_realization = float(
        (float(spec.expected_direction) * daily_ic > 0.0).mean()
    )
    turnover = _turnover(holdings)
    slippage_error = ""
    if len(executions):
        try:
            slippage_bps = _slippage(executions)
        except ValueError as exc:
            slippage_bps = None
            slippage_error = str(exc)
    else:
        slippage_bps = None
    contribution = _holding_contribution(holdings, returns)
    crowding, conditional = _crowding_and_conditional(
        factor,
        label,
        peers,
        market,
        min_cross=spec.min_cross,
    )

    stress_corr = conditional.get("stress_conditional_corr")
    crowding_available = crowding is not None
    conditional_available = stress_corr is not None
    missing_evidence: list[str] = []
    core_missing: list[str] = []
    if rolling_ic is None:
        core_missing.append("rolling_ic: insufficient_rolling_observations")
    if aligned_icir is None:
        core_missing.append("rolling_icir: insufficient_or_zero_variance_ic")
    if _finite_count(holdings["weight"]) == 0:
        core_missing.append("holdings_weight: no_finite_observations")
    if turnover is None:
        core_missing.append("turnover: insufficient_valid_holding_snapshots")
    if _finite_count(returns) == 0:
        core_missing.append("returns: no_finite_observations")
    if contribution.get("status") != "ok":
        core_missing.append(
            f"holding_contribution: {contribution.get('reason') or 'unavailable'}"
        )
    if slippage_error:
        core_missing.append(f"slippage: {slippage_error}")
    elif len(executions) == 0:
        core_missing.append("slippage: no_new_executions")
    elif slippage_bps is None:
        core_missing.append("slippage: no_finite_execution_prices")
    missing_evidence.extend(core_missing)
    if not crowding_available:
        missing_evidence.append(
            f"crowding: {conditional.get('reason') or 'peer_ic_unavailable'}"
        )
    if not conditional_available:
        missing_evidence.append(
            f"conditional_correlation: "
            f"{conditional.get('reason') or 'stress_corr_unavailable'}"
        )
    flags = {
        "icir_below_threshold": (
            bool(aligned_icir < spec.downgrade_icir)
            if aligned_icir is not None else None
        ),
        "direction_realization_below_threshold": (
            direction_realization < spec.direction_realization_min
        ),
        "turnover_above_threshold": (
            bool(turnover > spec.turnover_max) if turnover is not None else None
        ),
        "slippage_above_threshold": (
            bool(slippage_bps > spec.slippage_bps_max)
            if slippage_bps is not None else None
        ),
        "crowding_above_threshold": (
            bool(crowding > spec.crowding_max) if crowding_available else None
        ),
        "conditional_corr_above_threshold": (
            bool(float(stress_corr) > spec.conditional_corr_max)
            if conditional_available else None
        ),
    }
    severe = bool(
        (aligned_icir is not None and aligned_icir <= 0.0)
        or direction_realization < 0.40
    )
    any_flag = any(value is True for value in flags.values())
    processed_through = pd.Timestamp(dates[-1]).date().isoformat()
    touched = bool(dates.max() >= pd.Timestamp(spec.touched_validation_start))
    validation_status = "touched_validation" if touched else "forward_only"

    if core_missing:
        suggested_action = "freeze"
        retirement_suggestion = False
        block_reason = (
            "核心持仓、收益、成交或滚动 IC 证据缺失，必须冻结并人工复核，"
            "不得把缺测解释为低拥挤、稳定或正常持有"
        )
        status = "error" if slippage_error else "insufficient_data"
    elif severe:
        if touched:
            suggested_action = "downweight"
            retirement_suggestion = False
            block_reason = (
                "2023+ touched validation 不得作为自动或反复退役依据；"
                "仅允许基于新增数据的顾问性降权建议"
            )
        else:
            suggested_action = "retire_recommendation"
            retirement_suggestion = True
            block_reason = "仅输出人工复核建议，不自动改生产池"
    elif any_flag:
        suggested_action = "downweight"
        retirement_suggestion = False
        block_reason = "未达到退役条件，仅建议降权并继续观察新增数据"
    elif missing_evidence:
        suggested_action = "review"
        retirement_suggestion = False
        block_reason = "拥挤/条件相关证据缺失，不判定低拥挤或安全，需补充新增数据复核"
    else:
        suggested_action = "hold"
        retirement_suggestion = False
        block_reason = "未触发降权或退役阈值"
    if not core_missing:
        if missing_evidence and not crowding_available:
            status = "missing_evidence"
        elif missing_evidence:
            status = "partial_evidence"
        else:
            status = "ok"

    return {
        "schema_version": "forward_monitor_v1",
        "factor_name": spec.factor_name,
        "status": status,
        "input_rows_used": int(len(factor)),
        "processed_through": processed_through,
        "validation_status": validation_status,
        "metrics": {
            "rolling_ic": round(rolling_ic, 8) if rolling_ic is not None else None,
            "rolling_icir": (
                round(aligned_icir, 8) if aligned_icir is not None else None
            ),
            "direction_realization": round(direction_realization, 8),
            "turnover": round(turnover, 8) if turnover is not None else None,
            "slippage_bps": round(slippage_bps, 6) if slippage_bps is not None else None,
            "holding_contribution": contribution,
            "crowding": round(crowding, 8) if crowding is not None else None,
            "conditional_correlation": conditional,
        },
        "missing_evidence": missing_evidence,
        "core_evidence_missing": core_missing,
        "crowding_assessment": "available" if crowding_available else "unavailable",
        "conditional_corr_assessment": (
            "available" if conditional_available else "unavailable"
        ),
        "health_flags": flags,
        "thresholds": {
            "downgrade_icir": float(spec.downgrade_icir),
            "direction_realization_min": float(spec.direction_realization_min),
            "turnover_max": float(spec.turnover_max),
            "slippage_bps_max": float(spec.slippage_bps_max),
            "crowding_max": float(spec.crowding_max),
            "conditional_corr_max": float(spec.conditional_corr_max),
        },
        "suggested_action": suggested_action,
        "retirement_suggestion": bool(retirement_suggestion),
        "retirement_block_reason": block_reason,
        "auto_retire_allowed": False,
        "evidence_status": "offline_forward_monitor_only",
    }
