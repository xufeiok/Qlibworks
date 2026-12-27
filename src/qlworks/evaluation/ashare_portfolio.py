"""A 股可实施多头组合与研究多空分层。

本模块复用统一交易成本模型、现有分层收益函数与 A 股权重约束，提供离线、
确定性的研究级组合模拟。它不做真实成交或生产回测声明，只输出可复核的
情景指标与未成交/递延明细。
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from qlworks.evaluation.group_analysis import (
    calc_ls_stats,
    long_short_returns,
    quantile_returns,
)
from qlworks.factors.filter_utils import (
    build_ashare_mask,
)
from qlworks.pipeline_config import (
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
    TransactionCostModel,
)


_REQUIRED_COLUMNS = (
    "score",
    "ret",
    "industry",
    "amount",
    "volume",
)

_SIGNAL_ALIGNED_EXECUTION_FIELDS = (
    "entry_gap",
    "entry_one_liner",
    "amount",
    "industry",
)

# 停牌持仓容忍上限：单日"无价持仓"（停牌缺跳空/缺 forward return）占持仓只数的比例。
# 低于该比例时按 A 股回测标准口径"停牌期间按前收盘估值、当日 0 收益"持有；
# 超过则视为系统性数据缺口，维持 fail-closed（不用零收益掩盖大面积缺数据）。
SUSPENDED_HOLD_MAX_RATIO = 0.2


def _unpriced_guard(held_mask, unpriced_mask) -> tuple[float, bool]:
    """判定"无价持仓"是否属可容忍的个别停牌，还是系统性数据缺口。

    容忍口径：无价持仓只数 ≤ max(1, SUSPENDED_HOLD_MAX_RATIO × 持仓只数)。
    单只持仓停牌（如持有 1 只且停牌）属于可容忍的个别事件；过半持仓同时无价
    则视为数据缺口，调用方应 fail-closed。

    入参：
        held_mask: 布尔数组，True 表示该标的当日有权重；
        unpriced_mask: 布尔数组，True 表示该标的当日无可用价格（缺跳空/缺收益）。
    出参：(无价持仓占持仓只数的比例, 是否在容忍范围内)；无持仓时比例为 0 且容忍。
    """
    held = int(np.count_nonzero(held_mask))
    if held <= 0:
        return 0.0, True
    bad = int(np.count_nonzero(unpriced_mask & held_mask))
    ratio = float(bad) / float(held)
    allowed = bad <= max(1, int(math.floor(SUSPENDED_HOLD_MAX_RATIO * held)))
    return ratio, allowed


def _normalise_panel(
    panel: pd.DataFrame,
    benchmark_returns: pd.Series,
    *,
    qlib_data_dir: Optional[Path | str] = None,
    shared_mask: Optional[pd.DataFrame] = None,
) -> tuple[pd.DataFrame, pd.Series, list[str]]:
    """校验并规范化组合输入，缺失必需列时 fail-closed。

    入参:
        panel: (datetime, instrument) MultiIndex 面板，必须含
            score/ret/industry/amount/volume。
        benchmark_returns: 与面板日期一致的基准收益序列。
        qlib_data_dir: 可选 qlib_data 根目录；提供时加载共享 ST/IPO/退市状态。
        shared_mask: 可选的预计算共享掩码；提供时校验索引覆盖并直接复用。
    出参:
        (规范化面板, 对齐基准, 排序后的股票列表)。
    边界:
        不传 qlib_data_dir 时不读取外部数据文件；资格与执行状态由面板显式列
        或量价字段推导，缺失必需列时拒绝运行。
    异常:
        面板为空、索引/必需列/基准缺失或基准未覆盖全部日期时抛出 ValueError。
    注意:
        共享掩码会覆盖 panel 中传入的 suspended/limit_up/limit_down，
        防止调用方与共享规则混用造成口径漂移。
    """
    if panel is None or panel.empty:
        raise ValueError("组合面板为空")
    if not isinstance(panel.index, pd.MultiIndex) or set(
        panel.index.names
    ) != {"datetime", "instrument"}:
        raise ValueError("组合面板索引必须为 (datetime, instrument) MultiIndex")
    missing = [col for col in _REQUIRED_COLUMNS if col not in panel.columns]
    if missing:
        raise ValueError(f"组合面板缺少必需列: {missing}")
    if benchmark_returns is None or len(benchmark_returns) == 0:
        raise ValueError("缺少基准收益序列，不能计算净超额")

    frame = panel.sort_index().copy()
    for col in ("score", "ret", "amount", "volume"):
        frame[col] = pd.to_numeric(frame[col], errors="coerce").astype(float)
    if shared_mask is None:
        execution_dates = (
            frame["execution_date"] if "execution_date" in frame.columns else None
        )
        shared_mask = build_ashare_mask(
            frame,
            data_dir=Path(qlib_data_dir) if qlib_data_dir is not None else None,
            execution_dates=execution_dates,
        )
    else:
        shared_mask = shared_mask.reindex(frame.index)
        required_mask = {
            "research_eligible", "suspended", "limit_up", "limit_down", "delisted",
        }
        missing_mask = sorted(required_mask - set(shared_mask.columns))
        if missing_mask:
            raise ValueError(f"预计算资格掩码缺少列: {missing_mask}")
        if shared_mask.isna().any().any():
            raise ValueError("预计算资格掩码未覆盖组合面板全部索引")
    for col in shared_mask.columns:
        frame[col] = shared_mask[col]
    frame["industry"] = frame["industry"].fillna("Unknown").astype(str)

    bench = pd.to_numeric(benchmark_returns, errors="coerce").astype(float)
    bench.index = pd.to_datetime(bench.index)
    bench = bench[~bench.index.duplicated(keep="last")].sort_index()
    dates = frame.index.get_level_values("datetime").unique()
    if bench.reindex(dates).isna().any():
        raise ValueError("基准收益未覆盖全部组合日期")
    instruments = sorted(frame.index.get_level_values("instrument").unique())
    return frame, bench, instruments


def _allocate_targets(
    desired: Sequence[str],
    fixed: Mapping[str, float],
    industry_of: Mapping[str, str],
    *,
    max_position_weight: float,
    max_industry_weight: float,
    target_gross: float = 1.0,
    max_new_positions: Optional[int] = None,
) -> tuple[dict[str, float], int]:
    """在固定持仓与行业/单票上限下分配目标权重。

    出参:
        (目标权重字典, 因约束未获得任何权重的期望持仓数)。
    """
    target = {k: float(v) for k, v in fixed.items() if float(v) > 1e-12}
    industry_used: dict[str, float] = {}
    for name, weight in target.items():
        ind = industry_of.get(name, "Unknown")
        industry_used[ind] = industry_used.get(ind, 0.0) + weight
    remaining = max(0.0, float(target_gross) - sum(target.values()))
    if max_new_positions is not None and max_new_positions <= 0:
        return target, 0
    adjustable: list[str] = []
    for name in desired:
        if name in target:
            continue
        ind = industry_of.get(name, "Unknown")
        cap = min(
            max_position_weight - target.get(name, 0.0),
            max_industry_weight - industry_used.get(ind, 0.0),
        )
        if cap <= 1e-12:
            continue
        adjustable.append(name)
        if max_new_positions is not None and len(adjustable) >= max_new_positions:
            break
    allocated: set[str] = set()
    while remaining > 1e-12 and adjustable:
        active = []
        for name in adjustable:
            ind = industry_of.get(name, "Unknown")
            cap = min(
                max_position_weight - target.get(name, 0.0),
                max_industry_weight - industry_used.get(ind, 0.0),
            )
            if cap > 1e-12:
                active.append(name)
        if not active:
            break
        share = remaining / len(active)
        progressed = 0.0
        for name in active:
            ind = industry_of.get(name, "Unknown")
            cap = min(
                max_position_weight - target.get(name, 0.0),
                max_industry_weight - industry_used.get(ind, 0.0),
            )
            add = max(0.0, min(share, cap, remaining))
            if add > 1e-12:
                target[name] = target.get(name, 0.0) + add
                industry_used[ind] = industry_used.get(ind, 0.0) + add
                remaining -= add
                progressed += add
                allocated.add(name)
        if progressed <= 1e-12:
            break
    unallocated = sum(
        1 for name in adjustable if name not in allocated and target.get(name, 0.0) <= 1e-12
    )
    return target, int(unallocated)


def simulate_long_only(
    panel: pd.DataFrame,
    benchmark_returns: pd.Series,
    *,
    top_k: int = PORTFOLIO_GATE_TOP_K,
    max_position_weight: float = PORTFOLIO_GATE_MAX_POSITION_WEIGHT,
    max_industry_weight: float = PORTFOLIO_GATE_MAX_INDUSTRY_WEIGHT,
    rebalance_days: int = 5,
    cost_model: Optional[TransactionCostModel] = None,
    cost_bps: float = 25.0,
    aum: Optional[float] = None,
    max_participation: Optional[float] = None,
    impact_coeff_bps: float = 0.0,
    qlib_data_dir: Optional[Path | str] = None,
    annualization_factor: float = 252.0,
    include_period_details: bool = False,
    precomputed_mask: Optional[pd.DataFrame] = None,
    require_entry_gap: bool = False,
) -> dict:
    """模拟受 A 股约束的可实施多头组合。

    入参:
        panel: 含 score/ret/industry/amount/volume 及可选 suspended/limit_up/
            limit_down/change_pct/entry_gap/entry_one_liner/is_st/listed_days/
            delisted 的面板；资格/执行列视为该信号对应 T+1 开盘执行状态。
        benchmark_returns: 与组合日期一致的基准收益 Series。
        top_k/max_position_weight/max_industry_weight: 选股数与权重硬约束。
        rebalance_days: 调仓间隔交易日数；首日建仓。
        cost_model/cost_bps: 统一成本模型；默认按往返成本 bps 构造买卖对称模型。
        aum/max_participation/impact_coeff_bps: 资金规模、参与率上限和平方根冲击系数。
        qlib_data_dir: 可选 qlib_data 根目录；提供时复用共享 ST/IPO/退市资格掩码，
            省略时不读取真实数据文件。
        annualization_factor: 期数年化因子；日频默认 252，持有期面板传
            252 / 持有交易日数。
        include_period_details: 是否在结果中返回逐期成交/成本明细。
        precomputed_mask: 可选的预计算共享资格/执行掩码；多臂评估只计算一次。
        require_entry_gap: 是否强制 T+1 entry_gap 列存在；组合准入生产路径必须开启。
    出参:
        可 JSON 序列化的多头组合指标、递延日数、未成交/违约统计与最终持仓。
    边界:
        - 停牌或跌停时不得卖出，原持仓递延；停牌或涨停时不得新增买入。
        - 约束按每次调仓后的实际可成交权重计算，避免把目标权重当成已成交。
        - 资金参与率超限时按比例缩量，并计入未成交与约束违约。
        - score_t 为 T 日收盘后已知信号；ret_t 须对齐 LABEL_EXPR 的
          T+1 开盘买入至 T+h 收盘收益。执行列由 evaluate_portfolio_net_marginal
          对齐到 T+1 交易日，成本按实际成交权重在 T+1 开盘计提；ret_t 为 NaN
          的标的不得买入，已持有且无法退出时 fail-closed。
        - 既有持仓先按 entry_gap 计入 T close -> T+1 open 隔夜收益，再在开盘
          调仓；既有持仓缺少 entry_gap 时 fail-closed。
    异常:
        缺少面板列、基准或非法参数时抛出 ValueError。
    注意:
        unfilled_orders 按不同标的去重计数；deferred_holding_days 按递延持仓
        逐日累计，二者不可混同为同一指标。
        净超额 = 多头净收益序列累计 - 基准累计；该结果是离线情景，不构成实盘结论。
    """
    if top_k <= 0 or rebalance_days <= 0:
        raise ValueError("top_k 与 rebalance_days 必须为正整数")
    if not (0.0 < max_position_weight <= 1.0):
        raise ValueError("max_position_weight 必须在 (0, 1] 内")
    if not (0.0 < max_industry_weight <= 1.0):
        raise ValueError("max_industry_weight 必须在 (0, 1] 内")
    if aum is not None and aum < 0.0:
        raise ValueError("aum 不得为负")
    if max_participation is not None and not (0.0 < max_participation <= 1.0):
        raise ValueError("max_participation 必须在 (0, 1] 内")
    if not math.isfinite(float(annualization_factor)) or annualization_factor <= 0.0:
        raise ValueError("annualization_factor 必须为正有限数")

    model = (
        cost_model
        if cost_model is not None
        else TransactionCostModel.from_round_trip_cost_bps(float(cost_bps))
    )
    frame, bench, instruments = _normalise_panel(
        panel,
        benchmark_returns,
        qlib_data_dir=qlib_data_dir,
        shared_mask=precomputed_mask,
    )
    dates = list(frame.index.get_level_values("datetime").unique().sort_values())
    all_inst = list(instruments)
    eligibility_summary = {
        "masked_rows": int((~frame["research_eligible"]).sum()),
        "st_masked": int(frame["is_st"].sum()),
        "ipo_masked": int(frame["ipo_too_new"].sum()),
        "delisted_masked": int(frame["delisted"].sum()),
        "limit_up_rows": int(frame["limit_up"].sum()),
        "limit_down_rows": int(frame["limit_down"].sum()),
    }
    weights = pd.Series(0.0, index=all_inst, dtype=float)
    rows: list[dict] = []
    deferred_holding_days = 0
    unfilled_orders = 0
    participation_violations = 0
    weight_violations = 0
    industry_violations = 0
    max_single_weight = 0.0
    max_industry_weight_seen = 0.0
    max_participation_seen = 0.0
    deferred_sell_names: set[str] = set()
    # 退市/摘牌导致"当日面板无该标的行"的强制清仓审计计数：
    # 这类标的按最后可得收盘价清仓（0 跳空、0 当日收益），不再中断整段模拟。
    forced_liquidation_names: set[str] = set()
    forced_liquidation_days = 0
    # 停牌持仓的审计计数：A 股回测标准口径为"停牌期间按前收盘估值、当日 0 收益、
    # 不可交易"，故缺跳空/缺 forward return 的停牌持仓按 0 收益持有并记账；
    # 但若单日无价持仓占持仓数超过 SUSPENDED_HOLD_MAX_RATIO，视为系统性数据缺口，
    # 仍 fail-closed，避免用零收益把大面积数据缺失伪装成正常行情。
    suspended_hold_days = 0
    suspended_hold_names: set[str] = set()
    max_unpriced_holding_ratio = 0.0

    for di, dt in enumerate(dates):
        day = frame.xs(dt, level="datetime").reindex(all_inst)
        returns = day["ret"].to_numpy(dtype=float)
        # 行缺失判定必须在任何 fillna 之前：suspended 列 NaN == 面板当日无该标的
        has_row = (
            day["suspended"].notna().to_numpy(dtype=bool)
            if "suspended" in day.columns
            else np.ones(len(all_inst), dtype=bool)
        )
        gap_ret = 0.0
        gap_series = None
        # 退市/摘牌：既有持仓在当日面板已无行情行 → 按最后可得收盘价强制清仓
        # （开盘=前收、当日 0 收益、权重归零并记审计计数）。此判定不依赖 entry_gap 列。
        prev_vec = weights.to_numpy(dtype=float)
        prev_held = prev_vec > 1e-12
        delisted_held = prev_held & ~has_row
        if delisted_held.any():
            exited = [str(n) for n, bad in zip(all_inst, delisted_held) if bad]
            for _name in exited:
                weights[_name] = 0.0
            forced_liquidation_names.update(exited)
            forced_liquidation_days += 1
            prev_vec = weights.to_numpy(dtype=float)
            prev_held = prev_vec > 1e-12
        # 停牌标记（缺列时视为"全部可交易"，保持旧口径）。
        # 口径：任何非 False 值（含 NaN/True）都按停牌处理，避免对 object 列 fillna 的降级告警。
        day_suspended = (
            (day["suspended"] != False).to_numpy(dtype=bool)  # noqa: E712
            if "suspended" in day.columns
            else np.zeros(len(all_inst), dtype=bool)
        )
        if "entry_gap" in day.columns:
            gap_series = pd.to_numeric(day["entry_gap"], errors="coerce")
            gap_values = gap_series.to_numpy(dtype=float)
            missing_gap = prev_held & ~np.isfinite(gap_values)
            if missing_gap.any():
                # 停牌持仓：T+1 无成交、按前收盘估值 → 跳空记 0 并计入审计计数。
                susp_mask = missing_gap & has_row & day_suspended
                _ratio, _allowed = _unpriced_guard(prev_held, susp_mask)
                max_unpriced_holding_ratio = max(max_unpriced_holding_ratio, _ratio)
                if not _allowed:
                    bad_names = [
                        str(name) for name, bad in zip(all_inst, susp_mask) if bad
                    ]
                    raise ValueError(
                        "停牌持仓占比超过阈值("
                        f"{_ratio:.1%}>{SUSPENDED_HOLD_MAX_RATIO:.0%})，"
                        "疑似系统性数据缺口: " + ", ".join(bad_names[:5])
                    )
                if susp_mask.any():
                    gap_values = np.where(susp_mask, 0.0, gap_values)
                    suspended_hold_days += int(susp_mask.sum())
                    suspended_hold_names.update(
                        str(name) for name, bad in zip(all_inst, susp_mask) if bad
                    )
                # 有行、可交易却缺 T+1 开盘跳空 → 属数据缺口，维持 fail-closed。
                bad_mask = missing_gap & ~susp_mask
                if bad_mask.any():
                    bad_names = [
                        str(name) for name, bad in zip(all_inst, bad_mask) if bad
                    ]
                    raise ValueError(
                        "既有持仓缺少 T+1 开盘跳空，无法计算隔夜收益: "
                        + ", ".join(bad_names[:5])
                    )
            gap_vec = np.where(prev_held, gap_values, 0.0)
            gap_ret = float(np.dot(prev_vec, gap_vec)) if len(prev_vec) else 0.0
            if abs(1.0 + gap_ret) > 1e-12 and weights.sum() > 0.0:
                weights = (
                    weights * (1.0 + pd.Series(gap_vec, index=all_inst))
                    / (1.0 + gap_ret)
                )
        elif require_entry_gap:
            raise ValueError(
                "T+1 执行面板缺少 entry_gap，无法计算隔夜收益与开盘校验"
            )
        cost_rate = 0.0
        buy_weight = 0.0
        sell_weight = 0.0
        impact_cost = 0.0
        day_unfilled_names: set[str] = set()
        day_violations = 0
        if di % rebalance_days == 0:
            scores = day["score"].astype(float)
            suspended = day["suspended"].fillna(True).astype(bool)
            limit_up = day["limit_up"].fillna(False).astype(bool)
            limit_down = day["limit_down"].fillna(False).astype(bool)
            eligible = day["research_eligible"].fillna(False).astype(bool)
            delisted = day["delisted"].fillna(False).astype(bool)
            amount = day["amount"].fillna(0.0).astype(float)
            industry = day["industry"].fillna("Unknown").astype(str).to_dict()
            ret_available = pd.Series(
                np.isfinite(returns), index=scores.index, dtype=bool
            )
            valid_scores = (
                scores.where(eligible & ret_available)
                .dropna()
                .sort_values(ascending=False, kind="stable")
            )
            ranked = valid_scores.index.tolist()
            desired = ranked[: int(top_k)]
            desired_set = set(desired)

            fixed: dict[str, float] = {}
            new_deferred_sell: set[str] = set()
            for name, w in weights.items():
                if w <= 1e-12:
                    continue
                if bool(suspended.get(name, True)) or bool(delisted.get(name, False)):
                    fixed[name] = float(w)
                    if name not in desired_set:
                        new_deferred_sell.add(name)
                    continue
                if bool(limit_down.get(name, False)):
                    fixed[name] = float(w)
                    if name not in desired_set:
                        new_deferred_sell.add(name)
                    continue
                if name in desired_set and bool(limit_up.get(name, False)):
                    fixed[name] = float(w)
                    continue

            buyable_desired = [
                name for name in ranked
                if name not in fixed
                and not bool(suspended.get(name, True))
                and not bool(limit_up.get(name, False))
                and np.isfinite(scores.get(name, np.nan))
                and np.isfinite(float(day["ret"].get(name, np.nan)))
                and (
                    gap_series is None
                    or bool(np.isfinite(float(gap_series.get(name, np.nan))))
                )
            ]
            max_new_positions = max(int(top_k) - len(fixed), 0)
            target, _ = _allocate_targets(
                buyable_desired,
                fixed,
                industry,
                max_position_weight=float(max_position_weight),
                max_industry_weight=float(max_industry_weight),
                max_new_positions=max_new_positions,
            )
            # 未成交订单按“期望持仓中未获得权重的不同标的”去重；
            # 固定递延持仓已在 fixed 中，不重复计作未成交买单。
            day_unfilled_names = {
                name for name in desired
                if name not in fixed
                and target.get(name, 0.0) <= 1e-12
                and float(weights.get(name, 0.0)) <= 1e-12
            }

            current = weights.to_dict()
            executed_target = {name: float(current.get(name, 0.0)) for name in all_inst}
            exec_buy = 0.0
            exec_sell = 0.0
            for name in all_inst:
                old_w = float(current.get(name, 0.0))
                new_w = float(target.get(name, 0.0))
                delta = new_w - old_w
                if abs(delta) <= 1e-12:
                    executed_target[name] = new_w
                    continue
                adv = float(amount.get(name, 0.0))
                participation = 0.0
                fill_fraction = 1.0
                if aum is not None and max_participation is not None:
                    if not np.isfinite(adv) or adv <= 0.0:
                        fill_fraction = 0.0
                        participation = float("inf")
                    else:
                        participation = abs(delta) * float(aum) / adv
                        if participation > float(max_participation):
                            fill_fraction = float(max_participation) / participation
                            participation_violations += 1
                        max_participation_seen = max(max_participation_seen, participation)
                executed_delta = delta * fill_fraction
                executed_target[name] = old_w + executed_delta
                if executed_delta > 0.0:
                    exec_buy += executed_delta
                elif executed_delta < 0.0:
                    exec_sell += -executed_delta
                if fill_fraction < 1.0 - 1e-12:
                    day_unfilled_names.add(name)
                if fill_fraction > 0.0 and impact_coeff_bps > 0.0 and np.isfinite(participation):
                    impact_bps = float(impact_coeff_bps) * math.sqrt(max(participation, 0.0))
                    impact_cost += abs(executed_delta) * impact_bps / 10000.0
            cost_rate = model.long_only_cost_rate(exec_buy, exec_sell) + impact_cost
            buy_weight, sell_weight = exec_buy, exec_sell
            weights = pd.Series(executed_target, index=all_inst, dtype=float)
            weights = weights.where(weights.abs() > 1e-12, 0.0)
            current_max_weight = float(weights.max()) if len(weights) else 0.0
            if current_max_weight > max_position_weight + 1e-9:
                weight_violations += 1
                day_violations += 1
            max_single_weight = max(max_single_weight, current_max_weight)
            ind_totals: dict[str, float] = {}
            for name, w in weights.items():
                if w > 1e-12:
                    ind = industry.get(name, "Unknown")
                    ind_totals[ind] = ind_totals.get(ind, 0.0) + float(w)
            day_ind_max = max(ind_totals.values(), default=0.0)
            if day_ind_max > max_industry_weight + 1e-9:
                industry_violations += 1
                day_violations += 1
            max_industry_weight_seen = max(max_industry_weight_seen, day_ind_max)
            deferred_sell_names = new_deferred_sell

        # 既有持仓先经历 T close -> T+1 open 隔夜跳空，再在开盘调仓；
        # ret_t 从 T+1 open 起算，避免把调仓标的的开盘收益重复计入。
        deferred_holding_days += sum(
            1 for name in deferred_sell_names
            if float(weights.get(name, 0.0)) > 1e-12
        )
        unfilled_orders += len(day_unfilled_names)
        w_vec = weights.to_numpy(dtype=float)
        held_mask = w_vec > 1e-12
        missing_held = held_mask & ~np.isfinite(returns)
        if missing_held.any():
            # 停牌持仓：当日无成交/无收盘价 → 按前收盘估值，收益记 0 并计入审计计数；
            # 但占比超过阈值视为系统性数据缺口，仍 fail-closed。
            susp_mask = missing_held & day_suspended
            _ratio, _allowed = _unpriced_guard(held_mask, missing_held)
            max_unpriced_holding_ratio = max(max_unpriced_holding_ratio, _ratio)
            if not _allowed:
                bad_names = [
                    str(name) for name, bad in zip(all_inst, missing_held) if bad
                ]
                raise ValueError(
                    "持仓缺少 forward return 占比超过阈值("
                    f"{_ratio:.1%}>{SUSPENDED_HOLD_MAX_RATIO:.0%})，"
                    "疑似系统性数据缺口: " + ", ".join(bad_names[:5])
                )
            if susp_mask.any():
                suspended_hold_days += int(susp_mask.sum())
                suspended_hold_names.update(
                    str(name) for name, bad in zip(all_inst, susp_mask) if bad
                )
            # 有行、可交易却缺 forward return → 属数据缺口，维持 fail-closed。
            bad_mask = missing_held & ~susp_mask
            bad_names = [
                str(name) for name, bad in zip(all_inst, bad_mask) if bad
            ]
            if bad_names:
                raise ValueError(
                    "持仓缺少 forward return，无法按 LABEL_EXPR 计收益: "
                    + ", ".join(bad_names[:5])
                )
        safe_returns = np.where(held_mask, returns, 0.0)
        safe_returns = np.where(np.isfinite(safe_returns), safe_returns, 0.0)
        post_open_ret = float(np.dot(w_vec, safe_returns)) if len(w_vec) else 0.0
        gross_ret = (1.0 + gap_ret) * (1.0 + post_open_ret) - 1.0
        net_ret = gross_ret - cost_rate
        if abs(1.0 + post_open_ret) > 1e-12 and weights.sum() > 0.0:
            weights = (
                weights * (1.0 + pd.Series(safe_returns, index=all_inst))
                / (1.0 + post_open_ret)
            )
        bench_ret = float(bench.loc[dt])
        rows.append({
            "datetime": dt,
            "gross_return": gross_ret,
            "overnight_gap_return": gap_ret,
            "post_open_return": post_open_ret,
            "benchmark_return": bench_ret,
            "net_return": net_ret,
            "cost": cost_rate,
            "impact_cost": impact_cost,
            "buy_weight": buy_weight,
            "sell_weight": sell_weight,
            "turnover": 0.5 * (buy_weight + sell_weight),
            "gross_exposure": float(weights.sum()),
            "holdings_count": int((weights > 1e-12).sum()),
            "deferred_holdings": sum(
                1 for name in deferred_sell_names
                if float(weights.get(name, 0.0)) > 1e-12
            ),
            "unfilled_orders": len(day_unfilled_names),
            "unpriced_holdings": int(missing_held.sum()),
            "constraint_violations": day_violations,
        })

    daily = pd.DataFrame(rows).set_index("datetime")
    net = daily["net_return"]
    bench_series = daily["benchmark_return"]
    net_nav = (1.0 + net).cumprod()
    bench_nav = (1.0 + bench_series).cumprod()
    net_cum = float(net_nav.iloc[-1] - 1.0)
    bench_cum = float(bench_nav.iloc[-1] - 1.0)
    excess_daily = net - bench_series
    sharpe = (
        float(net.mean() / net.std(ddof=1) * math.sqrt(float(annualization_factor)))
        if len(net) > 1 and float(net.std(ddof=1)) > 1e-12 else 0.0
    )
    running_max = net_nav.cummax()
    drawdown = net_nav / running_max - 1.0
    final_holdings = sorted(
        weights[weights > 1e-9].index.tolist(),
        key=lambda name: (-float(weights.loc[name]), name),
    )
    return {
        "net_return": net_cum,
        "benchmark_return": bench_cum,
        "net_excess_return": net_cum - bench_cum,
        "annualized_net_return": (
            float(net.mean() * float(annualization_factor)) if len(net) else 0.0
        ),
        "annualized_net_excess": (
            float(excess_daily.mean() * float(annualization_factor)) if len(net) else 0.0
        ),
        "net_sharpe": sharpe,
        "max_drawdown": float(drawdown.min()) if len(drawdown) else 0.0,
        "turnover": float(daily["turnover"].mean()) if len(daily) else 0.0,
        "total_cost_rate": float(daily["cost"].sum()),
        "cost_bps": float(model.round_trip_per_leg_bps),
        "signal_timing": "T_close",
        "execution_timing": "T+1_open",
        "cost_timing": "T+1_open",
        "return_alignment": "LABEL_EXPR",
        "max_single_weight": float(max_single_weight),
        "max_industry_weight": float(max_industry_weight_seen),
        "weight_violations": int(weight_violations),
        "industry_violations": int(industry_violations),
        "deferred_holding_days": int(deferred_holding_days),
        "unfilled_orders": int(unfilled_orders),
        "forced_liquidation_days": int(forced_liquidation_days),
        "forced_liquidation_names_sample": sorted(forced_liquidation_names)[:5],
        "suspended_hold_days": int(suspended_hold_days),
        "suspended_hold_names_sample": sorted(suspended_hold_names)[:5],
        "max_unpriced_holding_ratio": float(max_unpriced_holding_ratio),
        "participation_violations": int(participation_violations),
        "eligibility_summary": eligibility_summary,
        "max_participation": (
            None if not np.isfinite(max_participation_seen) else float(max_participation_seen)
        ),
        "final_holdings": final_holdings,
        "equity_curve": [
            {
                "datetime": str(idx.date()),
                "net_nav": float(val),
                "benchmark_nav": float(bench_nav.loc[idx]),
            }
            for idx, val in net_nav.items()
        ],
        "periods": (
            [
                {
                    "datetime": str(pd.Timestamp(row["datetime"]).date()),
                    "gross_return": float(row["gross_return"]),
                    "overnight_gap_return": float(row["overnight_gap_return"]),
                    "post_open_return": float(row["post_open_return"]),
                    "benchmark_return": float(row["benchmark_return"]),
                    "net_return": float(row["net_return"]),
                    "cost": float(row["cost"]),
                    "impact_cost": float(row["impact_cost"]),
                    "buy_weight": float(row["buy_weight"]),
                    "sell_weight": float(row["sell_weight"]),
                    "turnover": float(row["turnover"]),
                    "gross_exposure": float(row["gross_exposure"]),
                    "holdings_count": int(row["holdings_count"]),
                    "deferred_holdings": int(row["deferred_holdings"]),
                    "unfilled_orders": int(row["unfilled_orders"]),
                    "constraint_violations": int(row["constraint_violations"]),
                }
                for row in rows
            ]
            if include_period_details else []
        ),
        "evidence_status": "offline_scenario_only",
    }


def evaluate_topk_portfolio(
    predictions: pd.Series,
    period_returns: pd.Series,
    *,
    top_k: int,
    cost_model: TransactionCostModel,
    annualization_factor: float = 252.0,
) -> dict:
    """按可选等权 Top-K 多头组合计算池模型消融指标。

    入参:
        predictions: MultiIndex(datetime,instrument) 的预测分数。
        period_returns: 对齐的持有期收益标签。
        top_k: 每期持仓数。
        cost_model: 统一成本模型。
        annualization_factor: 期数年化因子（日频 252，5 日标签 252/5）。
    出参:
        含累计净收益、Sharpe、回撤、换手与比率的字典。
    边界:
        每期先沿用上期持仓，再按最新分数换仓；缺失收益按 NaN 剔除，不虚构成交。
    异常:
        输入为空或 top_k<=0 时抛出 ValueError。
    注意:
        OOS RankIC 由调用方独立计算；本函数只负责冻结交易规则下的净值结果。
    """
    if top_k <= 0:
        raise ValueError("top_k 必须为正整数")
    frame = pd.concat(
        {"pred": predictions, "ret": period_returns}, axis=1
    ).replace([np.inf, -np.inf], np.nan).dropna()
    if frame.empty:
        raise ValueError("组合预测或收益为空")
    if not isinstance(frame.index, pd.MultiIndex) or "datetime" not in frame.index.names:
        raise ValueError("预测与收益索引必须包含 datetime 层级")

    prev: set[str] = set()
    rows = []
    for dt, group in frame.groupby(level="datetime", sort=True):
        day = group.droplevel("datetime")
        day = day[~day.index.duplicated(keep="last")]
        selected = day.sort_values("pred", ascending=False, kind="stable").head(top_k)
        if selected.empty:
            continue
        current = set(selected.index.astype(str))
        gross = float(selected["ret"].mean())
        denom = max(len(prev), len(current), 1)
        buys = len(current - prev) / denom if prev else 1.0
        sells = len(prev - current) / denom if prev else 0.0
        cost = cost_model.long_only_cost_rate(buys, sells)
        rows.append({
            "datetime": dt,
            "net_return": gross - cost,
            "turnover": 0.5 * (buys + sells),
            "cost": cost,
        })
        prev = current
    if not rows:
        raise ValueError("无可评估的 OOS 组合期")
    daily = pd.DataFrame(rows).set_index("datetime")
    rets = daily["net_return"]
    nav = (1.0 + rets).cumprod()
    running_max = nav.cummax()
    dd = nav / running_max - 1.0
    std = float(rets.std(ddof=1)) if len(rets) > 1 else 0.0
    sharpe = (
        float(rets.mean() / std * math.sqrt(float(annualization_factor)))
        if std > 1e-12 else 0.0
    )
    return {
        "net_return_cumulative": float(nav.iloc[-1] - 1.0),
        "net_return_mean": float(rets.mean()),
        "net_sharpe": sharpe,
        "max_drawdown": float(dd.min()) if len(dd) else 0.0,
        "turnover": float(daily["turnover"].mean()),
        "total_cost_rate": float(daily["cost"].sum()),
    }


def _normalise_portfolio_series(
    series: Optional[pd.Series],
    *,
    name: str,
) -> Optional[pd.Series]:
    """把因子或收益序列规范为 (datetime, instrument) MultiIndex。

    入参:
        series: 因子值或收益序列，索引须包含 datetime/instrument 层级。
        name: 仅用于调用方错误定位的序列名称。
    出参:
        规范化后的浮点 Series；结构非法或为空时返回 None。
    边界:
        股票代码统一小写，重复索引保留最后一条；不修改调用方原对象。
    异常:
        不抛出；非法索引、时间转换失败或空序列均按缺失处理。
    注意:
        该函数只规范索引和数值类型，不做任何填充或未来信息对齐。
    """
    if series is None or getattr(series, "empty", True):
        return None
    if not isinstance(series.index, pd.MultiIndex):
        return None
    names = list(series.index.names)
    if "datetime" not in names or "instrument" not in names:
        return None
    try:
        out = pd.to_numeric(series, errors="coerce").astype(float)
        inst_pos = out.index.names.index("instrument")
        dt_pos = out.index.names.index("datetime")
        inst_levels = [str(value).strip().lower() for value in out.index.levels[inst_pos]]
        out.index = out.index.set_levels(inst_levels, level=inst_pos)
        out.index = out.index.set_levels(
            pd.to_datetime(out.index.levels[dt_pos]), level=dt_pos
        )
        out = out.reorder_levels(["datetime", "instrument"]).sort_index()
    except Exception:
        return None
    if out.index.has_duplicates:
        out = out[~out.index.duplicated(keep="last")]
    out = out.replace([np.inf, -np.inf], np.nan)
    if out.empty:
        return None
    return out


def _normalise_market_panel(panel: Optional[pd.DataFrame]) -> Optional[pd.DataFrame]:
    """规范化市场上下文面板索引，不改变字段内容。

    入参:
        panel: 含 datetime/instrument 层级及 industry/volume 等字段的面板。
    出参:
        (datetime, instrument) 排序副本；非法或空面板返回 None。
    边界:
        不读取外部数据，不填充缺失字段；缺失字段由调用方 fail-closed 判定。
    异常:
        不抛出；索引转换失败时返回 None。
    注意:
        面板列原样保留，避免同名字段被隐式覆盖。
    """
    if panel is None or getattr(panel, "empty", True):
        return None
    if not isinstance(panel.index, pd.MultiIndex):
        return None
    names = list(panel.index.names)
    if "datetime" not in names or "instrument" not in names:
        return None
    try:
        out = panel.copy()
        inst_pos = out.index.names.index("instrument")
        dt_pos = out.index.names.index("datetime")
        inst_levels = [str(value).strip().lower() for value in out.index.levels[inst_pos]]
        out.index = out.index.set_levels(inst_levels, level=inst_pos)
        out.index = out.index.set_levels(
            pd.to_datetime(out.index.levels[dt_pos]), level=dt_pos
        )
        out = out.reorder_levels(["datetime", "instrument"]).sort_index()
    except Exception:
        return None
    if out.index.has_duplicates:
        out = out[~out.index.duplicated(keep="last")]
    return out if not out.empty else None


def _execution_aligned_market(
    market: Optional[pd.DataFrame],
    index: Optional[pd.MultiIndex],
) -> Optional[pd.DataFrame]:
    """把 T 日信号对应的市场状态对齐到 T+1 交易日执行口径。

    入参:
        market: 已规范为 (datetime, instrument) MultiIndex 的市场上下文。
        index: 信号日与证券的完整 MultiIndex，须覆盖所有交易日。
    出参:
        与 market 同索引的执行态面板；无可对齐输入时返回原值/副本。
    边界:
        T 日行使用下一交易日的成交量、涨跌停、停牌、ST 与资格状态；
        amount 与 industry 使用信号日 T 已可得口径，避免 T+1 全日未来信息；
        entry_gap 已按信号日 T 表达 T+1 开盘跳空；若调用方显式提供
        entry_one_liner 执行标记则保持不变，不从 T+1 收盘高低点推算。
        收盘 change_pct 在 T+1 开盘不可得，执行态中置 NaN，不作为成交掩码；
        实际执行日写入 execution_date，供文件级资格按 T+1 查询。
        最后交易日无下一交易日时显式标记 suspended=True，不构造 T+1 成交。
    异常:
        不抛出；索引结构异常时返回原面板，由上层覆盖率校验 fail-closed。
    注意:
        下一交易日缺少某证券行时显式标记 suspended=True，禁止买入与卖出。
    """
    if market is None or market.empty or index is None or len(index) == 0:
        return market
    if not isinstance(market.index, pd.MultiIndex) or not isinstance(
        index, pd.MultiIndex
    ):
        return market
    if "datetime" not in index.names or "instrument" not in index.names:
        return market

    signal_dates = list(
        pd.to_datetime(index.get_level_values("datetime")).unique().sort_values()
    )
    if len(signal_dates) < 2:
        aligned = market.copy()
        if "suspended" not in aligned.columns:
            aligned["suspended"] = False
        aligned["suspended"] = True
        aligned["execution_date"] = pd.to_datetime(
            aligned.index.get_level_values("datetime")
        )
        if "change_pct" in aligned.columns:
            aligned["change_pct"] = np.nan
        return aligned
    next_by_date = {
        signal_dates[pos]: signal_dates[pos + 1]
        for pos in range(len(signal_dates) - 1)
    }

    present = pd.Series(True, index=market.index, dtype=bool)
    market_dates = pd.to_datetime(market.index.get_level_values("datetime"))
    market_inst = market.index.get_level_values("instrument")
    target_dates = [
        next_by_date.get(pd.Timestamp(date), pd.Timestamp(date))
        for date in market_dates
    ]
    has_next = np.asarray(
        [pd.Timestamp(date) in next_by_date for date in market_dates],
        dtype=bool,
    )
    target_index = pd.MultiIndex.from_arrays(
        [target_dates, market_inst], names=["datetime", "instrument"]
    )
    execution_fields = [
        col for col in market.columns
        if col not in _SIGNAL_ALIGNED_EXECUTION_FIELDS
    ]
    aligned = market[execution_fields].reindex(target_index)
    exists = present.reindex(target_index, fill_value=False).to_numpy(dtype=bool)
    aligned.index = market.index
    aligned["execution_date"] = pd.Series(
        pd.to_datetime(target_dates), index=market.index
    )
    if "change_pct" in aligned.columns:
        aligned["change_pct"] = np.nan
    if not (exists & has_next).all():
        if "suspended" not in aligned.columns:
            aligned["suspended"] = False
        # volume=0 会在共享掩码中再次并入 suspended，缺失行显式禁止买卖。
        aligned.loc[~(exists & has_next), "suspended"] = True
    for col in _SIGNAL_ALIGNED_EXECUTION_FIELDS:
        if col in market.columns:
            aligned[col] = market[col]
    return aligned.sort_index()


def _column_coverage(frame: Optional[pd.DataFrame], col: str) -> float:
    """计算单列有效覆盖率，供缺失数据 fail-closed 报告使用。"""
    if frame is None or col not in frame.columns or len(frame) == 0:
        return 0.0
    values = frame[col]
    if pd.api.types.is_numeric_dtype(values) and not pd.api.types.is_bool_dtype(values):
        arr = pd.to_numeric(values, errors="coerce").to_numpy(dtype=float)
        return float(np.isfinite(arr).mean())
    return float((values.notna() & (values.astype(str).str.strip() != "")).mean())


def _series_coverage(series: Optional[pd.Series]) -> float:
    """计算序列有限值覆盖率；缺失或空序列返回 0。"""
    if series is None or len(series) == 0:
        return 0.0
    arr = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
    return float(np.isfinite(arr).mean())


def _direction_number(value) -> Optional[int]:
    """把正/负方向描述归一化为 +1/-1；非 ±1 或无法识别时返回 None。"""
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)):
        return None
    try:
        if isinstance(value, (int, float, np.integer, np.floating)) and not pd.isna(value):
            number = float(value)
            if number == 1.0:
                return 1
            if number == -1.0:
                return -1
            return None
    except (TypeError, ValueError):
        pass
    text = str(value).strip().lower()
    if text in ("positive", "pos", "+", "+1", "1", "up", "long"):
        return 1
    if text in ("negative", "neg", "-", "-1", "down", "short"):
        return -1
    return None


def _finite_or_none(value) -> Optional[float]:
    """将非有限浮点数转换为 None，保证报告可 JSON 序列化。"""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _json_safe(value):
    """递归清理 numpy/pandas 标量及 NaN/Inf，保持报告 JSON 兼容。"""
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if value is pd.NaT:
        return None
    return value


def _percentile_rank_by_date(series: pd.Series) -> pd.Series:
    """按交易日截面做百分位秩，不做任何跨期信息混合。"""
    if series.empty:
        return series.astype(float)
    return series.groupby(level="datetime").rank(pct=True, method="average").astype(float)


def _daily_ic(
    signal: pd.Series,
    forward_returns: pd.Series,
    *,
    min_cross_section: int,
) -> pd.Series:
    """复用 factor_stats 的逐日截面 Spearman IC 口径。"""
    from qlworks.evaluation.factor_stats import daily_ic_series

    return daily_ic_series(
        signal, forward_returns, min_cross=max(int(min_cross_section), 2)
    )


def _resolve_sub_periods(
    rebalance_dates: Sequence[pd.Timestamp],
    sub_periods: Optional[Sequence[tuple[str, str, str]]],
    min_subperiod_periods: int,
) -> list[tuple[str, str, str]]:
    """规范化显式子区间；缺省按年切片，年份不足时切为前后两段。"""
    dates = [pd.Timestamp(item) for item in rebalance_dates]
    if not dates:
        return []
    if sub_periods:
        resolved = []
        for label, start, end in sub_periods:
            resolved.append((
                str(label),
                str(pd.Timestamp(start).date()),
                str(pd.Timestamp(end).date()),
            ))
        return resolved
    year_blocks = []
    by_year: dict[int, list[pd.Timestamp]] = {}
    for date in dates:
        by_year.setdefault(date.year, []).append(date)
    for year in sorted(by_year):
        block = by_year[year]
        if len(block) >= int(min_subperiod_periods):
            year_blocks.append((
                str(year),
                str(block[0].date()),
                str(block[-1].date()),
            ))
    if len(year_blocks) >= 2:
        return year_blocks
    if len(dates) >= 2 * int(min_subperiod_periods):
        mid = len(dates) // 2
        return [
            ("P1", str(dates[0].date()), str(dates[mid - 1].date())),
            ("P2", str(dates[mid].date()), str(dates[-1].date())),
        ]
    return [("ALL", str(dates[0].date()), str(dates[-1].date()))]


def _prepare_period_frame(
    periods: Optional[Sequence[dict]],
    model: TransactionCostModel,
) -> pd.DataFrame:
    """把模拟逐期明细转换为指定成本模型下的净收益表。

    入参:
        periods: simulate_long_only 返回的逐期明细。
        model: 要评估的交易成本模型。
    出参:
        含 datetime/transaction_cost/cost/net_return 的 DataFrame。
    边界:
        空明细返回空表；成本只按每期实际 buy_weight/sell_weight 计算。
    异常:
        无；非法字段由调用方覆盖率/有效性检查拦截。
    注意:
        该函数不使用固定双腿扣费，买卖权重来自执行后的实际成交变化。
    """
    columns = [
        "datetime", "gross_return", "net_return", "cost", "transaction_cost",
        "impact_cost", "overnight_gap_return", "post_open_return",
        "buy_weight", "sell_weight", "turnover",
        "gross_exposure", "holdings_count",
    ]
    if not periods:
        return pd.DataFrame(columns=columns)
    frame = pd.DataFrame(periods).copy()
    frame["datetime"] = pd.to_datetime(frame["datetime"])
    for col in (
        "gross_return", "impact_cost", "overnight_gap_return",
        "post_open_return", "buy_weight", "sell_weight",
        "turnover", "gross_exposure", "holdings_count",
    ):
        if col not in frame.columns:
            frame[col] = 0.0
        frame[col] = pd.to_numeric(frame[col], errors="coerce").fillna(0.0)
    frame["transaction_cost"] = [
        float(model.long_only_cost_rate(buy, sell))
        for buy, sell in zip(frame["buy_weight"], frame["sell_weight"])
    ]
    frame["cost"] = frame["transaction_cost"] + frame["impact_cost"]
    frame["net_return"] = frame["gross_return"] - frame["cost"]
    return frame


def _period_metrics(
    frame: pd.DataFrame,
    *,
    annualization_factor: float,
) -> dict:
    """从逐期净收益表计算收益、Sharpe、回撤、换手与成本指标。"""
    if frame is None or frame.empty:
        return {
            "net_return": 0.0,
            "gross_return": 0.0,
            "annualized_net_return": 0.0,
            "net_sharpe": 0.0,
            "max_drawdown": 0.0,
            "turnover": 0.0,
            "total_cost_rate": 0.0,
            "rebalance_periods": 0,
            "invested_periods": 0,
        }
    gross = frame["gross_return"].to_numpy(dtype=float)
    net = frame["net_return"].to_numpy(dtype=float)
    nav = np.cumprod(1.0 + net)
    gross_nav = float(np.prod(1.0 + gross) - 1.0)
    running_max = np.maximum.accumulate(nav)
    safe_max = np.where(np.abs(running_max) > 1e-18, running_max, np.nan)
    drawdown = nav / safe_max - 1.0
    std = float(np.std(net, ddof=1)) if len(net) > 1 else 0.0
    mean = float(np.mean(net)) if len(net) else 0.0
    sharpe = (
        mean / std * math.sqrt(float(annualization_factor))
        if std > 1e-12 else 0.0
    )
    exposure = frame.get(
        "gross_exposure", pd.Series(0.0, index=frame.index, dtype=float)
    )
    return {
        "net_return": float(nav[-1] - 1.0),
        "gross_return": gross_nav,
        "annualized_net_return": float(mean * float(annualization_factor)),
        "net_sharpe": float(sharpe),
        "max_drawdown": (
            float(np.nanmin(drawdown)) if np.isfinite(drawdown).any() else 0.0
        ),
        "turnover": float(frame["turnover"].mean()),
        "total_cost_rate": float(frame["cost"].sum()),
        "rebalance_periods": int(len(frame)),
        "invested_periods": int((exposure > 1e-12).sum()),
    }


def _arm_period_report(
    sim_result: Optional[dict],
    periods: pd.DataFrame,
    *,
    model: TransactionCostModel,
    annualization_factor: float,
    include_periods: bool,
) -> Optional[dict]:
    """把单条组合模拟结果转为可序列化报告。"""
    if sim_result is None:
        return None
    metrics = _period_metrics(periods, annualization_factor=annualization_factor)
    metrics.update({
        "cost_model_bps": float(model.round_trip_per_leg_bps),
        "max_single_weight": sim_result.get("max_single_weight"),
        "max_industry_weight": sim_result.get("max_industry_weight"),
        "weight_violations": sim_result.get("weight_violations"),
        "industry_violations": sim_result.get("industry_violations"),
        "deferred_holding_days": sim_result.get("deferred_holding_days"),
        "unfilled_orders": sim_result.get("unfilled_orders"),
        "forced_liquidation_days": sim_result.get("forced_liquidation_days"),
        "forced_liquidation_names_sample": sim_result.get("forced_liquidation_names_sample") or [],
        "suspended_hold_days": sim_result.get("suspended_hold_days"),
        "suspended_hold_names_sample": sim_result.get("suspended_hold_names_sample") or [],
        "max_unpriced_holding_ratio": sim_result.get("max_unpriced_holding_ratio"),
        "participation_violations": sim_result.get("participation_violations"),
        "eligibility_summary": sim_result.get("eligibility_summary") or {},
    })
    arm = {"metrics": metrics}
    if include_periods:
        arm["periods"] = [
            {
                "datetime": pd.Timestamp(row.datetime).date().isoformat(),
                "gross_return": _finite_or_none(row.gross_return),
                "overnight_gap_return": _finite_or_none(row.overnight_gap_return),
                "post_open_return": _finite_or_none(row.post_open_return),
                "net_return": _finite_or_none(row.net_return),
                "cost": _finite_or_none(row.cost),
                "transaction_cost": _finite_or_none(row.transaction_cost),
                "impact_cost": _finite_or_none(row.impact_cost),
                "buy_weight": _finite_or_none(row.buy_weight),
                "sell_weight": _finite_or_none(row.sell_weight),
                "turnover": _finite_or_none(row.turnover),
                "gross_exposure": _finite_or_none(row.gross_exposure),
                "holdings_count": int(row.holdings_count),
            }
            for row in periods.itertuples(index=False)
        ]
    return arm


def _slice_period_frame(frame: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    """按左闭右闭日期切取逐期收益表。"""
    if frame is None or frame.empty:
        return pd.DataFrame()
    start_ts = pd.Timestamp(start)
    end_ts = pd.Timestamp(end)
    mask = (frame["datetime"] >= start_ts) & (frame["datetime"] <= end_ts)
    return frame.loc[mask].copy()


def _subperiod_reports(
    pool_frame: Optional[pd.DataFrame],
    combined_frame: pd.DataFrame,
    *,
    sub_periods: Sequence[tuple[str, str, str]],
    min_subperiod_periods: int,
    annualization_factor: float,
    empty_pool: bool,
    max_return_degradation: float,
    max_sharpe_degradation: float,
) -> tuple[list[dict], Optional[dict]]:
    """计算各子区间 pool 与组合净边际，并返回最差区间。"""
    records = []
    for label, start, end in sub_periods:
        combined_slice = _slice_period_frame(combined_frame, start, end)
        pool_slice = (
            _slice_period_frame(pool_frame, start, end)
            if pool_frame is not None else None
        )
        valid = len(combined_slice) >= int(min_subperiod_periods)
        if not empty_pool:
            valid = valid and pool_slice is not None and len(pool_slice) >= int(
                min_subperiod_periods
            )
        if not valid:
            records.append({
                "label": label,
                "start": start,
                "end": end,
                "valid": False,
                "reason": "子区间调仓期不足",
                "pool_net_return": None,
                "combined_net_return": None,
                "net_return_marginal": None,
                "pool_net_sharpe": None,
                "combined_net_sharpe": None,
                "net_sharpe_marginal": None,
                "degraded": False,
            })
            continue
        combined_metrics = _period_metrics(
            combined_slice, annualization_factor=annualization_factor
        )
        if empty_pool:
            pool_return = 0.0
            pool_sharpe = 0.0
        else:
            pool_metrics = _period_metrics(
                pool_slice, annualization_factor=annualization_factor
            )
            pool_return = pool_metrics["net_return"]
            pool_sharpe = pool_metrics["net_sharpe"]
        return_marginal = combined_metrics["net_return"] - pool_return
        sharpe_marginal = combined_metrics["net_sharpe"] - pool_sharpe
        degraded = (
            return_marginal < -float(max_return_degradation)
            or sharpe_marginal < -float(max_sharpe_degradation)
        )
        records.append({
            "label": label,
            "start": start,
            "end": end,
            "valid": True,
            "reason": "",
            "pool_net_return": _finite_or_none(pool_return),
            "combined_net_return": _finite_or_none(combined_metrics["net_return"]),
            "net_return_marginal": _finite_or_none(return_marginal),
            "pool_net_sharpe": _finite_or_none(pool_sharpe),
            "combined_net_sharpe": _finite_or_none(combined_metrics["net_sharpe"]),
            "net_sharpe_marginal": _finite_or_none(sharpe_marginal),
            "degraded": bool(degraded),
        })
    valid_records = [item for item in records if item["valid"]]
    worst = None
    if valid_records:
        worst = min(
            valid_records,
            key=lambda item: (
                float(item["net_return_marginal"]),
                float(item["net_sharpe_marginal"]),
            ),
        )
        worst = dict(worst)
    return records, worst


def _classify_portfolio_gate_failure(
    reasons: Sequence[str],
    mode: Optional[str] = None,
    constraints: Optional[dict] = None,
) -> str:
    """把组合门失败原因分为数据、执行异常、方向和真实负边际等类别。

    入参:
        reasons: 组合门 gate.reasons。
        mode: empty_pool_absolute / pool_vs_combined 等组合模式。
        constraints: 可选约束与模拟错误信息。
    出参:
        passed / data_error / direction_conflict / direction_unavailable /
        data_unavailable / negative_marginal / rule_failed。
    边界:
        数据不足、缺失或模拟异常优先归类，避免被误判为共线负边际。
    异常:
        无；非字典参数按空约束处理。
    注意:
        只有 pool_vs_combined 的真实负边际/恶化才返回 negative_marginal。
    """
    texts = [str(item) for item in (reasons or []) if str(item).strip()]
    if not texts:
        return "passed"
    if (constraints or {}).get("simulation_error") or any(
        item.startswith("simulation_error") for item in texts
    ):
        return "data_error"
    direction_prefixes = ("candidate_direction", "direction_", "pool_direction_")
    if any(item.startswith(direction_prefixes) for item in texts):
        if any("conflict" in item or "unstable" in item for item in texts):
            return "direction_conflict"
        return "direction_unavailable"
    data_tokens = (
        "_missing", "_low", "insufficient", "coverage", "entry_gap",
        "eligibility_source", "suspension_mask", "limit_mask",
        "no_rebalance", "benchmark_invalid", "无可实施持仓", "样本不足",
    )
    if any(any(token in item for token in data_tokens) for item in texts):
        return "data_unavailable"
    if str(mode or "") == "pool_vs_combined" and any(
        ("边际为负" in item or "Sharpe边际" in item or "恶化" in item)
        for item in texts
    ):
        return "negative_marginal"
    return "rule_failed"


def _portfolio_failure_report(
    mode: str,
    reasons: Sequence[str],
    coverage: dict,
    direction_report: dict,
    constraints: dict,
) -> dict:
    """构造 fail-closed 组合净边际报告，保持字段结构稳定。"""
    unique = list(dict.fromkeys(reasons))
    detail = "可实施组合净边际未通过: " + "；".join(unique[:8])
    return _json_safe({
        "schema_version": "portfolio_net_marginal_v1",
        "evidence_status": "offline_scenario_only",
        "gate_mode": mode,
        "pool": None,
        "combined": None,
        "candidate_standalone": None,
        "marginal": {},
        "subperiods": [],
        "worst_subperiod": None,
        "cost_scenarios": {},
        "direction": direction_report,
        "coverage": coverage,
        "constraints": constraints,
        "gate": {
            "passed": False,
            "status": "failed",
            "mode": mode,
            "failure_class": _classify_portfolio_gate_failure(
                unique, mode, constraints
            ),
            "reasons": unique,
            "detail": detail,
        },
    })


def _prepare_portfolio_inputs(
    pool_scores: Optional[Mapping[str, Optional[pd.Series]]],
    candidate_score: Optional[pd.Series],
    forward_returns: Optional[pd.Series],
    market_panel: Optional[pd.DataFrame],
    *,
    qlib_data_dir: Optional[Path | str],
    min_factor_coverage: float,
    min_return_coverage: float,
    min_market_coverage: float,
    aum: Optional[float],
    max_participation: Optional[float],
) -> dict:
    """规范化组合门输入并检查覆盖率、资格与执行掩码来源。

    入参:
        pool_scores/candidate_score/forward_returns: 因子池、候选与收益序列。
        market_panel: 行业、成交量、涨跌幅及可选资格状态面板。
        qlib_data_dir: 提供时由共享掩码读取权威 ST/IPO/退市状态。
        min_*_coverage: 对应输入的覆盖率下限。
        aum/max_participation: 参与率情景；两者均提供时要求 amount 覆盖。
    出参:
        含规范化序列、索引、覆盖率与缺失原因的字典。
    边界:
        结构非法或覆盖不足不抛异常，统一转 fail-closed 原因。
    异常:
        无；调用方通过 reasons 非空决定拒绝。
    注意:
        本函数不构造缺失因子/行情，也不自动补齐显式资格状态。
    """
    pool_map = dict(pool_scores or {})
    pool_norm: dict[str, pd.Series] = {}
    reasons: list[str] = []
    coverage: dict = {
        "pool_factor": {},
        "candidate_factor": None,
        "returns": 0.0,
        "market": {},
        "benchmark": None,
        "rebalance_periods": 0,
        "pool_invested_periods": None,
        "combined_invested_periods": None,
    }
    forward = _normalise_portfolio_series(forward_returns, name="forward_returns")
    market = _normalise_market_panel(market_panel)
    candidate_norm = _normalise_portfolio_series(candidate_score, name="candidate")
    for name, series in pool_map.items():
        normalized = _normalise_portfolio_series(series, name=str(name))
        if normalized is None:
            reasons.append(f"pool_series_missing:{name}")
        else:
            pool_norm[str(name)] = normalized
    if forward is None:
        reasons.append("forward_returns_missing")
    if market is None:
        reasons.append("market_panel_missing")
    if candidate_norm is None:
        reasons.append("candidate_series_missing")
    if reasons:
        return {
            "pool_map": pool_map,
            "pool_norm": pool_norm,
            "candidate_norm": candidate_norm,
            "forward": forward,
            "market": market,
            "index": None,
            "coverage": coverage,
            "reasons": reasons,
        }

    index = forward.index
    candidate_norm = candidate_norm.reindex(index)
    pool_norm = {
        name: series.reindex(index) for name, series in pool_norm.items()
    }
    coverage["returns"] = _series_coverage(forward)
    coverage["candidate_factor"] = _series_coverage(candidate_norm)
    coverage["pool_factor"] = {
        name: _series_coverage(series) for name, series in pool_norm.items()
    }
    if coverage["returns"] < float(min_return_coverage):
        reasons.append("return_coverage_low")
    if coverage["candidate_factor"] < float(min_factor_coverage):
        reasons.append("candidate_coverage_low")
    for name, cov in coverage["pool_factor"].items():
        if cov < float(min_factor_coverage):
            reasons.append(f"pool_factor_coverage_low:{name}")

    market = market.reindex(index)
    coverage["market"] = {
        col: _column_coverage(market, col)
        for col in (
            "industry", "volume", "change_pct", "entry_gap", "entry_one_liner",
            "amount", "is_st", "listed_days", "delisted", "suspended",
            "limit_up", "limit_down",
        )
    }
    market_cov = coverage["market"]
    if "entry_gap" not in market.columns or market_cov.get("entry_gap", 0.0) <= 0.0:
        reasons.append("entry_gap_missing")
    elif market_cov.get("entry_gap", 0.0) < float(min_market_coverage):
        reasons.append("entry_gap_coverage_low")
    if qlib_data_dir is None:
        explicit_eligibility = all(
            market_cov.get(col, 0.0) >= float(min_market_coverage)
            for col in ("is_st", "listed_days", "delisted")
        )
        if not explicit_eligibility:
            reasons.append("eligibility_source_missing")
    suspension_ok = (
        market_cov.get("suspended", 0.0) >= float(min_market_coverage)
        or market_cov.get("volume", 0.0) >= float(min_market_coverage)
    )
    if not suspension_ok:
        reasons.append("suspension_mask_source_missing")
    limit_ok = (
        (
            market_cov.get("limit_up", 0.0) >= float(min_market_coverage)
            and market_cov.get("limit_down", 0.0) >= float(min_market_coverage)
        )
        # T+1 开盘成交只能使用开盘跳空或执行日显式涨跌停，不使用收盘 change_pct。
        or market_cov.get("entry_gap", 0.0) >= float(min_market_coverage)
    )
    if not limit_ok:
        reasons.append("limit_mask_source_missing")
    if (
        aum is not None
        and max_participation is not None
        and market_cov.get("amount", 0.0) < float(min_market_coverage)
    ):
        reasons.append("amount_coverage_low")
    return {
        "pool_map": pool_map,
        "pool_norm": pool_norm,
        "candidate_norm": candidate_norm,
        "forward": forward,
        "market": market,
        "index": index,
        "coverage": coverage,
        "reasons": reasons,
    }


def _resolve_portfolio_directions(
    candidate_norm: pd.Series,
    forward: pd.Series,
    pool_norm: Mapping[str, pd.Series],
    *,
    pool_directions: Optional[Mapping[str, object]],
    candidate_direction: Optional[object],
    resolved_sub_periods: Sequence[tuple[str, str, str]],
    min_cross_section: int,
    min_direction_observations: int,
    require_direction_consistency: bool,
) -> tuple[int, dict[str, int], dict, list[str]]:
    """校验预评估方向，并用评估区间 IC 做一致性检查。

    入参:
        candidate_norm/forward/pool_norm: 对齐后的候选、收益与原池因子序列。
        pool_directions/candidate_direction: 必须由调用方提供的预评估方向；
            可来自严格早于评估区间的元数据或预热窗，禁止用评估区间收益选符号。
        resolved_sub_periods: 子区间列表。
        min_cross_section/min_direction_observations: IC 最小截面与观测数。
        require_direction_consistency: 是否要求子区间 IC 不反对主方向。
    出参:
        (候选方向, 原池方向字典, 方向报告, 拒绝原因列表)。
    边界:
        候选或任一原池方向缺失即 fail-closed；评估区间收益只验证方向一致性，
        不参与方向选择。方向观测不足或与预评估方向冲突时拒绝。
    异常:
        无；每日 IC 异常由调用链视作缺失/失败处理。
    注意:
        报告中 evaluation_interval_used_for_sign 恒为 False，便于审计无泄漏。
    """
    reasons: list[str] = []
    report: dict = {
        "candidate_ic_sign": None,
        "candidate_ic_mean": None,
        "candidate_observed_ic_sign": None,
        "candidate_direction_multiplier": None,
        "aligned": False,
        "source": "explicit_pre_evaluation" if candidate_direction is not None else "missing",
        "evaluation_interval_used_for_sign": False,
        "subperiod_ic_mean": {},
        "pool_directions": {},
    }
    explicit_candidate = (
        _direction_number(candidate_direction)
        if candidate_direction is not None else None
    )
    if candidate_direction is None:
        reasons.append("candidate_direction_missing")
    elif explicit_candidate is None:
        reasons.append("direction_invalid")

    pool_dirs: dict[str, int] = {}
    for name in pool_norm:
        raw_direction = (pool_directions or {}).get(name)
        parsed_direction = _direction_number(raw_direction)
        if raw_direction is None:
            reasons.append(f"pool_direction_missing:{name}")
        elif parsed_direction is None:
            reasons.append(f"pool_direction_invalid:{name}")
        else:
            pool_dirs[name] = int(parsed_direction)
    report["pool_directions"] = dict(pool_dirs)

    direction = int(explicit_candidate) if explicit_candidate is not None else 0
    if direction == 0:
        return 0, pool_dirs, report, list(dict.fromkeys(reasons))

    candidate_ic = _daily_ic(
        candidate_norm, forward, min_cross_section=int(min_cross_section)
    )
    overall_mean = float(candidate_ic.mean()) if len(candidate_ic) else None
    observed_sign = (
        1 if overall_mean is not None and overall_mean > 1e-12
        else -1 if overall_mean is not None and overall_mean < -1e-12
        else 0
    )
    if len(candidate_ic) < int(min_direction_observations):
        reasons.append("direction_evidence_insufficient")
    elif overall_mean is not None and overall_mean * direction <= 0.0:
        reasons.append("direction_conflict")

    sub_ic_means: dict[str, Optional[float]] = {}
    if require_direction_consistency:
        ic_dates = (
            pd.to_datetime(candidate_ic.index, errors="coerce")
            if len(candidate_ic)
            else pd.DatetimeIndex([])
        )
        for label, start, end in resolved_sub_periods:
            sub_ic = candidate_ic[
                (ic_dates >= pd.Timestamp(start))
                & (ic_dates <= pd.Timestamp(end))
            ]
            mean_ic = float(sub_ic.mean()) if len(sub_ic) else None
            sub_ic_means[label] = mean_ic
            if mean_ic is None:
                reasons.append("direction_insufficient_subperiod")
            elif mean_ic * direction < 0.0:
                reasons.append("direction_unstable")
    report.update({
        "candidate_ic_sign": int(direction),
        "candidate_ic_mean": _finite_or_none(overall_mean),
        "candidate_observed_ic_sign": observed_sign,
        "candidate_direction_multiplier": int(direction),
        "aligned": bool(
            overall_mean is not None
            and overall_mean * direction > 0.0
            and not reasons
        ),
        "subperiod_ic_mean": {
            key: _finite_or_none(value) for key, value in sub_ic_means.items()
        },
    })
    return direction, pool_dirs, report, list(dict.fromkeys(reasons))


def _simulate_portfolio_arms(
    market: pd.DataFrame,
    forward: pd.Series,
    index: pd.MultiIndex,
    rebalance_dates: Sequence[pd.Timestamp],
    *,
    pool_rank: Optional[pd.Series],
    combined_rank: pd.Series,
    candidate_rank: pd.Series,
    benchmark_returns: Optional[pd.Series],
    qlib_data_dir: Optional[Path | str],
    top_k: int,
    max_position_weight: float,
    max_industry_weight: float,
    aum: Optional[float],
    max_participation: Optional[float],
    impact_coeff_bps: float,
    annualization_factor: float,
    run_candidate: bool,
) -> dict:
    """在零交易成本下模拟真实持仓变化，供多成本档位复用成交明细。

    入参:
        market/forward/index: 对齐后的市场上下文、收益与索引。
        rebalance_dates: 全局调仓日序列。
        pool_rank/combined_rank/candidate_rank: 组合得分序列。
        benchmark_returns: 可选基准收益；缺省用零基准仅计算绝对指标。
        qlib_data_dir: 共享 A 股资格掩码的数据目录。
        top_k/权重/资金参数: 固定交易规则。
        annualization_factor: 基于调仓间隔的年化因子。
        run_candidate: 是否额外运行候选独立组合。
    出参:
        含三条模拟结果、基准覆盖率和错误原因的字典。
    边界:
        模拟仅产生成交权重与毛收益；交易成本由调用方按档位重算。
    异常:
        捕获资格掩码/数据文件异常并写入 reasons，按 fail-closed 返回。
    注意:
        买卖权重来自执行后的实际持仓变化，不能以固定双腿扣费替代。
    """
    reasons: list[str] = []
    rebalance_set = set(rebalance_dates)
    sim_index = index[
        index.get_level_values("datetime").isin(rebalance_set)
    ]
    if sim_index.empty:
        return {
            "sim_index": sim_index,
            "benchmark_coverage": 0.0,
            "reasons": ["no_rebalance_data"],
            "error": "",
        }
    bench = pd.Series(0.0, index=rebalance_dates, dtype=float)
    benchmark_coverage = 1.0
    if benchmark_returns is not None:
        try:
            raw_bench = pd.to_numeric(benchmark_returns, errors="coerce").astype(float)
            raw_bench.index = pd.to_datetime(raw_bench.index)
            raw_bench = raw_bench[~raw_bench.index.duplicated(keep="last")]
            raw_bench = raw_bench.reindex(rebalance_dates)
            benchmark_coverage = _series_coverage(raw_bench)
            bench = raw_bench.fillna(0.0)
        except Exception:
            return {
                "sim_index": sim_index,
                "benchmark_coverage": 0.0,
                "reasons": ["benchmark_invalid"],
                "error": "",
            }

    base_panel = market.reindex(sim_index).copy()
    base_panel["ret"] = forward.reindex(sim_index).astype(float)
    base_panel["industry"] = base_panel["industry"].fillna("Unknown").astype(str)
    for col in ("amount", "volume"):
        if col not in base_panel.columns:
            base_panel[col] = float("nan")
        base_panel[col] = pd.to_numeric(base_panel[col], errors="coerce").astype(float)
    shared_mask = build_ashare_mask(
        base_panel,
        data_dir=Path(qlib_data_dir) if qlib_data_dir is not None else None,
        execution_dates=base_panel.get("execution_date"),
    )
    zero_model = TransactionCostModel(entry_bps=0.0, exit_bps=0.0, impact_bps=0.0)

    def _run(score: pd.Series) -> dict:
        frame = base_panel.copy()
        frame["score"] = score.reindex(sim_index).astype(float)
        return simulate_long_only(
            frame,
            bench,
            top_k=int(top_k),
            max_position_weight=float(max_position_weight),
            max_industry_weight=float(max_industry_weight),
            rebalance_days=1,
            cost_model=zero_model,
            aum=aum,
            max_participation=max_participation,
            impact_coeff_bps=float(impact_coeff_bps),
            qlib_data_dir=qlib_data_dir,
            annualization_factor=annualization_factor,
            include_period_details=True,
            precomputed_mask=shared_mask,
            require_entry_gap=True,
        )

    try:
        return {
            "sim_index": sim_index,
            "benchmark_coverage": benchmark_coverage,
            "pool": _run(pool_rank) if pool_rank is not None else None,
            "combined": _run(combined_rank),
            "candidate": _run(candidate_rank) if run_candidate else None,
            "reasons": reasons,
            "error": "",
        }
    except Exception as exc:
        return {
            "sim_index": sim_index,
            "benchmark_coverage": benchmark_coverage,
            "reasons": [f"simulation_error:{type(exc).__name__}"],
            "error": str(exc),
        }


def _build_portfolio_scenario(
    sim_result: dict,
    *,
    label: str,
    model: TransactionCostModel,
    cost_bps: float,
    annualization_factor: float,
    include_periods: bool,
    sub_periods: Sequence[tuple[str, str, str]],
    min_subperiod_periods: int,
    min_absolute_net_return: float,
    min_absolute_net_sharpe: Optional[float],
    min_net_return_marginal: float,
    min_net_sharpe_marginal: float,
    max_subperiod_return_degradation: float,
    max_subperiod_sharpe_degradation: float,
) -> tuple[dict, list[str]]:
    """计算单一成本档位的组合臂指标、净边际、子区间与判定原因。"""
    pool_sim = sim_result.get("pool")
    combined_sim = sim_result.get("combined")
    candidate_sim = sim_result.get("candidate")
    pool_periods = _prepare_period_frame(
        pool_sim.get("periods") if pool_sim is not None else None, model
    )
    combined_periods = _prepare_period_frame(
        combined_sim.get("periods") if combined_sim is not None else None, model
    )
    candidate_periods = _prepare_period_frame(
        candidate_sim.get("periods") if candidate_sim is not None else None, model
    )
    pool_arm = _arm_period_report(
        pool_sim,
        pool_periods,
        model=model,
        annualization_factor=annualization_factor,
        include_periods=include_periods,
    )
    combined_arm = _arm_period_report(
        combined_sim,
        combined_periods,
        model=model,
        annualization_factor=annualization_factor,
        include_periods=include_periods,
    )
    candidate_arm = _arm_period_report(
        candidate_sim,
        candidate_periods,
        model=model,
        annualization_factor=annualization_factor,
        include_periods=include_periods,
    )
    assert combined_arm is not None
    comb_metrics = combined_arm["metrics"]
    pool_metrics = pool_arm["metrics"] if pool_arm is not None else None
    scenario_reasons: list[str] = []
    if pool_metrics is not None and pool_metrics["invested_periods"] == 0:
        scenario_reasons.append(f"{label} 原池无可实施持仓")
    if comb_metrics["invested_periods"] == 0:
        scenario_reasons.append(f"{label} 组合无可实施持仓")
    if comb_metrics["net_return"] <= float(min_absolute_net_return):
        scenario_reasons.append(
            f"{label} 组合净收益未超过阈值: {comb_metrics['net_return']:+.2%}"
        )
    if (
        min_absolute_net_sharpe is not None
        and comb_metrics["net_sharpe"] <= float(min_absolute_net_sharpe)
    ):
        scenario_reasons.append(
            f"{label} 组合净Sharpe未超过阈值: {comb_metrics['net_sharpe']:+.3f}"
        )

    if pool_metrics is not None:
        marginal = {
            "net_return": _finite_or_none(
                comb_metrics["net_return"] - pool_metrics["net_return"]
            ),
            "net_sharpe": _finite_or_none(
                comb_metrics["net_sharpe"] - pool_metrics["net_sharpe"]
            ),
            "turnover": _finite_or_none(
                comb_metrics["turnover"] - pool_metrics["turnover"]
            ),
            "total_cost_rate": _finite_or_none(
                comb_metrics["total_cost_rate"] - pool_metrics["total_cost_rate"]
            ),
            "baseline": "pool",
        }
        if float(marginal["net_return"]) < float(min_net_return_marginal):
            scenario_reasons.append(
                f"{label} 净收益边际为负: {marginal['net_return']:+.2%}"
            )
        if float(marginal["net_sharpe"]) < float(min_net_sharpe_marginal):
            scenario_reasons.append(
                f"{label} 净Sharpe边际未达标: {marginal['net_sharpe']:+.3f}"
            )
    else:
        marginal = {
            "net_return": None,
            "net_sharpe": None,
            "turnover": None,
            "total_cost_rate": None,
            "baseline": "zero",
            "net_return_vs_zero": _finite_or_none(comb_metrics["net_return"]),
            "net_sharpe_vs_zero": _finite_or_none(comb_metrics["net_sharpe"]),
        }

    sub_report, worst = _subperiod_reports(
        pool_periods if pool_sim is not None else None,
        combined_periods,
        sub_periods=sub_periods,
        min_subperiod_periods=min_subperiod_periods,
        annualization_factor=annualization_factor,
        empty_pool=pool_sim is None,
        max_return_degradation=max_subperiod_return_degradation,
        max_sharpe_degradation=max_subperiod_sharpe_degradation,
    )
    for item in sub_report:
        if not item["valid"]:
            scenario_reasons.append(f"{label} 子区间 {item['label']} 样本不足")
        elif item["degraded"]:
            scenario_reasons.append(
                f"{label} 子区间 {item['label']} 恶化: "
                f"净收益边际 {float(item['net_return_marginal']):+.2%}"
            )
    return {
        "cost_bps": float(cost_bps),
        "pool": pool_arm,
        "combined": combined_arm,
        "candidate_standalone": candidate_arm,
        "marginal": marginal,
        "subperiods": sub_report,
        "worst_subperiod": worst,
        "gate": {
            "passed": not scenario_reasons,
            "reasons": list(dict.fromkeys(scenario_reasons)),
        },
    }, list(dict.fromkeys(scenario_reasons))


def evaluate_portfolio_net_marginal(
    pool_scores: Optional[Mapping[str, Optional[pd.Series]]],
    candidate_score: Optional[pd.Series],
    forward_returns: Optional[pd.Series],
    *,
    market_panel: Optional[pd.DataFrame] = None,
    benchmark_returns: Optional[pd.Series] = None,
    pool_directions: Optional[Mapping[str, object]] = None,
    candidate_direction: Optional[object] = None,
    qlib_data_dir: Optional[Path | str] = None,
    horizon: int = 5,
    rebalance_days: Optional[int] = None,
    top_k: int = PORTFOLIO_GATE_TOP_K,
    max_position_weight: float = PORTFOLIO_GATE_MAX_POSITION_WEIGHT,
    max_industry_weight: float = PORTFOLIO_GATE_MAX_INDUSTRY_WEIGHT,
    cost_bps_scenarios: Optional[Sequence[float]] = None,
    cost_model: Optional[TransactionCostModel] = None,
    aum: Optional[float] = None,
    max_participation: Optional[float] = None,
    impact_coeff_bps: float = 0.0,
    sub_periods: Optional[Sequence[tuple[str, str, str]]] = None,
    min_factor_coverage: float = PORTFOLIO_GATE_MIN_FACTOR_COVERAGE,
    min_return_coverage: float = PORTFOLIO_GATE_MIN_RETURN_COVERAGE,
    min_market_coverage: float = PORTFOLIO_GATE_MIN_MARKET_COVERAGE,
    min_cross_section: int = 5,
    min_direction_observations: int = 3,
    min_rebalance_periods: int = PORTFOLIO_GATE_MIN_REBALANCE_PERIODS,
    min_subperiod_periods: int = PORTFOLIO_GATE_MIN_SUBPERIOD_PERIODS,
    min_absolute_net_return: float = PORTFOLIO_GATE_MIN_ABSOLUTE_NET_RETURN,
    min_absolute_net_sharpe: Optional[float] = None,
    min_net_return_marginal: float = PORTFOLIO_GATE_MIN_NET_RETURN_MARGINAL,
    min_net_sharpe_marginal: float = PORTFOLIO_GATE_MIN_NET_SHARPE_MARGINAL,
    max_subperiod_return_degradation: float = (
        PORTFOLIO_GATE_MAX_SUBPERIOD_RETURN_DEGRADATION
    ),
    max_subperiod_sharpe_degradation: float = (
        PORTFOLIO_GATE_MAX_SUBPERIOD_SHARPE_DEGRADATION
    ),
    require_direction_consistency: bool = PORTFOLIO_GATE_REQUIRE_DIRECTION_CONSISTENCY,
    include_candidate_standalone: bool = PORTFOLIO_GATE_INCLUDE_CANDIDATE_STANDALONE,
    include_periods: bool = PORTFOLIO_GATE_INCLUDE_PERIODS,
) -> dict:
    """评估候选加入因子池后的可实施组合净边际。

    入参:
        pool_scores: 现有同周期因子池，名称映射到因子序列。
        candidate_score: 候选因子序列，允许负 IC；方向必须由预评估元数据显式传入。
        forward_returns: 原始可交易 forward return 序列，对齐 LABEL_EXPR 的
            T+1 开盘买入至 T+h 收盘收益；评估区间内收益不得用于选方向。
        market_panel: 含 industry/volume/change_pct/entry_gap 及显式资格状态的面板；
            提供 qlib_data_dir 时复用共享 A 股资格掩码。
        pool_directions/candidate_direction: 必须显式提供的预评估方向
            +1/-1 或 positive/negative；缺失即 fail-closed，不从评估区间收益推断。
        horizon/rebalance_days: 持有期与调仓间隔；默认同一持有周期。
        cost_bps_scenarios/cost_model: 统一成本模型档位；逐档以实际买卖权重计费。
        sub_periods: 子区间列表；缺省按年切分，年份不足时切为前后两段。
        min_* / max_*: fail-closed 覆盖率与边际/稳定性阈值。
        include_periods: 测试或审计时返回逐期成交/成本明细。
    出参:
        可 JSON 序列化的组合净边际报告；含 pool/combined 指标、方向、
        分成本档结果、子区间稳定性、覆盖率与 gate 判定。
    边界:
        空池只做候选独立绝对门并显式标注 empty_pool_absolute；非空池须同时
        满足组合净收益、净 Sharpe 边际及所有子区间不恶化。
        股票池、收益、市场上下文或资格来源缺失时 fail-closed，不构造虚拟成交。
    异常:
        交易规则/成本档位等调用参数非法时抛出 ValueError；数据问题写入报告。
    注意:
        组合得分采用同周期因子截面百分位秩等权平均；成本由执行后的真实持仓
        变化计算，不使用固定双腿扣费；信号在 T 日收盘生成，成本按 T+1 开盘
        成交计提；执行掩码按 T+1 开盘可得口径，既有持仓隔夜跳空计入收益。
    """
    if top_k <= 0 or rebalance_days is not None and rebalance_days <= 0:
        raise ValueError("top_k 与 rebalance_days 必须为正整数")
    if not (0.0 < max_position_weight <= 1.0):
        raise ValueError("max_position_weight 必须在 (0, 1] 内")
    if not (0.0 < max_industry_weight <= 1.0):
        raise ValueError("max_industry_weight 必须在 (0, 1] 内")
    if min_net_return_marginal < 0.0 or min_net_sharpe_marginal < 0.0:
        raise ValueError("净边际阈值不得为负，保守门不应用负阈值放宽")
    if max_subperiod_return_degradation < 0.0 or max_subperiod_sharpe_degradation < 0.0:
        raise ValueError("子区间恶化容忍度不得为负")
    if int(horizon or 0) <= 0:
        raise ValueError("horizon 必须为正整数")
    step = int(rebalance_days if rebalance_days is not None else horizon)
    if step <= 0:
        raise ValueError("调仓间隔必须为正整数")

    if cost_model is not None:
        if not isinstance(cost_model, TransactionCostModel):
            raise ValueError("cost_model 必须为 TransactionCostModel")
        scenario_specs = [
            (
                f"{cost_model.round_trip_per_leg_bps:g}bp",
                cost_model,
                float(cost_model.round_trip_per_leg_bps),
            )
        ]
    else:
        bps_values = (
            tuple(cost_bps_scenarios)
            if cost_bps_scenarios is not None
            else tuple(PORTFOLIO_GATE_COST_BPS)
        )
        if not bps_values:
            raise ValueError("cost_bps_scenarios 不能为空")
        scenario_specs = []
        for bps in bps_values:
            value = float(bps)
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"成本档位必须非负有限: {bps!r}")
            scenario_specs.append((
                f"{value:g}bp",
                TransactionCostModel.from_round_trip_cost_bps(value),
                value,
            ))

    pool_map = dict(pool_scores or {})
    mode = "empty_pool_absolute" if not pool_map else "pool_vs_combined"
    reasons: list[str] = []
    direction_report: dict = {
        "candidate_ic_sign": None,
        "candidate_ic_mean": None,
        "candidate_observed_ic_sign": None,
        "candidate_direction_multiplier": None,
        "aligned": False,
        "source": "explicit_pre_evaluation" if candidate_direction is not None else "missing",
        "evaluation_interval_used_for_sign": False,
        "subperiod_ic_mean": {},
        "pool_directions": {},
    }
    constraints = {
        "top_k": int(top_k),
        "max_position_weight": float(max_position_weight),
        "max_industry_weight": float(max_industry_weight),
        "horizon": int(horizon),
        "rebalance_days": int(step),
        "annualization_factor": float(252.0 / step),
        "cost_bps_scenarios": [item[2] for item in scenario_specs],
        "weighting": "equal_factor_percentile_rank",
        "rebalance_rule": "global_stride_horizon",
        "benchmark_mode": "absolute_metrics_zero_benchmark",
        "signal_timing": "T_close",
        "execution_timing": "T+1_open",
        "execution_mask_alignment": "next_trading_day",
        "cost_timing": "T+1_open",
        "return_alignment": "LABEL_EXPR",
        "qlib_data_dir_used": qlib_data_dir is not None,
    }
    inputs = _prepare_portfolio_inputs(
        pool_scores,
        candidate_score,
        forward_returns,
        market_panel,
        qlib_data_dir=qlib_data_dir,
        min_factor_coverage=float(min_factor_coverage),
        min_return_coverage=float(min_return_coverage),
        min_market_coverage=float(min_market_coverage),
        aum=aum,
        max_participation=max_participation,
    )
    coverage = inputs["coverage"]
    reasons.extend(inputs["reasons"])
    if reasons:
        return _portfolio_failure_report(
            mode, reasons, coverage, direction_report, constraints
        )
    pool_map = inputs["pool_map"]
    pool_norm = inputs["pool_norm"]
    candidate_norm = inputs["candidate_norm"]
    forward = inputs["forward"]
    market = inputs["market"]
    index = inputs["index"]
    execution_market = _execution_aligned_market(market, index)

    all_dates = list(
        forward.index.get_level_values("datetime").unique().sort_values()
    )
    rebalance_dates = list(all_dates[::step])
    coverage["rebalance_periods"] = int(len(rebalance_dates))
    if len(rebalance_dates) < int(min_rebalance_periods):
        reasons.append("insufficient_rebalance_periods")
    resolved_sub_periods = _resolve_sub_periods(
        rebalance_dates, sub_periods, int(min_subperiod_periods)
    )
    if not resolved_sub_periods:
        reasons.append("subperiods_missing")

    direction, pool_dirs, direction_report, dir_reasons = _resolve_portfolio_directions(
        candidate_norm,
        forward,
        pool_norm,
        pool_directions=pool_directions,
        candidate_direction=candidate_direction,
        resolved_sub_periods=resolved_sub_periods,
        min_cross_section=int(min_cross_section),
        min_direction_observations=int(min_direction_observations),
        require_direction_consistency=bool(require_direction_consistency),
    )
    reasons.extend(dir_reasons)
    if reasons:
        return _portfolio_failure_report(
            mode, reasons, coverage, direction_report, constraints
        )

    # 市场字段补齐；资格/执行来源缺失已在上方 fail-closed。
    if "industry" not in market.columns:
        market["industry"] = "Unknown"
    else:
        market["industry"] = market["industry"].fillna("Unknown").astype(str)
    for col in ("amount", "volume"):
        if col not in market.columns:
            market[col] = float("nan")

    candidate_aligned_rank = _percentile_rank_by_date(
        candidate_norm * float(direction)
    )
    aligned_pool_ranks: dict[str, pd.Series] = {}
    for name, series in pool_norm.items():
        aligned_pool_ranks[name] = _percentile_rank_by_date(
            series * float(pool_dirs[name])
        )
    pool_rank = None
    if aligned_pool_ranks:
        pool_sum = pd.concat(
            aligned_pool_ranks.values(), axis=1
        ).sum(axis=1, min_count=1)
        pool_rank = (pool_sum / float(len(aligned_pool_ranks))).astype(float)
        combined_rank = (
            (pool_sum + candidate_aligned_rank) / float(len(aligned_pool_ranks) + 1)
        ).astype(float)
    else:
        combined_rank = candidate_aligned_rank.astype(float)

    annualization_factor = float(252.0 / step)
    sim_result = _simulate_portfolio_arms(
        execution_market,
        forward,
        index,
        rebalance_dates,
        pool_rank=pool_rank,
        combined_rank=combined_rank,
        candidate_rank=candidate_aligned_rank,
        benchmark_returns=benchmark_returns,
        qlib_data_dir=qlib_data_dir,
        top_k=int(top_k),
        max_position_weight=float(max_position_weight),
        max_industry_weight=float(max_industry_weight),
        aum=aum,
        max_participation=max_participation,
        impact_coeff_bps=float(impact_coeff_bps),
        annualization_factor=annualization_factor,
        run_candidate=bool(include_candidate_standalone or not pool_map),
    )
    coverage["benchmark"] = _finite_or_none(sim_result.get("benchmark_coverage"))
    reasons.extend(sim_result.get("reasons") or [])
    if sim_result.get("error"):
        constraints["simulation_error"] = str(sim_result["error"])
    if reasons:
        return _portfolio_failure_report(
            mode, reasons, coverage, direction_report, constraints
        )
    pool_sim = sim_result.get("pool")
    combined_sim = sim_result.get("combined")
    candidate_sim = sim_result.get("candidate")

    scenario_reports: dict[str, dict] = {}
    all_scenario_reasons: list[str] = []
    base_key = scenario_specs[0][0]
    for label, model, bps in scenario_specs:
        scenario, scenario_reasons = _build_portfolio_scenario(
            {
                "pool": pool_sim,
                "combined": combined_sim,
                "candidate": candidate_sim,
            },
            label=label,
            model=model,
            cost_bps=float(bps),
            annualization_factor=annualization_factor,
            include_periods=bool(include_periods),
            sub_periods=resolved_sub_periods,
            min_subperiod_periods=int(min_subperiod_periods),
            min_absolute_net_return=float(min_absolute_net_return),
            min_absolute_net_sharpe=min_absolute_net_sharpe,
            min_net_return_marginal=float(min_net_return_marginal),
            min_net_sharpe_marginal=float(min_net_sharpe_marginal),
            max_subperiod_return_degradation=float(
                max_subperiod_return_degradation
            ),
            max_subperiod_sharpe_degradation=float(
                max_subperiod_sharpe_degradation
            ),
        )
        scenario_reports[label] = scenario
        all_scenario_reasons.extend(scenario_reasons)

    reasons.extend(all_scenario_reasons)
    unique_reasons = list(dict.fromkeys(reasons))
    gate_passed = not unique_reasons
    base_report = scenario_reports[base_key]
    base_comb = base_report["combined"]["metrics"]
    base_pool = (
        base_report["pool"]["metrics"] if base_report["pool"] is not None else None
    )
    coverage["pool_invested_periods"] = (
        base_pool["invested_periods"] if base_pool is not None else None
    )
    coverage["combined_invested_periods"] = base_comb["invested_periods"]

    if base_pool is not None:
        main_detail = (
            f"{base_key} 组合净收益 {base_comb['net_return']:+.2%} vs 原池 "
            f"{base_pool['net_return']:+.2%}，净收益边际 "
            f"{float(base_report['marginal']['net_return']):+.2%}；"
            f"净Sharpe {base_comb['net_sharpe']:+.3f} vs "
            f"{base_pool['net_sharpe']:+.3f}，净Sharpe边际 "
            f"{float(base_report['marginal']['net_sharpe']):+.3f}"
        )
    else:
        main_detail = (
            f"{base_key} 空池独立组合净收益 {base_comb['net_return']:+.2%}；"
            f"净Sharpe {base_comb['net_sharpe']:+.3f}"
        )
    worst = base_report["worst_subperiod"]
    worst_detail = (
        f"最差子区间 {worst['label']} 净收益边际 "
        f"{float(worst['net_return_marginal']):+.2%}"
        if worst is not None else "无有效子区间"
    )
    prefix = "可实施组合净边际通过" if gate_passed else "可实施组合净边际未通过"
    if unique_reasons:
        gate_detail = f"{prefix}: " + "；".join(unique_reasons[:6]) + "；" + main_detail
    else:
        gate_detail = f"{prefix}: {main_detail}；{worst_detail}"

    report = {
        "schema_version": "portfolio_net_marginal_v1",
        "evidence_status": "offline_scenario_only",
        "gate_mode": mode,
        "pool": base_report["pool"],
        "combined": base_report["combined"],
        "candidate_standalone": base_report["candidate_standalone"],
        "marginal": base_report["marginal"],
        "subperiods": base_report["subperiods"],
        "worst_subperiod": base_report["worst_subperiod"],
        "cost_scenarios": scenario_reports,
        "direction": direction_report,
        "coverage": coverage,
        "constraints": constraints,
        "gate": {
            "passed": gate_passed,
            "status": "passed" if gate_passed else "failed",
            "mode": mode,
            "failure_class": _classify_portfolio_gate_failure(
                unique_reasons, mode, constraints
            ),
            "reasons": unique_reasons,
            "detail": gate_detail,
        },
    }
    return _json_safe(report)


def run_capacity_curve(
    panel: pd.DataFrame,
    benchmark_returns: pd.Series,
    *,
    aum_levels: Sequence[float] = (1e8, 5e8, 1e9, 5e9),
    max_participation: float = 0.10,
    cost_bps: float = PORTFOLIO_GATE_COST_BPS[0],
    top_k: int = PORTFOLIO_GATE_TOP_K,
    max_position_weight: float = PORTFOLIO_GATE_MAX_POSITION_WEIGHT,
    max_industry_weight: float = PORTFOLIO_GATE_MAX_INDUSTRY_WEIGHT,
    rebalance_days: int = 5,
    impact_coeff_bps: float = 10.0,
    qlib_data_dir: Optional[Path | str] = None,
    annualization_factor: float = 252.0,
) -> dict:
    """复用可实施多头模拟器生成资金规模与参与率情景曲线。

    入参:
        panel/benchmark_returns: 组合面板与基准收益。
        aum_levels: 资金规模情景；不得据此宣称真实容量上限。
        max_participation/cost_bps/impact_coeff_bps: 参与率上限、成本与冲击假设。
        top_k/max_position_weight/max_industry_weight/rebalance_days: 固定交易规则。
        qlib_data_dir: 可选 qlib_data 根目录，透传给共享 A 股资格掩码。
        annualization_factor: 期数年化因子；5 日调仓面板应传 252/5。
    出参:
        evidence_status、assumptions 与 rows；每行报告净收益、换手和约束违约。
    边界:
        资金规模只改变参与率/冲击与成交比例，不改变信号或约束；结果仅供离线情景比较。
    异常:
        aum_levels 为空或参数非法时抛出 ValueError。
    """
    levels = sorted(float(x) for x in aum_levels)
    if not levels or any(not np.isfinite(x) or x < 0.0 for x in levels):
        raise ValueError("aum_levels 必须包含非负有限资金规模")
    rows = []
    for aum in levels:
        cap = simulate_long_only(
            panel,
            benchmark_returns,
            top_k=top_k,
            max_position_weight=max_position_weight,
            max_industry_weight=max_industry_weight,
            rebalance_days=rebalance_days,
            cost_bps=cost_bps,
            aum=aum,
            max_participation=max_participation,
            impact_coeff_bps=impact_coeff_bps,
            qlib_data_dir=qlib_data_dir,
            annualization_factor=annualization_factor,
        )
        rows.append({
            "aum": aum,
            "aum_label": f"{aum / 1e8:g}亿",
            "net_return": cap["net_return"],
            "net_excess_return": cap["net_excess_return"],
            "net_sharpe": cap["net_sharpe"],
            "turnover": cap["turnover"],
            "participation_violations": cap["participation_violations"],
            "max_participation": cap["max_participation"],
            "unfilled_orders": cap["unfilled_orders"],
            "constraint_violations": (
                cap["weight_violations"] + cap["industry_violations"]
            ),
        })
    return {
        "schema_version": "capacity_curve_v1",
        "evidence_status": "offline_scenario_only",
        "assumptions": {
            "cost_bps": float(cost_bps),
            "max_participation": float(max_participation),
            "impact_coeff_bps": float(impact_coeff_bps),
            "top_k": int(top_k),
            "max_position_weight": float(max_position_weight),
            "max_industry_weight": float(max_industry_weight),
            "rebalance_days": int(rebalance_days),
            "annualization_factor": float(annualization_factor),
        },
        "rows": rows,
        "note": "仅为基于给定流动性与参与率假设的离线情景，不构成真实容量结论",
    }


def run_implementable_study(
    panel: pd.DataFrame,
    benchmark_returns: pd.Series,
    *,
    top_k: int = PORTFOLIO_GATE_TOP_K,
    max_position_weight: float = PORTFOLIO_GATE_MAX_POSITION_WEIGHT,
    max_industry_weight: float = PORTFOLIO_GATE_MAX_INDUSTRY_WEIGHT,
    rebalance_days: int = 5,
    cost_bps_scenarios: Sequence[float] = PORTFOLIO_GATE_COST_BPS,
    aum_levels: Sequence[float] = (1e8, 5e8, 1e9, 5e9),
    max_participation: float = 0.10,
    impact_coeff_bps: float = 10.0,
    qlib_data_dir: Optional[Path | str] = None,
    annualization_factor: float = 252.0,
) -> dict:
    """运行阶段 1 的可实施多头、独立研究多空与容量情景报告。

    入参:
        panel/benchmark_returns: 与 simulate_long_only 一致。
        cost_bps_scenarios: 完整往返成本情景，至少包含 25/50bp 等档位。
        aum_levels: 资金规模情景；结果仅为离线情景，不输出无依据容量结论。
        qlib_data_dir: 可选 qlib_data 根目录，透传给共享 A 股资格掩码。
        annualization_factor: 期数年化因子；5 日调仓面板应传 252/5。
    出参:
        long_only: {成本档位: 指标}；
        long_short_research: 与可实施多头分开的现有分层多空指标；
        capacity_curve: 同成本/参与率模型下的资金规模曲线。
    边界:
        研究多空使用多空两腿成本模型，拒绝与可实施多头混写为同一结论。
    异常:
        任一必需输入缺失或成本/参与率非法时抛出 ValueError。
    """
    scenarios = tuple(float(x) for x in cost_bps_scenarios)
    if not scenarios:
        raise ValueError("至少需要一个成本情景")
    long_only: dict[str, dict] = {}
    for c_bps in scenarios:
        long_only[f"{c_bps:g}bp"] = simulate_long_only(
            panel,
            benchmark_returns,
            top_k=top_k,
            max_position_weight=max_position_weight,
            max_industry_weight=max_industry_weight,
            rebalance_days=rebalance_days,
            cost_bps=c_bps,
            qlib_data_dir=qlib_data_dir,
            annualization_factor=annualization_factor,
        )

    flat = panel.reset_index()
    q_df = quantile_returns(flat, "score", "ret", quantiles=2)
    ls_cost = TransactionCostModel.from_leg_round_trip_bps(25.0)
    ls_df = long_short_returns(q_df, 1, 0, cost_model=ls_cost) if not q_df.empty else pd.DataFrame()
    if ls_df.empty:
        raise ValueError("研究多空分层样本不足")
    ls_stats = calc_ls_stats(
        ls_df,
        annual_factor=float(annualization_factor),
        label_horizon=1,
    )
    ls_stats.pop("cumulative", None)

    capacity = run_capacity_curve(
        panel,
        benchmark_returns,
        aum_levels=aum_levels,
        max_participation=max_participation,
        cost_bps=25.0,
        top_k=top_k,
        max_position_weight=max_position_weight,
        max_industry_weight=max_industry_weight,
        rebalance_days=rebalance_days,
        impact_coeff_bps=impact_coeff_bps,
        qlib_data_dir=qlib_data_dir,
        annualization_factor=annualization_factor,
    )
    return {
        "long_only": long_only,
        "long_short_research": {
            "reported_separately": True,
            "cost_model_bps": 25.0,
            "metrics": ls_stats,
        },
        "capacity_curve": capacity["rows"],
        "capacity_evidence_status": capacity["evidence_status"],
        "constraints": {
            "top_k": int(top_k),
            "max_position_weight": float(max_position_weight),
            "max_industry_weight": float(max_industry_weight),
            "max_participation": float(max_participation),
            "impact_coeff_bps": float(impact_coeff_bps),
            "annualization_factor": float(annualization_factor),
        },
    }
