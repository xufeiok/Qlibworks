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
from qlworks.pipeline_config import TransactionCostModel


_REQUIRED_COLUMNS = (
    "score",
    "ret",
    "industry",
    "amount",
    "volume",
)


def _normalise_panel(
    panel: pd.DataFrame,
    benchmark_returns: pd.Series,
    *,
    qlib_data_dir: Optional[Path | str] = None,
) -> tuple[pd.DataFrame, pd.Series, list[str]]:
    """校验并规范化组合输入，缺失必需列时 fail-closed。

    入参:
        panel: (datetime, instrument) MultiIndex 面板，必须含
            score/ret/industry/amount/volume。
        benchmark_returns: 与面板日期一致的基准收益序列。
        qlib_data_dir: 可选 qlib_data 根目录；提供时加载共享 ST/IPO/退市状态。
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
    shared_mask = build_ashare_mask(
        frame,
        data_dir=Path(qlib_data_dir) if qlib_data_dir is not None else None,
    )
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
    top_k: int = 10,
    max_position_weight: float = 0.10,
    max_industry_weight: float = 0.30,
    rebalance_days: int = 5,
    cost_model: Optional[TransactionCostModel] = None,
    cost_bps: float = 25.0,
    aum: Optional[float] = None,
    max_participation: Optional[float] = None,
    impact_coeff_bps: float = 0.0,
    qlib_data_dir: Optional[Path | str] = None,
) -> dict:
    """模拟受 A 股约束的可实施多头组合。

    入参:
        panel: 含 score/ret/industry/amount/volume 及可选 suspended/limit_up/
            limit_down/change_pct/is_st/listed_days/delisted 的面板。
        benchmark_returns: 与组合日期一致的基准收益 Series。
        top_k/max_position_weight/max_industry_weight: 选股数与权重硬约束。
        rebalance_days: 调仓间隔交易日数；首日建仓。
        cost_model/cost_bps: 统一成本模型；默认按往返成本 bps 构造买卖对称模型。
        aum/max_participation/impact_coeff_bps: 资金规模、参与率上限和平方根冲击系数。
        qlib_data_dir: 可选 qlib_data 根目录；提供时复用共享 ST/IPO/退市资格掩码，
            省略时不读取真实数据文件。
    出参:
        可 JSON 序列化的多头组合指标、递延日数、未成交/违约统计与最终持仓。
    边界:
        - 停牌或跌停时不得卖出，原持仓递延；停牌或涨停时不得新增买入。
        - 约束按每次调仓后的实际可成交权重计算，避免把目标权重当成已成交。
        - 资金参与率超限时按比例缩量，并计入未成交与约束违约。
        - score_t 须在该期开始前已知，ret_t 为同持仓期 forward return；
          模块先按期初目标调仓，再计当期收益。若上游 ret 是收盘后已实现收益，
          调用方必须先移位，严禁把未来收益直接对齐到 score_t。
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

    model = (
        cost_model
        if cost_model is not None
        else TransactionCostModel.from_round_trip_cost_bps(float(cost_bps))
    )
    frame, bench, instruments = _normalise_panel(
        panel, benchmark_returns, qlib_data_dir=qlib_data_dir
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

    for di, dt in enumerate(dates):
        day = frame.xs(dt, level="datetime").reindex(all_inst)
        returns = day["ret"].fillna(0.0).to_numpy(dtype=float)
        cost_rate = 0.0
        buy_weight = 0.0
        sell_weight = 0.0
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
            valid_scores = (
                scores.where(eligible)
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
            impact_cost = 0.0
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

        # score_t 在期初形成目标权重，ret_t 为该期 forward return；
        # 先执行调仓再计收益，避免漏掉与当期信号对齐的首期收益。
        deferred_holding_days += sum(
            1 for name in deferred_sell_names
            if float(weights.get(name, 0.0)) > 1e-12
        )
        unfilled_orders += len(day_unfilled_names)
        w_vec = weights.to_numpy(dtype=float)
        gross_ret = float(np.dot(w_vec, returns)) if len(w_vec) else 0.0
        net_ret = gross_ret - cost_rate
        if abs(1.0 + gross_ret) > 1e-12 and weights.sum() > 0.0:
            weights = (
                weights * (1.0 + pd.Series(returns, index=all_inst))
                / (1.0 + gross_ret)
            )
        bench_ret = float(bench.loc[dt])
        rows.append({
            "datetime": dt,
            "gross_return": gross_ret,
            "benchmark_return": bench_ret,
            "net_return": net_ret,
            "cost": cost_rate,
            "buy_weight": buy_weight,
            "sell_weight": sell_weight,
            "turnover": 0.5 * (buy_weight + sell_weight),
            "deferred_holdings": sum(
                1 for name in deferred_sell_names
                if float(weights.get(name, 0.0)) > 1e-12
            ),
            "unfilled_orders": len(day_unfilled_names),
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
        float(net.mean() / net.std(ddof=1) * math.sqrt(252.0))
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
        "annualized_net_return": float(net.mean() * 252.0) if len(net) else 0.0,
        "annualized_net_excess": float(excess_daily.mean() * 252.0) if len(net) else 0.0,
        "net_sharpe": sharpe,
        "max_drawdown": float(drawdown.min()) if len(drawdown) else 0.0,
        "turnover": float(daily["turnover"].mean()) if len(daily) else 0.0,
        "total_cost_rate": float(daily["cost"].sum()),
        "cost_bps": float(model.round_trip_per_leg_bps),
        "max_single_weight": float(max_single_weight),
        "max_industry_weight": float(max_industry_weight_seen),
        "weight_violations": int(weight_violations),
        "industry_violations": int(industry_violations),
        "deferred_holding_days": int(deferred_holding_days),
        "unfilled_orders": int(unfilled_orders),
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


def run_capacity_curve(
    panel: pd.DataFrame,
    benchmark_returns: pd.Series,
    *,
    aum_levels: Sequence[float] = (1e8, 5e8, 1e9, 5e9),
    max_participation: float = 0.10,
    cost_bps: float = 25.0,
    top_k: int = 10,
    max_position_weight: float = 0.10,
    max_industry_weight: float = 0.30,
    rebalance_days: int = 5,
    impact_coeff_bps: float = 10.0,
    qlib_data_dir: Optional[Path | str] = None,
) -> dict:
    """复用可实施多头模拟器生成资金规模与参与率情景曲线。

    入参:
        panel/benchmark_returns: 组合面板与基准收益。
        aum_levels: 资金规模情景；不得据此宣称真实容量上限。
        max_participation/cost_bps/impact_coeff_bps: 参与率上限、成本与冲击假设。
        top_k/max_position_weight/max_industry_weight/rebalance_days: 固定交易规则。
        qlib_data_dir: 可选 qlib_data 根目录，透传给共享 A 股资格掩码。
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
        },
        "rows": rows,
        "note": "仅为基于给定流动性与参与率假设的离线情景，不构成真实容量结论",
    }


def run_implementable_study(
    panel: pd.DataFrame,
    benchmark_returns: pd.Series,
    *,
    top_k: int = 10,
    max_position_weight: float = 0.10,
    max_industry_weight: float = 0.30,
    rebalance_days: int = 5,
    cost_bps_scenarios: Sequence[float] = (25.0, 50.0),
    aum_levels: Sequence[float] = (1e8, 5e8, 1e9, 5e9),
    max_participation: float = 0.10,
    impact_coeff_bps: float = 10.0,
    qlib_data_dir: Optional[Path | str] = None,
) -> dict:
    """运行阶段 1 的可实施多头、独立研究多空与容量情景报告。

    入参:
        panel/benchmark_returns: 与 simulate_long_only 一致。
        cost_bps_scenarios: 完整往返成本情景，至少包含 25/50bp 等档位。
        aum_levels: 资金规模情景；结果仅为离线情景，不输出无依据容量结论。
        qlib_data_dir: 可选 qlib_data 根目录，透传给共享 A 股资格掩码。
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
        )

    flat = panel.reset_index()
    q_df = quantile_returns(flat, "score", "ret", quantiles=2)
    ls_cost = TransactionCostModel.from_leg_round_trip_bps(25.0)
    ls_df = long_short_returns(q_df, 1, 0, cost_model=ls_cost) if not q_df.empty else pd.DataFrame()
    if ls_df.empty:
        raise ValueError("研究多空分层样本不足")
    ls_stats = calc_ls_stats(ls_df, annual_factor=252.0, label_horizon=1)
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
        },
    }
