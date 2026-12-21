"""NautilusTrader 2.x 侧策略：完整对齐 Qlibworks 的 EnhancedQlibStrategy。

该文件由 Nautilus 环境（Python 3.13 venv）独立执行，不依赖 qlib / qlworks，
输入输出全部通过 parquet + JSON 与本仓库的 Qlib 侧（Python 3.12）桥接。

成交语义说明（实测 NautilusTrader 2.0.0rc10 日线 bar）：
- 在 on_bar 内提交的市价单，按「当根 bar 的收盘价」立即成交；
- 订单无法按「下一根 bar 的开盘价」成交（日线 bar 不含开盘撮合窗口）。
因此本策略采用「当日收盘决策 → 当日收盘价成交」口径，与 Backtrader 的
「当日收盘决策 → 次日开盘成交」相差一个执行时点，其余选股/风控逻辑逐条对齐。

实现要点：
- 每个交易日的调仓/补仓/风控计划在当日第一根 bar 到达时一次性计算（截面排序），
  再在每只标的自己的 bar 上执行，保证成交价均为该标的当日收盘价；
- 预热期（SMA20 / ATR 未满窗）内不产生动作，对齐 Backtrader「指标未热身不调用 next()」；
- ATR（Wilder 平滑）与 20 日均量在初始化时由行情矩阵预计算，口径与 Backtrader
  的 ATR/SMA(20) 一致；
- 费用模型：买入=佣金；卖出=佣金+印花税（与原 AShareCommission 对齐）；
- 滑点模型：``PercentSlippageFillModel`` 在 bar 撮合时把买入价上移、卖出价下移
  ``slippage_perc``（默认 0.1%），复刻 Backtrader ``set_slippage_perc``；价格按
  最小报价精度就近取整并保证方向不利，低价股的实际滑点可能略大于目标比例。
"""
from __future__ import annotations

import math
from datetime import date

import numpy as np
import pandas as pd

from nautilus_trader.execution import FeeModel, FillModel
from nautilus_trader.model import (
    Bar,
    BarType,
    BookOrder,
    BookType,
    Currency,
    InstrumentId,
    Money,
    OmsType,
    OrderBook,
    OrderSide,
    OrderType,
    Price,
    Quantity,
    StrategyId,
    Venue,
)
from nautilus_trader.trading import Strategy, StrategyConfig


class AShareFeeModel(FeeModel):
    """A 股费用模型（与 Backtrader AShareCommission 对齐，无最低佣金）。

    买入：成交额 × commission；卖出：成交额 × (commission + stamp_duty)。
    """

    def __new__(cls, *args, **kwargs):  # noqa: D102 - Rust 基类 __new__ 不接受自定义参数
        return super().__new__(cls)

    def __init__(self, commission: float = 0.0003, stamp_duty: float = 0.0005) -> None:
        self.commission = float(commission)
        self.stamp_duty = float(stamp_duty)

    def get_commission(self, order, fill_quantity, fill_px, instrument) -> Money:
        notional = float(fill_px) * float(fill_quantity)
        fee = notional * self.commission
        if getattr(order, "side", None) == OrderSide.SELL:
            fee += notional * self.stamp_duty
        return Money(fee, instrument.quote_currency)


class PercentSlippageFillModel(FillModel):
    """按比例滑点的成交模型（复刻 Backtrader ``set_slippage_perc``）。

    原理：日线 bar 撮合时，Nautilus 会把 bar 收盘价作为最优买卖价传给成交模型；
    本模型返回一个单档合成订单簿，把买入价上移、卖出价下移 ``slippage_perc``，
    撮合引擎即按该价格成交，现金/成本/平仓盈亏全部反映滑点。

    入参:
        slippage_perc: 滑点比例，0.001 表示 0.1%
        size: 合成档位数量（足够大以避免部分成交；真实成交量限制由策略层处理）
    边界:
        - ``slippage_perc <= 0`` 或非市价单时返回 None，走 Nautilus 默认撮合；
        - 价格按 instrument.price_precision（A 股 2 位）就近取整，仅强制方向不利
          （不足 1 个 tick 时跳到相邻 tick），尽量贴近 Backtrader 的无取整口径；
          低价股（0.1% 不足 0.01 元）实际滑点为一档，略大于目标比例；
        - 无法拿到参考价（best_bid/best_ask 缺失）时退回默认撮合。
    """

    def __init__(self, slippage_perc: float = 0.001, size: int = 10**12) -> None:
        super().__init__()
        self.slippage_perc = float(slippage_perc)
        self.size = int(size)
        self._seq = 0

    def get_orderbook_for_fill_simulation(self, instrument, order, best_bid=None, best_ask=None):
        if self.slippage_perc <= 0:
            return None
        if getattr(order, "order_type", None) != OrderType.MARKET:
            return None
        is_buy = order.side == OrderSide.BUY
        ref = best_ask if is_buy else best_bid
        if ref is None:
            return None
        ref_px = float(ref)
        precision = int(instrument.price_precision)
        tick = float(instrument.price_increment)
        px = ref_px * (1.0 + self.slippage_perc) if is_buy else ref_px * (1.0 - self.slippage_perc)
        px = round(round(px / tick) * tick, precision)
        # 低价股的 0.1% 可能不足 1 个 tick，此时强制挪一档，保证方向不利
        if is_buy and px <= ref_px:
            px = round(ref_px + tick, precision)
        elif not is_buy and px >= ref_px:
            px = round(ref_px - tick, precision)
        level_side = OrderSide.SELL if is_buy else OrderSide.BUY
        book = OrderBook(instrument.id, BookType.L1_MBP)
        self._seq += 1
        book.add(
            BookOrder(level_side, Price.from_str(f"{px:.{precision}f}"), Quantity.from_int(self.size), 1),
            0, self._seq, 0,
        )
        return book


def _wilder_atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int) -> pd.Series:
    """Wilder ATR（首值取前 period 个 TR 的均值，之后 alpha=1/period），对齐 Backtrader。"""
    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low).abs(),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    values = tr.to_numpy(dtype="float64")
    out = np.full(len(values), np.nan)
    if len(values) < period:
        return pd.Series(out, index=tr.index)
    seed = np.nanmean(values[:period])
    out[period - 1] = seed
    prev = seed
    for i in range(period, len(values)):
        v = values[i]
        if not math.isfinite(v):
            v = prev
        prev = prev + (v - prev) / period
        out[i] = prev
    return pd.Series(out, index=tr.index)


def _money_float(money) -> float:
    """Money → float，兼容 Rust 侧不同版本的方法名。"""
    if money is None:
        return 0.0
    if hasattr(money, "as_double"):
        return float(money.as_double())
    return float(money)


class EnhancedQlibNautilusStrategy(Strategy):
    """截面选股 + 定期调仓 + ATR 止损 + 移动止盈的日频组合策略（Nautilus 版）。

    参数与 EnhancedQlibStrategy.params 一一对应，保持默认值一致。
    """

    def __new__(cls, *args, **kwargs):  # noqa: D102 - 绕过 Rust 基类 __new__
        return super().__new__(cls)

    def __init__(
        self,
        instrument_ids: list[InstrumentId],
        bar_types: list[BarType],
        bars_df: pd.DataFrame,
        scores_df: pd.DataFrame,
        venue_name: str = "ASHARE",
        currency_code: str = "CNY",
        top_k: int = 10,
        score_threshold: float = 0.7,
        rebalance_days: int = 5,
        buy_pct: float = 0.95,
        log_enabled: bool = True,
        use_risk_control: bool = True,
        stop_type: str = "ATR",
        stop_loss_pct: float = 0.05,
        atr_period: int = 14,
        atr_multiplier: float = 2.0,
        trailing_stop: bool = True,
        trailing_start_pct: float = 0.10,
        trailing_callback_pct: float = 0.02,
        take_profit_pct: float = 1.0,
        volume_limit_pct: float = 0.10,
        rebalance_signal_weekday: int = 1,
        buy_weekday: int = 2,
        **_ignored,
    ) -> None:
        config = StrategyConfig(
            strategy_id=StrategyId("EnhancedQlibNautilus-001"),
            order_id_tag="001",
            oms_type=OmsType.NETTING,
        )
        super().__init__(config)

        self._venue = Venue(venue_name)
        self._cny = Currency.from_str(currency_code)
        self._instrument_ids = list(instrument_ids)
        self._bar_types = list(bar_types)
        self._iid_by_code = {str(iid.symbol.value): iid for iid in self._instrument_ids}

        self._p = dict(
            top_k=int(top_k),
            score_threshold=float(score_threshold),
            rebalance_days=int(rebalance_days),
            buy_pct=float(buy_pct),
            log_enabled=bool(log_enabled),
            use_risk_control=bool(use_risk_control),
            stop_type=str(stop_type),
            stop_loss_pct=float(stop_loss_pct),
            atr_period=int(atr_period),
            atr_multiplier=float(atr_multiplier),
            trailing_stop=bool(trailing_stop),
            trailing_start_pct=float(trailing_start_pct),
            trailing_callback_pct=float(trailing_callback_pct),
            take_profit_pct=float(take_profit_pct),
            volume_limit_pct=float(volume_limit_pct),
            rebalance_signal_weekday=int(rebalance_signal_weekday),
            buy_weekday=int(buy_weekday),
        )

        self._build_matrices(bars_df, scores_df)

        # 运行期状态
        self._days_since_rebalance = 0
        self._current_day: date | None = None
        self._day_count = 0                      # 已见交易日计数（用于指标预热对齐）
        # Backtrader 在指标未热身时不调用 next()：SMA(volume,20) 与 ATR(period) 决定预热期
        self._warmup = max(20, self._p["atr_period"] + 1) if self._p["use_risk_control"] else 20
        self._today_actions: dict[str, tuple[str, int, str]] = {}
        self._states: dict[str, dict] = {}       # 代码 -> 风控状态（对齐 trade_states）
        self._orders: list[dict] = []            # 成交记录（对齐 all_orders）
        self._final_equity: float = 0.0          # on_stop 时点账户总权益
        self._codes = list(self._close.keys())

    # ---------------------------------------------------------------- 数据准备
    def _build_matrices(self, bars_df: pd.DataFrame, scores_df: pd.DataFrame) -> None:
        """把行情/分数长表展开成 {code: Series(date→value)} 矩阵，并预算 ATR/均量。"""
        bars_df = bars_df.copy()
        bars_df["date"] = pd.to_datetime(bars_df["date"]).dt.date
        bars_df = bars_df.sort_values(["code", "date"])

        self._close: dict[str, pd.Series] = {}
        self._high: dict[str, pd.Series] = {}
        self._low: dict[str, pd.Series] = {}
        self._volume: dict[str, pd.Series] = {}
        self._prev_close: dict[str, pd.Series] = {}
        self._atr: dict[str, pd.Series] = {}
        self._vol_sma: dict[str, pd.Series] = {}

        period_atr = self._p["atr_period"]
        for code, grp in bars_df.groupby("code", sort=False):
            grp = grp.set_index("date")
            close = grp["close"].astype("float64")
            high = grp["high"].astype("float64")
            low = grp["low"].astype("float64")
            volume = grp["volume"].astype("float64")
            self._close[code] = close
            self._high[code] = high
            self._low[code] = low
            self._volume[code] = volume
            self._prev_close[code] = close.shift(1)
            self._atr[code] = _wilder_atr(high, low, close, period_atr)
            self._vol_sma[code] = volume.rolling(20, min_periods=20).mean()

        self._score: dict[str, pd.Series] = {}
        if not scores_df.empty:
            scores_df = scores_df.copy()
            scores_df["date"] = pd.to_datetime(scores_df["date"]).dt.date
            for code, grp in scores_df.groupby("code", sort=False):
                self._score[code] = grp.set_index("date")["score"].astype("float64")

    # ---------------------------------------------------------------- 工具方法
    def _log(self, msg: str) -> None:
        if self._p["log_enabled"]:
            print(f"{self._current_day or 'init'}, {msg}")

    @staticmethod
    def _value(store: dict[str, pd.Series], code: str, day: date) -> float:
        """取某代码某日的值，缺失返回 NaN。"""
        series = store.get(code)
        if series is None:
            return float("nan")
        value = series.get(day)
        return float("nan") if value is None else float(value)

    def _cash(self) -> float:
        account = self.portfolio.account(self._venue)
        return _money_float(account.balance_total(self._cny))

    def _positions(self) -> dict[str, float]:
        out = {}
        for code, iid in self._iid_by_code.items():
            pos = float(self.portfolio.net_position(iid) or 0.0)
            if abs(pos) > 1e-9:
                out[code] = pos
        return out

    def _atr_or_fallback(self, code: str, day: date, price: float) -> float:
        """ATR 兜底：数据异常或超过价格 20% 时退回价格的 5%（与原逻辑一致）。"""
        atr = self._value(self._atr, code, day)
        if not math.isfinite(atr) or atr > price * 0.2:
            return price * 0.05
        return atr

    # ---------------------------------------------------------------- 生命周期
    def on_start(self) -> None:
        for bar_type in self._bar_types:
            self.subscribe_bars(bar_type)
        self._log(f"[Nautilus] 策略启动 | 标的 {len(self._bar_types)} 只 | 参数 {self._p}")

    def on_bar(self, bar: Bar) -> None:
        ts = pd.Timestamp(bar.ts_event, unit="ns", tz="UTC").tz_convert("Asia/Shanghai")
        day = ts.date()
        if day != self._current_day:
            self._current_day = day
            self._day_count += 1
            # 预热期内不产生任何动作，与 Backtrader「指标未热身不调用 next()」一致
            if self._day_count < self._warmup:
                self._today_actions = {}
                return
            self._today_actions = self._build_daily_plan(day)

        code = str(bar.bar_type.instrument_id.symbol.value)
        action = self._today_actions.pop(code, None)
        if action is None:
            return
        side, qty, reason = action
        if qty < 100:
            return
        order = self.order_factory.market(
            instrument_id=self._iid_by_code[code],
            order_side=OrderSide.BUY if side == "buy" else OrderSide.SELL,
            quantity=Quantity.from_int(int(qty)),
        )
        self.submit_order(order)
        self._log(f"  [{code}] 提交{side} {qty} 股 | 原因: {reason}")

    def on_order_filled(self, event) -> None:
        code = str(event.instrument_id.symbol.value)
        price = float(event.last_px)
        qty = float(event.last_qty)
        is_buy = event.order_side == OrderSide.BUY
        commission = _money_float(getattr(event, "commission", None))
        account = self.portfolio.account(self._venue)
        cash = _money_float(account.balance_total(self._cny))
        equity_map = self.portfolio.equity(self._venue) or {}
        total_value = sum(_money_float(m) for m in equity_map.values())
        pos = float(self.portfolio.net_position(event.instrument_id) or 0.0)
        ts = pd.Timestamp(event.ts_event, unit="ns", tz="UTC").tz_convert("Asia/Shanghai")

        self._orders.append({
            "datetime": f"{ts.date()}T00:00:00",
            "type": "buy" if is_buy else "sell",
            "price": round(price, 4),
            "size": qty if is_buy else -qty,
            "comm": round(commission, 4),
            "value": round(price * qty, 4),
            "pos_size": round(pos, 4),
            "cash": round(cash, 2),
            "total_value": round(total_value, 2),
            "stock_code": code,
            "stock_name": code,
        })
        self._log(f"  [{code}] {'买入' if is_buy else '卖出'}成交 | 价格 {price:.4f} | 数量 {qty:.0f} | 手续费 {commission:.2f}")

        if is_buy:
            if code not in self._states or abs(pos - qty) < 1e-9:
                self._states[code] = self._new_state(code, price)
        else:
            if pos <= 1e-9:
                self._states.pop(code, None)

    def on_order_rejected(self, event) -> None:
        self._log(f"  [订单拒绝] {event.instrument_id} | {getattr(event, 'reason', '')}")

    def on_order_denied(self, event) -> None:
        self._log(f"  [订单拒绝] {event.instrument_id} | {getattr(event, 'reason', '')}")

    def on_stop(self) -> None:
        """回测结束：记录账户总权益（供入口脚本写中间结果）。"""
        equity_map = self.portfolio.equity(self._venue) or {}
        self._final_equity = sum(_money_float(money) for money in equity_map.values())
        self._log(f"[Nautilus] 回测结束 | 期末权益 {self._final_equity:.2f} | 成交 {len(self._orders)} 笔")

    def _new_state(self, code: str, entry_price: float) -> dict:
        """建立风控状态（对齐 Backtrader 买成交后的 trade_states 初始化）。"""
        stop_price = 0.0
        if self._p["use_risk_control"]:
            if self._p["stop_type"] == "ATR":
                atr = self._atr_or_fallback(code, self._current_day, entry_price)
                stop_price = max(entry_price - atr * self._p["atr_multiplier"], 0.01)
            else:
                stop_price = max(entry_price * (1.0 - self._p["stop_loss_pct"]), 0.01)
        return {
            "entry_price": entry_price,
            "max_high": entry_price,
            "stop_loss": stop_price,
            "tp_triggered": False,
            "armed": False,
        }

    # ---------------------------------------------------------------- 每日计划
    def _build_daily_plan(self, day: date) -> dict[str, tuple[str, int, str]]:
        """一次性计算当日全部动作：风控卖出 → 周三补仓 → 调仓卖出。

        返回 {code: (side, 数量, 原因)}；具体下单在各标的当日 bar 上执行。
        """
        plan: dict[str, tuple[str, int, str]] = {}
        positions = self._positions()

        if self._p["use_risk_control"]:
            self._plan_risk_control(day, positions, plan)

        if day.weekday() == self._p["buy_weekday"]:
            self._plan_buys(day, positions, plan)

        self._days_since_rebalance += 1
        if (
            self._days_since_rebalance >= self._p["rebalance_days"]
            and day.weekday() == self._p["rebalance_signal_weekday"]
        ):
            self._days_since_rebalance = 0
            self._plan_rebalance_sells(day, positions, plan)

        return plan

    def _plan_risk_control(self, day: date, positions: dict, plan: dict) -> None:
        """逐只检查止损/移动止盈，触发即计划当日收盘卖出。"""
        for code in list(self._states.keys()):
            pos = positions.get(code, 0.0)
            if pos <= 0:
                self._states.pop(code, None)
                continue
            state = self._states[code]
            close = self._value(self._close, code, day)
            high = self._value(self._high, code, day)
            low = self._value(self._low, code, day)
            if not math.isfinite(close) or close <= 0:
                continue
            entry = float(state["entry_price"])
            if not math.isfinite(entry) or entry <= 0:
                self._states.pop(code, None)
                continue
            if math.isfinite(high) and high > state["max_high"]:
                state["max_high"] = high

            if math.isfinite(low) and low <= state["stop_loss"]:
                plan[code] = ("sell", int(pos), "stop_loss")
                self._log(f"  !!! [{code}] 触发止损 | low {low:.4f} <= {state['stop_loss']:.4f}")
                self._states.pop(code, None)
                continue

            if not self._p["trailing_stop"]:
                continue
            profit = (close - entry) / entry
            max_high = float(state["max_high"])
            pullback = (max_high - close) / max_high if max_high > 0 else 0.0
            if profit > self._p["trailing_start_pct"]:
                state["armed"] = True
            if state["armed"] and pullback > self._p["trailing_callback_pct"] and not state["tp_triggered"]:
                take_pct = self._p["take_profit_pct"]
                if take_pct >= 1.0:
                    plan[code] = ("sell", int(pos), "take_profit")
                    self._log(f"  !!! [{code}] 触发100%止盈 | 回撤 {pullback*100:.1f}%")
                    self._states.pop(code, None)
                    continue
                sell_qty = int((pos * take_pct) // 100 * 100)
                if sell_qty >= 100:
                    plan[code] = ("sell", sell_qty, "take_profit_part")
                state["tp_triggered"] = True
                if self._p["stop_type"] == "ATR":
                    atr = self._atr_or_fallback(code, day, close)
                    new_stop = max(close - atr * self._p["atr_multiplier"], 0.01)
                else:
                    new_stop = max(entry, 0.01)
                state["stop_loss"] = max(float(state["stop_loss"]), new_stop)
                self._log(f"  !!! [{code}] 触发部分止盈 | 新止损 {state['stop_loss']:.4f}")

    def _plan_buys(self, day: date, positions: dict, plan: dict) -> None:
        """周三补仓：按当日分数重选，预算递减追踪 + 整手 + 量能限制 + 涨停不买。"""
        held = [c for c, p in positions.items() if p > 0]
        buy_count = max(self._p["top_k"] - len(held), 0)
        if buy_count <= 0:
            return

        candidates = []
        for code in self._codes:
            if positions.get(code, 0.0) > 0:
                continue
            score = self._value(self._score, code, day)
            close = self._value(self._close, code, day)
            if math.isfinite(score) and score > self._p["score_threshold"] and close > 0.01:
                candidates.append((score, code))
        candidates.sort(reverse=True)
        candidates = [code for _, code in candidates[:buy_count]]
        if not candidates:
            self._log("周三补仓买入完成: 无候选股")
            return

        remaining_budget = self._cash() * self._p["buy_pct"]
        remaining_count = len(candidates)
        buy_names = []

        for code in candidates:
            close = self._value(self._close, code, day)
            if not math.isfinite(close) or close <= 0.01:
                remaining_count -= 1
                continue
            # 当日无 bar 视为停牌：按成交量限制口径跳过
            if not self._has_bar(code, day):
                remaining_count -= 1
                continue
            prev_close = self._value(self._prev_close, code, day)
            if math.isfinite(prev_close) and prev_close > 0.01:
                if close / prev_close - 1 >= 0.0955:
                    self._log(f"  [风控] {code} 涨停，跳过补仓")
                    remaining_count -= 1
                    continue

            per_stock = remaining_budget / remaining_count if remaining_count > 0 else 0.0
            if per_stock < 100 * close:
                remaining_count -= 1
                continue
            target_shares = int((per_stock / close) // 100 * 100)
            if target_shares > 1e9:
                remaining_count -= 1
                continue

            sma_vol = self._value(self._vol_sma, code, day)
            day_vol = self._value(self._volume, code, day)
            daily_volume = sma_vol if (math.isfinite(sma_vol) and sma_vol > 0) else day_vol
            if math.isfinite(daily_volume) and daily_volume > 0:
                cap = int(daily_volume * self._p["volume_limit_pct"] // 100 * 100)
                if cap < 100:
                    remaining_count -= 1
                    continue
                if target_shares > cap:
                    self._log(f"  [缩容买入] {code} {target_shares} → {cap}（量能限制）")
                    target_shares = cap

            if target_shares >= 100:
                plan[code] = ("buy", target_shares, "rebalance_buy")
                remaining_budget -= target_shares * close
                buy_names.append(code)
            remaining_count -= 1

        self._log(f"周三补仓买入完成: {buy_names} | 使用预算 {self._p['buy_pct']*self._cash() - remaining_budget:.0f}")

    def _plan_rebalance_sells(self, day: date, positions: dict, plan: dict) -> None:
        """调仓信号日：卖出跌出 Top-K 的持仓（跌停不卖）。"""
        scored = []
        for code in self._codes:
            score = self._value(self._score, code, day)
            close = self._value(self._close, code, day)
            if math.isfinite(score) and close > 0.01 and score > self._p["score_threshold"]:
                scored.append((score, code))
        scored.sort(reverse=True)
        top_names = [code for _, code in scored[: self._p["top_k"]]]
        top_set = set(top_names)

        held = [c for c, p in positions.items() if p > 0]
        to_sell = [c for c in held if c not in top_set]
        for code in to_sell:
            if code in plan:
                continue
            close = self._value(self._close, code, day)
            prev_close = self._value(self._prev_close, code, day)
            if math.isfinite(prev_close) and prev_close > 0.01:
                if close / prev_close - 1 <= -0.0955:
                    self._log(f"  [风控] {code} 跌停，暂缓平仓")
                    continue
            plan[code] = ("sell", int(positions[code]), "rebalance_sell")

        self._log(
            f"调仓完成. Top{self._p['top_k']}: {top_names} | 卖出 {len(to_sell)} 只 | "
            f"当前持仓 {len(held)} 只"
        )

    def _has_bar(self, code: str, day: date) -> bool:
        series = self._close.get(code)
        return series is not None and day in series.index

    # ---------------------------------------------------------------- 对外数据
    def get_orders(self) -> list[dict]:
        """返回按成交时间排序的订单记录（供入口脚本落盘）。"""
        return list(self._orders)
