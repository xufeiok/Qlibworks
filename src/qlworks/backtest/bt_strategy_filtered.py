"""增强版截面策略的「个股入场过滤」变体。

在父类 EnhancedQlibStrategy（周频截面选股 + ATR 风控）基础上，追加两层
调仓买入前的个股级过滤，只有全部满足的候选才真正买入：

  1) 均线多头排列：MA5 > MA10 > MA20（周期可调）；
  2) 近 30 个交易日跑赢对应板块：个股 30 日涨幅 > 所属行业等权平均 30 日涨幅。

设计要点：
- 只在「调仓买入执行日」评估并买入；非调仓日（含止损缺口）不再补仓，
  由 buy_only_on_rebalance 控制（默认 True）。
- 先由父类按当日分数取计划买入名单，再逐只过滤；不通过的直接不买，
  不向下顺延回补（严格只买通过过滤的候选）。

输入/输出：
- 依赖父类提供的数据源（含 score 线）与 ATR 风控逻辑；
- 板块 30 日等权收益 sector_ret30 与个股->行业映射 industry_map 由脚本预计算后传入。
"""

import numpy as np
import pandas as pd
import backtrader as bt

from qlworks.backtest.bt_strategy import EnhancedQlibStrategy


class EnhancedQlibStrategyFiltered(EnhancedQlibStrategy):
    """在周频截面调仓基础上，叠加“均线多头排列 + 跑赢板块”的个股入场过滤。

    边界与异常：
    - 历史长度不足（< ma_long+1 或 < rs_window+1）视为不通过；
    - 板块数据缺失（无行业或无板块收益）时，跳过该条板块约束，避免误杀；
    - 过滤后不足的仓位不补，非调仓日不补仓。
    """

    params = dict(
        # —— 入场过滤：均线多头排列 ——
        use_ma_align=True,
        ma_short=5,
        ma_mid=10,
        ma_long=20,
        # —— 入场过滤：近 N 日跑赢板块 ——
        use_sector_rs=True,
        rs_window=30,
        # 脚本预计算：DatetimeIndex × 行业列 的板块 30 日等权收益
        sector_ret30=None,
        # 脚本预计算：{个股代码: 行业}
        industry_map=None,
        # —— 买入时序：仅调仓日买入，非调仓日不补仓 ——
        buy_only_on_rebalance=True,
    )

    def __init__(self):
        super().__init__()
        # 每只候选股分别计算短/中/长均线
        self.mas = {}
        for d in self.instruments:
            self.mas[d] = (
                bt.indicators.SMA(d.close, period=self.p.ma_short),
                bt.indicators.SMA(d.close, period=self.p.ma_mid),
                bt.indicators.SMA(d.close, period=self.p.ma_long),
            )
        # 是否已被“调仓信号”武装；只有武装后才允许买入
        self._rebalance_buy_armed = False

    # ------------------------------------------------------------------
    # 买入时序控制
    # ------------------------------------------------------------------
    def rebalance(self):
        """调仓信号日（周二）：父类执行卖出并规划补仓数量，同时武装买入。"""
        super().rebalance()
        self._rebalance_buy_armed = True

    def _execute_pending_buys(self):
        """仅当被调仓信号武装时才买入；非调仓日（如止损造成的缺口）不补仓。"""
        if self.p.buy_only_on_rebalance and not self._rebalance_buy_armed:
            return
        super()._execute_pending_buys()
        self._rebalance_buy_armed = False

    # ------------------------------------------------------------------
    # 候选过滤
    # ------------------------------------------------------------------
    def _select_pending_buy_candidates(self, buy_count):
        """先取计划买入名单（父类按当日分数前 buy_count），再逐只过滤，不回头补位。"""
        planned = super()._select_pending_buy_candidates(buy_count)
        if not planned:
            return []
        passed = [d for d in planned if self._pass_entry_filters(d)]
        if len(passed) < len(planned):
            self.log(f"[入场过滤] 计划买入 {len(planned)} 只 -> 通过 {len(passed)} 只")
        return passed

    def _pass_entry_filters(self, d):
        """所有启用的过滤条件必须同时满足。"""
        if self.p.use_ma_align and not self._pass_ma_align(d):
            return False
        if self.p.use_sector_rs and not self._pass_sector_rs(d):
            return False
        return True

    def _pass_ma_align(self, d):
        """均线多头排列：MA_short > MA_mid > MA_long，且三条均线均有效。"""
        if len(d) < self.p.ma_long + 1:
            return False
        ma_s, ma_m, ma_l = self.mas[d]
        a, b, c = ma_s[0], ma_m[0], ma_l[0]
        if not (np.isfinite(a) and np.isfinite(b) and np.isfinite(c)):
            return False
        return a > b > c

    def _pass_sector_rs(self, d):
        """近 rs_window 个交易日，个股涨幅需高于所属板块等权平均涨幅。"""
        w = self.p.rs_window
        if len(d) < w + 1:
            return False
        c0, cn = d.close[0], d.close[-w]
        if not (np.isfinite(c0) and np.isfinite(cn)) or c0 <= 0.01 or cn <= 0.01:
            return False
        stock_ret = c0 / cn - 1.0
        industry = self._industry_of(d._name)
        sector_ret = self._sector_ret_of(industry)
        if sector_ret is None:
            # 板块数据缺失时不做该约束，避免因数据缺口误杀
            return True
        return stock_ret > sector_ret

    def _industry_of(self, name):
        """按个股代码取行业；兼容大小写不同写法。"""
        m = self.p.industry_map
        if not m:
            return None
        return m.get(name) or m.get(name.lower()) or m.get(name.upper())

    def _sector_ret_of(self, industry):
        """取当前交易日该行业的板块 30 日等权收益；取不到返回 None。"""
        df = self.p.sector_ret30
        if df is None or industry is None:
            return None
        ts = pd.Timestamp(self.datas[0].datetime.date(0))
        try:
            if ts in df.index and industry in df.columns:
                v = df.at[ts, industry]
                return None if pd.isna(v) else float(v)
        except Exception:
            return None
        return None
