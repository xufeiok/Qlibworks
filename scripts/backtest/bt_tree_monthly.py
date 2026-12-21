"""LightGBM 树模型回测 —— 月度调仓版（20 个交易日一调）。

在 bt_tree_filtered.py 基础上，把调仓周期由 5 个交易日改为 20 个交易日（≈1 个自然月），
与训练端 LABEL_20D（T+1 开盘买入 / T+20 收盘卖出）对齐。

入场规则（月度口径）：
  1) 市场闸门（默认开启）：中证500 收盘 > MA120 才允许补仓，否则只卖不买；
  2) 原周频的两个个股硬过滤默认关闭（与月度反转/价值 alpha 方向冲突）：
     均线多头排列 MA5>MA10>MA20（--use-ma 开启）、
     近 30 日跑赢板块（--use-sector 开启）。

月度口径调整（依据持有周期放大阈值，避免月内被短周期波动反复止损、留下现金缺口）：
- 调仓周期 20 日：信号日周二、买入执行日周三开盘，天然对齐标签 T+1 建仓；
- ATR 止损倍数 2.0 → 3.0；
- 移动止盈启动 10% → 15%、回撤触发 2% → 8%。

约束：
- 市场闸门只作用于买入，卖出、止损止盈与调仓节奏不受影响；
- 只在调仓日买入，非调仓日（含止损造成的缺口）不补仓。

输入：
- 取 train_tree-doubao 最近一次运行的 score_tree.csv（MultiIndex[datetime, instrument] + score）；
- 行情来自 qlib 本地数据，基准为中证 500（SH000905）。
成果落盘：outputs/backtest_results/bt_tree_monthly/<生成时间>/backtest_result.json
"""

import os
import sys
import argparse
import pandas as pd
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../src")))

import qlib
from qlib.data import D
from qlworks.backtest.bt_runner import run_qlib_backtrader
from qlworks.backtest.bt_strategy_filtered import EnhancedQlibStrategyFiltered
from qlworks.backtest.industry import load_industry_map, load_industry_maps_pit, apply_industry_constraint_pit
from qlworks.config import QLIB_DATA_DIR, output_file, get_output_dir, CATEGORY_SELECTION, CATEGORY_BACKTEST


class MonthlyRegimeStrategy(EnhancedQlibStrategyFiltered):
    """月度调仓 + 市场闸门：指数站上均线才允许补仓。

    买入执行日（周三）先判断市场闸门，未通过则清空待买名单，只卖不买；
    卖出、止损止盈与调仓节奏完全不受影响。
    个股入场过滤沿用父类开关（use_ma_align / use_sector_rs），月度口径默认关闭。
    """

    params = dict(
        use_market_gate=True,
        market_gate=None,           # {pd.Timestamp: bool}，脚本预计算，缺省视为放行
        market_gate_ma=120,
        market_gate_index="SH000905",
    )

    def _execute_pending_buys(self):
        """闸门未通过时跳过本次买入，并解除调仓武装避免非调仓日补仓。"""
        if self.p.use_market_gate and self._rebalance_buy_armed and not self._market_gate_pass():
            self.pending_buy_count = 0
            self.pending_buy_names = []
            self._rebalance_buy_armed = False
            self.log(f"[市场闸门] {self.p.market_gate_index} 收盘未站上 MA{self.p.market_gate_ma}，本次不买入")
            return
        super()._execute_pending_buys()

    def _market_gate_pass(self):
        """取当前交易日的闸门状态；当日无闸门数据时放行，避免数据缺口导致停摆。"""
        gate = self.p.market_gate
        if not gate:
            return True
        dt = pd.Timestamp(self.datas[0].datetime.date(0))
        return bool(gate.get(dt, True))


# ==============================================================================
# [参数区] — 与 bt_tree_filtered.py 同口径，仅调仓周期与风控阈值按月频放大
# ==============================================================================

MODEL_NAME = "lgbm_tree_monthly"
MODEL_LABEL = "LightGBM树模型-月度调仓"
SCORE_FILE = "score_tree.csv"

# — 回测引擎参数（与 bt_tree_filtered.py 统一）—
INITIAL_CASH = 1000000.0
COMMISSION = 0.0005
SLIPPAGE = 0.001
STRATEGY_CLASS = MonthlyRegimeStrategy

# — 策略参数 —
TOP_K = 50
SCORE_THRESHOLD = 0.0
BUY_PCT = 0.95
REBALANCE_DAYS = 20          # 月度调仓：20 个交易日 ≈ 1 个自然月

# — 风控参数（按 20 日持有周期放宽）—
USE_RISK_CTRL = True
STOP_TYPE = "ATR"
STOP_LOSS_PCT = 0.05
ATR_PERIOD = 14
ATR_MULTIPLIER = 3.0         # 原 2.0：月度持有需容忍更大月内波动
TRAILING_STOP = True
TRAILING_START_PCT = 0.15    # 原 10%：月频目标收益更高，止盈起点上移
TRAILING_CALLBACK_PCT = 0.08  # 原 2%：避免月内正常回撤触发清仓
SCORE_DROP_THRESHOLD = 0.3

# — 行业敞口控制（默认开启，可用 --no-industry 关闭）—
INDUSTRY_NEUTRAL = True
MAX_PER_INDUSTRY = 4

# — 准入预过滤：top_k × buffer 只候选（top_k=50 时取 150 只，控制数据源数量）—
ADMISSION_BUFFER = 3

# — 市场闸门（默认开启，可用 --no-market-gate 关闭）—
MARKET_GATE_INDEX = "SH000905"   # 中证500
MARKET_GATE_MA = 120             # 收盘 > MA120 才允许补仓
MARKET_GATE_WARMUP_DAYS = 250    # 向前多加载的自然日，保证回测首日 MA 已有效

# — 个股入场过滤参数（默认关闭，--use-ma / --use-sector 开启）—
MA_SHORT, MA_MID, MA_LONG = 5, 10, 20
RS_WINDOW = 30

# ==============================================================================

# 读取最近一次训练产出的选股结果（当前为 label20d / low_freq 6 折运行）
SCORE_PATH = output_file(CATEGORY_SELECTION, "train_tree-doubao", SCORE_FILE)
# 回测结果目录在 main() 内创建，避免子进程导入本模块时重复生成时间戳目录

def _build_sector_ret30(instruments, industry_map, start_date, end_date, rs_window=30):
    """预计算板块 30 日等权收益。

    Args:
        instruments: 全量候选股票代码列表（准入预过滤前，避免只用高分股导致板块均值偏高）
        industry_map: {个股代码: 行业}
        start_date/end_date: 回测区间
        rs_window: 回看交易日数

    Returns:
        pd.DataFrame，index=datetime、columns=行业，值为该行业当日等权平均 30 日涨幅；
        数据缺失处为 NaN（策略端遇到 NaN 时跳过该条板块约束）。
    """
    close = D.features(list(instruments), ["$close"], start_time=start_date, end_time=end_date)
    if close.empty:
        return pd.DataFrame()
    close.columns = ["close"]
    close = close.reset_index()
    close["industry"] = close["instrument"].map(industry_map)
    close = close.dropna(subset=["industry"])
    if close.empty:
        return pd.DataFrame()

    pivot = close.pivot(index="datetime", columns="instrument", values="close")
    ret30 = pivot / pivot.shift(rs_window) - 1.0
    inst2ind = close.drop_duplicates("instrument").set_index("instrument")["industry"]
    # ret30.T: index=instrument, columns=datetime -> 按行业等权求均值 -> 再转回日期×行业
    sector = ret30.T.groupby(inst2ind).mean().T
    return sector


def _build_market_gate(index_code, start_date, end_date, ma_window=120, warmup_days=250):
    """预计算市场闸门：指数收盘价是否站上均线（逐交易日布尔值）。

    Args:
        index_code: 指数代码（默认中证500 SH000905）
        start_date/end_date: 回测区间，返回结果裁剪到该区间
        ma_window: 均线窗口（交易日）
        warmup_days: 额外向前加载的自然日数，保证回测首日均线已形成

    Returns:
        dict{pd.Timestamp: bool}；均线尚未形成（NaN）的日期记为 True（无法判断时放行）
    """
    warm_start = pd.Timestamp(start_date) - pd.Timedelta(days=warmup_days)
    df = D.features([index_code], ["$close"], start_time=warm_start, end_time=end_date)
    if df.empty:
        return {}
    close = df.xs(index_code, level="instrument")["$close"].dropna()
    ma = close.rolling(ma_window, min_periods=ma_window).mean()
    # close > ma 遇 NaN 会得到 False，这里显式把均线未形成的日期放行
    gate = pd.Series(np.where(ma.isna(), True, close > ma), index=close.index)
    gate = gate[gate.index >= pd.Timestamp(start_date)]
    return {dt: bool(v) for dt, v in gate.items()}


def main():
    global TOP_K, REBALANCE_DAYS, INDUSTRY_NEUTRAL
    parser = argparse.ArgumentParser(description="LightGBM树模型回测（月度调仓版，默认 20 个交易日一调）")
    parser.add_argument("--year", type=str, default=None,
                        help="只回测指定年份 YYYY（可选，默认全量 score_tree.csv）")
    parser.add_argument("--no-industry", action="store_true",
                        help="关闭行业中性约束（树模型标签已做行业/市值中性化）")
    parser.add_argument("--top-k", type=int, default=TOP_K,
                        help=f"持仓上限（默认 {TOP_K}）")
    parser.add_argument("--rebalance-days", type=int, default=REBALANCE_DAYS,
                        help=f"调仓周期（交易日，默认 {REBALANCE_DAYS}，约 1 个月）")
    parser.add_argument("--use-ma", action="store_true",
                        help="启用均线多头排列过滤 MA5>MA10>MA20（默认关闭，与月度反转 alpha 冲突）")
    parser.add_argument("--use-sector", action="store_true",
                        help="启用跑赢板块过滤（默认关闭，与月度反转 alpha 冲突）")
    parser.add_argument("--no-market-gate", action="store_true",
                        help=f"关闭市场闸门（默认开启：{MARKET_GATE_INDEX} 收盘 > MA{MARKET_GATE_MA} 才买入）")
    args = parser.parse_args()
    TOP_K = args.top_k
    REBALANCE_DAYS = args.rebalance_days
    INDUSTRY_NEUTRAL = not args.no_industry
    if args.no_industry:
        print("    [策略] 行业中性已关闭（--no-industry）")

    print("=" * 60)
    print(f"=== {MODEL_LABEL} 回测（调仓周期 {REBALANCE_DAYS} 个交易日）===")
    print("=" * 60)

    print("[1] 初始化 Qlib 环境...")
    qlib.init(provider_uri=str(QLIB_DATA_DIR), region="cn")

    print(f"\n[2] 读取预测得分 ({SCORE_FILE})...")
    print(f"    得分文件: {SCORE_PATH}")
    if not os.path.exists(SCORE_PATH):
        raise FileNotFoundError(f"找不到预测文件: {SCORE_PATH}。请先运行对应的 train_*.py！")
    pred_df = pd.read_csv(SCORE_PATH, parse_dates=["datetime"])
    if args.year:
        _before = len(pred_df)
        pred_df = pred_df[pred_df["datetime"].dt.year == int(args.year)]
        print(f"    [按年] 仅回测 {args.year}: {_before} -> {len(pred_df)} 行")
    pred_df.set_index(["datetime", "instrument"], inplace=True)
    from qlworks.pipeline_config import INSTRUMENTS, resolve_instrument_codes
    _pool = {code.lower() for code in resolve_instrument_codes(INSTRUMENTS)}
    pred_df = pred_df[pred_df.index.get_level_values("instrument").isin(_pool)]
    if pred_df.empty:
        raise ValueError(f"{SCORE_FILE} 不含 {INSTRUMENTS} 股票")

    start_date = pred_df.index.get_level_values("datetime").min()
    end_date = pred_df.index.get_level_values("datetime").max()
    # 反推板块收益需用全量候选（准入预过滤前），否则板块均值会被高分股抬高
    full_instruments = pred_df.index.get_level_values("instrument").unique().tolist()
    instruments = full_instruments
    print(f"    测试集: {start_date.date()} ~ {end_date.date()}  |  股票池: {len(instruments)} 只")

    if INDUSTRY_NEUTRAL:
        print("\n[2.1] 行业约束...")
        industry_maps = load_industry_maps_pit(instruments, start_date, end_date)
        pred_df = apply_industry_constraint_pit(pred_df, industry_maps, top_k=TOP_K, max_per_industry=MAX_PER_INDUSTRY)
        instruments = pred_df.index.get_level_values("instrument").unique().tolist()

    # 板块过滤默认关闭；仅在 --use-sector 时才需要行业映射与板块收益矩阵
    industry_map = {}
    sector_ret30 = pd.DataFrame()
    if args.use_sector:
        print("\n[2.3] 预计算板块 30 日等权收益（用于个股跑赢板块过滤）...")
        industry_map = load_industry_map(full_instruments, str(start_date.date()))
        print(f"    行业映射: {len(industry_map)} 只个股")
        sector_ret30 = _build_sector_ret30(full_instruments, industry_map, start_date, end_date, RS_WINDOW)
        if sector_ret30.empty:
            print("    [警告] 板块收益为空，跑赢板块过滤将自动跳过")
        else:
            print(f"    板块收益矩阵: {sector_ret30.shape[0]} 个交易日 × {sector_ret30.shape[1]} 个行业")

    market_gate = {}
    if not args.no_market_gate:
        print(f"\n[2.4] 预计算市场闸门（{MARKET_GATE_INDEX} 收盘 > MA{MARKET_GATE_MA}）...")
        market_gate = _build_market_gate(
            MARKET_GATE_INDEX, start_date, end_date, MARKET_GATE_MA, MARKET_GATE_WARMUP_DAYS
        )
        if not market_gate:
            print("    [警告] 闸门数据为空，市场闸门将自动跳过（等同不设闸门）")
        else:
            allow_days = sum(1 for v in market_gate.values() if v)
            print(f"    闸门覆盖 {len(market_gate)} 个交易日，允许买入 {allow_days} 天 "
                  f"({allow_days / len(market_gate):.1%})")

    if ADMISSION_BUFFER > 0:
        TOP_CANDIDATES = TOP_K * ADMISSION_BUFFER
        print(f"\n[2.2] 准入预过滤: 每天保留 score 前 {TOP_CANDIDATES} 只...")
        keep_mask = (
            pred_df.groupby(level='datetime')['score']
            .rank(ascending=False, na_option='bottom')
            <= TOP_CANDIDATES
        )
        pred_df = pred_df[keep_mask].copy()
        instruments = pred_df.index.get_level_values("instrument").unique().tolist()

    print("\n[3] 拉取行情数据...")
    price_data = D.features(
        instruments, ["$open", "$high", "$low", "$close", "$volume"],
        start_time=start_date, end_time=end_date,
    )
    price_data.columns = ["open", "high", "low", "close", "volume"]
    price_dict = {}
    for inst in instruments:
        if inst not in price_data.index.get_level_values("instrument"):
            continue
        df = price_data.xs(inst, level="instrument").copy()
        df.dropna(subset=["close"], inplace=True)
        if df.empty:
            continue
        valid = df[df["volume"] > 0]
        if not valid.empty:
            df = df[df.index <= valid.index[-1]]
        price_dict[inst] = df
    print(f"    已拉取 {len(price_dict)} 只股票行情。")

    print("    拉取中证500基准...")
    try:
        bm = D.features(["SH000905"], ["$open", "$high", "$low", "$close", "$volume"],
                        start_time=start_date, end_time=end_date)
        bench_df = bm.xs("SH000905", level="instrument").copy() if not bm.empty else None
        if bench_df is not None:
            bench_df.columns = ["open", "high", "low", "close", "volume"]
    except Exception:
        bench_df = None

    gate_desc = (f"市场闸门=开（{MARKET_GATE_INDEX} MA{MARKET_GATE_MA}）"
                 if (not args.no_market_gate and market_gate) else "市场闸门=关")
    print(f"\n[4] 启动回测（月度调仓版，{gate_desc}）...")
    strategy_params = dict(
        top_k=TOP_K,
        score_threshold=SCORE_THRESHOLD,
        buy_pct=BUY_PCT,
        rebalance_days=REBALANCE_DAYS,
        use_risk_control=USE_RISK_CTRL,
        stop_type=STOP_TYPE,
        stop_loss_pct=STOP_LOSS_PCT,
        atr_period=ATR_PERIOD,
        atr_multiplier=ATR_MULTIPLIER,
        trailing_stop=TRAILING_STOP,
        trailing_start_pct=TRAILING_START_PCT,
        trailing_callback_pct=TRAILING_CALLBACK_PCT,
        score_drop_threshold=SCORE_DROP_THRESHOLD,
        log_enabled=True,
        # 个股入场过滤（默认关闭，月度反转 alpha 不宜再叠加强动量条件）
        use_ma_align=args.use_ma,
        ma_short=MA_SHORT,
        ma_mid=MA_MID,
        ma_long=MA_LONG,
        use_sector_rs=args.use_sector,
        rs_window=RS_WINDOW,
        sector_ret30=sector_ret30,
        industry_map=industry_map,
        # 市场闸门：指数站上 MA120 才允许补仓
        use_market_gate=not args.no_market_gate,
        market_gate=market_gate,
        market_gate_ma=MARKET_GATE_MA,
        market_gate_index=MARKET_GATE_INDEX,
        buy_only_on_rebalance=True,
    )

    run_qlib_backtrader(
        pred_df=pred_df,
        price_df_dict=price_dict,
        benchmark_df=bench_df,
        strategy_class=STRATEGY_CLASS,
        strategy_params=strategy_params,
        initial_cash=INITIAL_CASH,
        commission=COMMISSION,
        set_slippage_perc=SLIPPAGE,
        output_dir=str(get_output_dir(CATEGORY_BACKTEST, "bt_tree_monthly")),
        start_date=start_date,
        end_date=end_date,
    )


if __name__ == "__main__":
    main()
