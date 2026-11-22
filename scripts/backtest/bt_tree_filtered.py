"""LightGBM 树模型回测 —— 个股入场过滤版（top_k 默认 50）。

在 bt_tree.py 的基础上，调仓买入前逐只做个股过滤，只有满足的才买入：
  1) 均线多头排列：MA5 > MA10 > MA20；
  2) 近 30 个交易日个股跑赢对应板块（行业等权平均 30 日收益）。

约束：
- 每个调仓日先取计划买入名单，再逐只过滤，不满足的不买、不向下顺延回补；
- 只在调仓日买入，非调仓日（含止损缺口）不补仓。

成果落盘：outputs/backtest_results/bt_tree_filtered/<生成时间>/backtest_result.json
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

# ==============================================================================
# [参数区] — 与 bt_tree.py 同口径，仅把持仓上限改为 50 并加入入场过滤
# ==============================================================================

MODEL_NAME = "lgbm_tree_filtered"
MODEL_LABEL = "LightGBM树模型-入场过滤"
SCORE_FILE = "score_tree.csv"

# — 回测引擎参数（与 bt_tree.py 统一）—
INITIAL_CASH = 1000000.0
COMMISSION = 0.0005
SLIPPAGE = 0.001
STRATEGY_CLASS = EnhancedQlibStrategyFiltered

# — 策略参数 —
TOP_K = 50                  # 持仓上限改为 50
SCORE_THRESHOLD = 0.0
BUY_PCT = 0.95
REBALANCE_DAYS = 5

# — 风控参数（与 bt_tree.py 统一）—
USE_RISK_CTRL = True
STOP_TYPE = "ATR"
STOP_LOSS_PCT = 0.05
ATR_PERIOD = 14
ATR_MULTIPLIER = 2.0
TRAILING_STOP = True
SCORE_DROP_THRESHOLD = 0.3

# — 行业敞口控制（默认开启，可用 --no-industry 关闭）—
INDUSTRY_NEUTRAL = True
MAX_PER_INDUSTRY = 4

# — 准入预过滤：top_k × buffer 只候选（top_k=50 时取 150 只，控制数据源数量）—
ADMISSION_BUFFER = 3

# — 个股入场过滤参数 —
MA_SHORT, MA_MID, MA_LONG = 5, 10, 20
RS_WINDOW = 30              # 近 30 个交易日跑赢板块

# ==============================================================================

# 读取最近一次训练产出的选股结果
SCORE_PATH = output_file(CATEGORY_SELECTION, "train_tree-doubao", SCORE_FILE)
# 回测结果目录在 main() 内创建（outputs/backtest_results/bt_tree_filtered/<生成时间>/），
# 避免子进程导入本模块时重复生成时间戳目录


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


def main():
    global TOP_K, REBALANCE_DAYS, INDUSTRY_NEUTRAL
    parser = argparse.ArgumentParser(description="LightGBM树模型回测（个股入场过滤版，top_k 默认 50）")
    parser.add_argument("--year", type=str, default=None,
                        help="只回测指定年份 YYYY（可选，默认全量 score_tree.csv）")
    parser.add_argument("--no-industry", action="store_true",
                        help="关闭行业中性约束（树模型标签已做行业/市值中性化）")
    parser.add_argument("--top-k", type=int, default=TOP_K,
                        help=f"持仓上限（默认 {TOP_K}）")
    parser.add_argument("--rebalance-days", type=int, default=REBALANCE_DAYS,
                        help=f"调仓周期（交易日，默认 {REBALANCE_DAYS}）")
    parser.add_argument("--no-ma", action="store_true", help="关闭均线多头排列过滤")
    parser.add_argument("--no-sector", action="store_true", help="关闭跑赢板块过滤")
    args = parser.parse_args()
    TOP_K = args.top_k
    REBALANCE_DAYS = args.rebalance_days
    INDUSTRY_NEUTRAL = not args.no_industry
    if args.no_industry:
        print("    [策略] 行业中性已关闭（--no-industry）")

    print("=" * 60)
    print(f"=== {MODEL_LABEL} 回测 ===")
    print("=" * 60)

    print("[1] 初始化 Qlib 环境...")
    qlib.init(provider_uri=str(QLIB_DATA_DIR), region="cn")

    print(f"\n[2] 读取预测得分 ({SCORE_FILE})...")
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

    print("\n[2.3] 预计算板块 30 日等权收益（用于个股跑赢板块过滤）...")
    industry_map = load_industry_map(full_instruments, str(start_date.date()))
    print(f"    行业映射: {len(industry_map)} 只个股")
    sector_ret30 = _build_sector_ret30(full_instruments, industry_map, start_date, end_date, RS_WINDOW)
    if sector_ret30.empty:
        print("    [警告] 板块收益为空，跑赢板块过滤将自动跳过")
    else:
        print(f"    板块收益矩阵: {sector_ret30.shape[0]} 个交易日 × {sector_ret30.shape[1]} 个行业")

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

    print("\n[4] 启动回测（个股入场过滤版）...")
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
        score_drop_threshold=SCORE_DROP_THRESHOLD,
        log_enabled=True,
        # 入场过滤
        use_ma_align=not args.no_ma,
        ma_short=MA_SHORT,
        ma_mid=MA_MID,
        ma_long=MA_LONG,
        use_sector_rs=not args.no_sector,
        rs_window=RS_WINDOW,
        sector_ret30=sector_ret30,
        industry_map=industry_map,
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
        output_dir=str(get_output_dir(CATEGORY_BACKTEST, "bt_tree_filtered")),
        start_date=start_date,
        end_date=end_date,
    )


if __name__ == "__main__":
    main()
