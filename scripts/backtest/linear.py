import os
import sys
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../src")))

import qlib
from qlib.data import D
from qlworks.backtest.bt_runner import run_qlib_backtrader
from qlworks.backtest.bt_strategy import EnhancedQlibStrategy
from qlworks.backtest.industry import load_industry_maps_pit, apply_industry_constraint_pit
from qlworks.config import QLIB_DATA_DIR, output_file, get_output_dir, CATEGORY_SELECTION, CATEGORY_BACKTEST

# ==============================================================================
# [参数区] — 所有可调参数一目了然
# ==============================================================================

MODEL_NAME = "linear"                     # 模型名（用于日志和输出目录）
MODEL_LABEL = "线性模型"                   # 中文标签

SCORE_FILE = "score_linear.csv"            # 训练脚本输出的预测文件名

# — 回测引擎参数 —
INITIAL_CASH = 1000000.0                  # 初始资金
COMMISSION = 0.0005                       # 佣金费率（外部手续费）
SLIPPAGE = 0.001                          # 滑点比率
STRATEGY_CLASS = EnhancedQlibStrategy     # 回测策略类（内置风控+选股逻辑）

# — 策略参数 —
TOP_K = 20                                # 每日最大持仓数
SCORE_THRESHOLD = 0.7                     # 选股最低分数
BUY_PCT = 0.95                            # 资金使用率
REBALANCE_DAYS = 5                        # 调仓周期（交易日）

# — 风控参数 —
USE_RISK_CTRL = True                      # 启用风控
STOP_TYPE = "ATR"                         # 止损类型 (ATR / FIXED)
STOP_LOSS_PCT = 0.05                      # 固定止损比例（仅 STOP_TYPE=FIXED 生效）
ATR_PERIOD = 14                           # ATR 计算周期
ATR_MULTIPLIER = 2.0                      # ATR 止损倍数
TRAILING_STOP = True                      # 移动止盈
SCORE_DROP_THRESHOLD = 0.3                # 得分恶化平仓阈值

# — 行业敞口控制 —
INDUSTRY_NEUTRAL = True                   # True=施加行业约束, False=纯信号对比
MAX_PER_INDUSTRY = 4                      # 单行业最大持仓数

# — 准入预过滤 —
ADMISSION_BUFFER = 3                      # 每天保留 top_k × buffer 只候选股，大幅减少 Cerebro 数据源数量

# ==============================================================================

SCORE_PATH = output_file(CATEGORY_SELECTION, "train_linear", SCORE_FILE)
# 回测结果目录在 main() 内创建（outputs/backtest_results/linear/<生成时间>/），
# 避免子进程导入本模块时重复生成时间戳目录


def main():
    print("=" * 60)
    print(f"=== {MODEL_LABEL} 回测（{'行业约束 ON' if INDUSTRY_NEUTRAL else '行业约束 OFF'}）===")
    print("=" * 60)

    print("[1] 初始化 Qlib 环境...")
    qlib.init(provider_uri=str(QLIB_DATA_DIR), region="cn")

    print(f"\n[2] 读取预测得分 ({SCORE_FILE})...")
    if not os.path.exists(SCORE_PATH):
        raise FileNotFoundError(f"找不到预测文件: {SCORE_PATH}。请先运行对应的 train_*.py！")
    pred_df = pd.read_csv(SCORE_PATH, parse_dates=["datetime"])
    pred_df.set_index(["datetime", "instrument"], inplace=True)
    from qlworks.pipeline_config import INSTRUMENTS, resolve_instrument_codes
    _pool = {code.lower() for code in resolve_instrument_codes(INSTRUMENTS)}
    _before_rows = len(pred_df)
    pred_df = pred_df[pred_df.index.get_level_values("instrument").isin(_pool)]
    if pred_df.empty:
        raise ValueError(f"{SCORE_FILE} 不含 {INSTRUMENTS} 股票")
    print(f"    {INSTRUMENTS} 过滤: {_before_rows:,} → {len(pred_df):,} 行")

    start_date = pred_df.index.get_level_values("datetime").min()
    end_date = pred_df.index.get_level_values("datetime").max()
    instruments = pred_df.index.get_level_values("instrument").unique().tolist()
    print(f"    测试集: {start_date.date()} ~ {end_date.date()}  |  股票池: {len(instruments)} 只")

    if INDUSTRY_NEUTRAL:
        print("\n[2.1] 加载行业映射(PIT)并施加行业约束...")
        industry_maps = load_industry_maps_pit(instruments, start_date, end_date)
        pred_df = apply_industry_constraint_pit(pred_df, industry_maps, top_k=TOP_K, max_per_industry=MAX_PER_INDUSTRY)
        instruments = pred_df.index.get_level_values("instrument").unique().tolist()

    # ========================================================================
    # [2.2] 准入预过滤：每天只保留 score 排名 top_k × buffer 的候选股
    # ========================================================================
    if ADMISSION_BUFFER > 0:
        TOP_CANDIDATES = TOP_K * ADMISSION_BUFFER
        print(f"\n[2.2] 准入预过滤: 每天保留 score 前 {TOP_CANDIDATES} 只候选股...")
        before_inst = len(instruments)
        before_rows = len(pred_df)
        keep_mask = (
            pred_df.groupby(level='datetime')['score']
            .rank(ascending=False, na_option='bottom')
            <= TOP_CANDIDATES
        )
        pred_df = pred_df[keep_mask].copy()
        instruments = pred_df.index.get_level_values("instrument").unique().tolist()
        print(f"    股票数: {before_inst} → {len(instruments)} 只  |  行数: {before_rows} → {len(pred_df)}")
    else:
        print(f"\n[2.2] 准入预过滤: 已跳过（ADMISSION_BUFFER=0）")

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

    print("    拉取中证 500 基准...")
    try:
        bm = D.features(["SH000905"], ["$open", "$high", "$low", "$close", "$volume"],
                        start_time=start_date, end_time=end_date)
        bench_df = bm.xs("SH000905", level="instrument").copy() if not bm.empty else None
        if bench_df is not None:
            bench_df.columns = ["open", "high", "low", "close", "volume"]
    except Exception:
        bench_df = None

    print("\n[4] 启动回测...")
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
        output_dir=str(get_output_dir(CATEGORY_BACKTEST, "linear")),
        start_date=start_date,
        end_date=end_date,
    )


if __name__ == "__main__":
    main()
