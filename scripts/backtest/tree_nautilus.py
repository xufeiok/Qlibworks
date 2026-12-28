# -*- coding: utf-8 -*-
"""
tree_nautilus.py — 用 NautilusTrader 2.x 引擎对 tree 策略预测结果回测。

功能：
    复用 scripts/backtest/tree.py 的全部数据准备与策略参数（score 文件、ST/退市过滤、
    准入预过滤、行业约束、行情拉取、风控参数），仅把回测后端从 Backtrader 替换为
    qlworks.backtest.nautilus_bridge.run_qlib_nautilus（NautilusTrader 2.x 子进程）。

用法：
    python scripts/backtest/tree_nautilus.py [--strategy tree] [--no-st-filter] [--top-n N]

输出：
    outputs/backtest_results/tree_nautilus/<生成时间>/backtest_result.json（与 Backtrader 双前端通用 JSON）
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../src")))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import tree  # noqa: E402  复用其数据准备流程与参数区
from qlworks.backtest.nautilus_bridge import run_qlib_nautilus  # noqa: E402
from qlworks.config import CATEGORY_BACKTEST, get_output_dir  # noqa: E402


def _nautilus_backend(pred_df, price_df_dict, benchmark_df=None, strategy_class=None,
                      strategy_params=None, initial_cash=1000000.0, commission=0.0,
                      stamp_duty=0.0, set_slippage_perc=0.001, output_dir=None,
                      start_date=None, end_date=None):
    """tree.main() 后端垫片：把 run_qlib_backtrader 调用透传给 run_qlib_nautilus。

    入参: 与 run_qlib_backtrader 签名对齐；strategy_class 被 Nautilus 侧
          EnhancedQlibNautilusStrategy 取代，忽略。
    出参: (engine, results) 垫片对象。
    边界: 资金/费率/滑点沿用 tree.py 参数区口径；结果目录独立命名防覆盖 Backtrader 产物。
    """
    return run_qlib_nautilus(
        pred_df=pred_df,
        price_df_dict=price_df_dict,
        benchmark_df=benchmark_df,
        strategy_params=strategy_params,
        initial_cash=initial_cash,
        commission=commission,
        stamp_duty=stamp_duty,
        set_slippage_perc=set_slippage_perc,
        output_dir=str(get_output_dir(CATEGORY_BACKTEST, "tree_nautilus")),
        start_date=start_date,
        end_date=end_date,
    )


def main():
    # [后端替换] 在 tree.main() 执行前打补丁，数据准备逻辑零改动
    tree.run_qlib_backtrader = _nautilus_backend
    tree.main()


if __name__ == "__main__":
    main()
