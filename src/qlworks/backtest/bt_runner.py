import pandas as pd
import numpy as np
import os
import json
import argparse
import sys
import duckdb

# ========== Backtrader SuperPlot 路径配置 ==========
# 优先级：环境变量 BT_SUPERPLOT_DIR > 本机常见路径（存在才用） > 标准 backtrader 包
# 不再无条件绑定某台机器的绝对路径；目录不存在时回退到 pip 安装的标准 backtrader。
_bt_sp_env = os.environ.get('BT_SUPERPLOT_DIR')
_bt_sp_candidates = [p for p in (_bt_sp_env,) if p]
_bt_sp_candidates.append(os.path.join(os.path.expanduser("~"), "backtrader_superplot", "backtrader_superplot"))

bt_superplot_dir = ""
custom_bt_dir = ""
for _cand in _bt_sp_candidates:
    _abs = os.path.abspath(_cand)
    if os.path.isdir(_abs):
        bt_superplot_dir = _abs
        break
if bt_superplot_dir:
    custom_bt_dir = os.path.join(bt_superplot_dir, "backtrader-1.9.74.123", "backtrader-1.9.74.123")
    if os.path.isdir(custom_bt_dir) and custom_bt_dir not in sys.path:
        sys.path.insert(0, custom_bt_dir)
    if bt_superplot_dir not in sys.path:
        sys.path.insert(0, bt_superplot_dir)

import backtrader as bt

from qlworks.config import STAMP_DUTY, COMMISSION as CFG_COMMISSION, SLIPPAGE as CFG_SLIPPAGE

try:
    from backtrader.analyzers import SuperPlot
except ImportError:
    SuperPlot = None

from .bt_strategy import QlibPandasData, EnhancedQlibStrategy, AShareCommission
from qlworks.pipeline_config import FILTER_ST, FILTER_NEW_STOCKS


def _print_backtest_report(strat, initial_cash: float, final_value: float) -> None:
    """
    打印回测核心绩效报告。

    从策略的 analyzers 中提取关键指标，安全处理缺失/异常数据。

    Args:
        strat: 运行完成的 bt.Strategy 实例
        initial_cash: 初始资金
        final_value: 期末资金
    """
    try:
        trade_analyzer = strat.analyzers.tradeanalyzer.get_analysis()
        dd = strat.analyzers.drawdown.get_analysis()
        sharpe_analysis = strat.analyzers.sharpe.get_analysis()
        returns_analysis = strat.analyzers.returns.get_analysis()
        try:
            sqn_analysis = strat.analyzers.sqn.get_analysis()
            sqn = sqn_analysis.get('sqn', 0.0)
        except (AttributeError, KeyError, TypeError):
            sqn = 0.0

        # 总收益率
        total_ret = 0.0
        if 'pnl' in trade_analyzer and 'net' in trade_analyzer['pnl'] and 'total' in trade_analyzer['pnl']:
            total_pnl = trade_analyzer['pnl']['net']['total']
            total_ret = (total_pnl / initial_cash) * 100
        else:
            total_ret = ((final_value - initial_cash) / initial_cash) * 100

        max_dd = dd.get('max', {}).get('drawdown', 0)
        sharpe_ratio = sharpe_analysis.get('sharperatio', 0.0) or 0.0

        total_trades = trade_analyzer.get('total', {}).get('closed', 0)
        won_trades = trade_analyzer.get('won', {}).get('total', 0)
        win_rate = (won_trades / total_trades * 100) if total_trades > 0 else 0.0

        days = len(returns_analysis)
        annual_ret = ((1 + total_ret / 100) ** (252 / days) - 1) * 100 if days > 0 else 0.0

        # 基准表现提取
        bench_ret = 0.0
        bench_annual_ret = 0.0
        bench_max_dd = 0.0
        bench_final = initial_cash
        has_bench = False

        try:
            for d in strat.datas:
                if d._name == 'benchmark' and hasattr(d.p, 'dataname') and isinstance(d.p.dataname, pd.DataFrame):
                    df_bench = d.p.dataname
                    if not df_bench.empty and 'close' in df_bench.columns:
                        closes = df_bench['close'].replace(1.0, np.nan).dropna() # 排除填充的1.0脏数据
                        if len(closes) > 0:
                            has_bench = True
                            bench_start_price = closes.iloc[0]
                            bench_end_price = closes.iloc[-1]
                            
                            # 假设全仓买入基准（无交易费用的纯基准对比）
                            shares = initial_cash / bench_start_price
                            bench_final = shares * bench_end_price
                            bench_ret = ((bench_final - initial_cash) / initial_cash) * 100
                            
                            # 计算基准最大回撤
                            roll_max = closes.cummax()
                            drawdowns = (closes - roll_max) / roll_max * 100
                            bench_max_dd = drawdowns.min() * -1
                            
                            # 年化
                            bench_annual_ret = ((1 + bench_ret / 100) ** (252 / days) - 1) * 100 if days > 0 else 0.0
                    break
        except Exception as e:
            print(f"解析基准数据时出错: {e}")

        print("\n" + "=" * 40)
        print("【量化回测核心绩效报告 (Institutional Metrics)】")
        print("=" * 40)
        print(f"期末资金:   {final_value:.2f}")
        print(f"总收益率:   {total_ret:.2f}%")
        print(f"年化收益率: {annual_ret:.2f}%")
        print(f"最大回撤:   {max_dd:.2f}%")
        print(f"夏普比率:   {sharpe_ratio:.3f} (Sharpe Ratio)")
        print(f"系统质量:   {sqn:.3f} (SQN)")
        print(f"交易胜率:   {win_rate:.2f}% ({won_trades}/{total_trades})")
        calmar = annual_ret / max_dd if max_dd > 0 else float('inf')
        print(f"收益回撤比: {calmar:.2f} (Calmar Ratio Proxy)")
        
        if has_bench:
            print("-" * 40)
            print("【基准表现对比 (Benchmark Metrics)】")
            print(f"基准期末资金: {bench_final:.2f}")
            print(f"基准总收益率: {bench_ret:.2f}%")
            print(f"基准年化收益: {bench_annual_ret:.2f}%")
            print(f"基准最大回撤: {bench_max_dd:.2f}%")
            alpha_ret = total_ret - bench_ret
            alpha_annual = annual_ret - bench_annual_ret
            print(f"策略超额收益: {alpha_ret:.2f}% (总) / {alpha_annual:.2f}% (年化)")

        print("=" * 40 + "\n")
    except Exception as e:
        print(f"解析基础分析器结果时出错: {e}")

# ==================== 双前端通用回测结果导出 ====================
# 同一份 JSON 需同时满足：
#   1) A 股看板 plans/backtest_results：orders 必须带 code/name，position_data 用 value；
#   2) SuperPlotView goodbacktest：orders 用 stock_code/stock_name，position_data 用 size。
# 因此订单同时写 code/name 与 stock_code/stock_name，position_data 同时写 value/size。

_BT_README = (
    "1) orders 每笔必须带 code（6位+.SH/.SZ），K线买卖点按 code 过滤，否则多股票会串图；"
    "2) 成交价为成交当日真实成交价；"
    "3) ohlcv_data.data 为基准标的日线，用于展示回测区间；"
    "4) metrics_data/analysis_data 为汇总指标，total_roi/annual_roi/volatility 为小数，"
    "max_drawdown/win_rate 为百分数；"
    "5) position_data 同时提供 value（持仓市值，看板用）与 size（持仓规模，SuperPlotView 用）。"
)


def _to_ts_code(raw) -> str:
    """
    把各类股票代码统一成 ts_code 形式（600000.SH）。

    入参:
        raw: 原始代码，支持 600000.sh / SH600000 / 600000 / 000001
    返回:
        str: 标准化后的 ts_code；无法识别时原样返回（大写去空格）
    边界:
        指数代码（如 SH000905）会转成 000905.SH，供基准展示使用
    """
    s = str(raw or '').strip().upper()
    if not s:
        return ''
    if '.' in s:
        a, b = s.split('.', 1)
        if a.isdigit() and b in ('SH', 'SZ', 'BJ'):
            return f"{a}.{b}"
        return s
    if len(s) == 8 and s[:2] in ('SH', 'SZ', 'BJ') and s[2:].isdigit():
        return f"{s[2:]}.{s[:2]}"
    if len(s) == 6 and s.isdigit():
        return s + ('.SH' if s[0] in ('6', '9') else '.SZ')
    return s


def _build_trades_from_orders(orders: list) -> list:
    """
    按 FIFO 从成交订单重建平仓明细。

    入参:
        orders: 已规范化的订单列表（需含 datetime/type/size/price/comm/code）
    返回:
        list: 每笔平仓记录 {code,name,direction,open_datetime,close_datetime,
              size,price,close_price,return_pct,commission,pnl}
    边界:
        size<=0 或 price<=0 的异常订单直接跳过；卖单不足一整个买入批次时按部分平仓拆分
    注意:
        backtrader 自带 trades 分析器不记录 code 且 size 常为 0，故这里用订单重建
    """
    lots, out = {}, []
    for o in orders or []:
        code = o.get('code') or ''
        size = abs(float(o.get('size') or 0))
        price = float(o.get('price') or 0)
        if size <= 0 or price <= 0:
            continue
        comm_per_share = float(o.get('comm') or 0) / size
        if o.get('type') == 'buy':
            lots.setdefault(code, []).append({
                'size': size, 'price': price,
                'datetime': o.get('datetime'), 'cps': comm_per_share,
            })
            continue
        remain, queue = size, lots.get(code, [])
        while remain > 1e-9 and queue:
            lot = queue[0]
            q = min(remain, lot['size'])
            open_comm = lot['cps'] * q
            close_comm = comm_per_share * q
            pnl = (price - lot['price']) * q - open_comm - close_comm
            cost = lot['price'] * q
            out.append({
                'code': code,
                'name': code,
                'direction': 'Long',
                'open_datetime': lot['datetime'],
                'close_datetime': o.get('datetime'),
                'size': round(q, 4),
                'price': lot['price'],
                'close_price': price,
                'return_pct': round(pnl / cost * 100, 4) if cost else 0.0,
                'commission': round(open_comm + close_comm, 4),
                'pnl': round(pnl, 4),
            })
            lot['size'] -= q
            remain -= q
            if lot['size'] <= 1e-9:
                queue.pop(0)
    return out


def _build_position_series(portfolio: list, orders: list, initial_cash: float) -> list:
    """
    用「净值 - 现金」重建每日持仓市值。

    入参:
        portfolio: [{datetime, value}] 账户净值序列
        orders: 已规范化订单（含成交后 cash）
        initial_cash: 初始资金，首个成交前使用
    返回:
        list: [{datetime, value, size}]，value/size 均为持仓市值（现金只在成交时变化，可精确还原）
    """
    if not portfolio:
        return []
    cash_events = sorted(
        [(o.get('datetime') or '', float(o.get('cash')))
         for o in (orders or []) if o.get('cash') is not None],
        key=lambda x: x[0],
    )
    out, idx, cash = [], 0, float(initial_cash)
    for p in portfolio:
        dt = p.get('datetime') or ''
        while idx < len(cash_events) and cash_events[idx][0] <= dt:
            cash = cash_events[idx][1]
            idx += 1
        value = round(float(p.get('value') or 0.0) - cash, 2)
        out.append({'datetime': dt, 'value': value, 'size': value})
    return out


def _calc_sharpe(portfolio: list) -> float:
    """
    由净值日收益重算年化夏普。

    入参:
        portfolio: [{datetime, value}]
    返回:
        float: 年化夏普；样本不足或波动为 0 时返回 0.0
    注意:
        backtrader SharpeRatio(annualize=True) 在部分样本下返回 None，此处作为兜底
    """
    rets = []
    for i in range(1, len(portfolio or [])):
        prev = float(portfolio[i - 1].get('value') or 0)
        cur = float(portfolio[i].get('value') or 0)
        if prev > 0:
            rets.append((cur - prev) / prev)
    if len(rets) < 2:
        return 0.0
    std = float(np.std(rets))
    if std <= 0:
        return 0.0
    return round(float(np.mean(rets)) / std * float(np.sqrt(252)), 4)


def _export_universal_bt_json(payload: dict, orders: list, initial_cash: float,
                              output_dir, filename: str) -> str:
    """
    把 SuperPlot 原始 payload 规范化为双前端通用回测 JSON 并落盘。

    入参:
        payload: SuperPlot 分析器 get_analysis() 的原始字典
        orders: 策略记录的成交列表（含 stock_code/stock_name）
        initial_cash: 初始资金
        output_dir: 结果目录（outputs/backtest_results/<脚本名>/<生成时间>）
        filename: 结果文件名
    返回:
        str: 落盘后的完整路径
    异常:
        写文件失败抛出 OSError，由调用方捕获
    说明:
        补齐 schema_version/kind；订单补 code/name；交易由订单重建；
        持仓补 value；夏普为空时由净值重算；analysis_data 补 sqn。
    """
    data = dict(payload or {})

    # 1. 订单规范化：同时保留 code/name 与 stock_code/stock_name
    norm_orders = []
    for o in (orders or []):
        item = dict(o)
        code = _to_ts_code(item.get('stock_code') or item.get('code') or item.get('ts_code'))
        item['code'] = code
        item['name'] = item.get('stock_name') or code
        norm_orders.append(item)

    portfolio = ((data.get('portfolio_data') or {}).get('data')) or []
    trades = _build_trades_from_orders(norm_orders)
    positions = _build_position_series(portfolio, norm_orders, initial_cash)

    # 2. 指标兜底
    metrics = dict(data.get('metrics_data') or {})
    if not metrics.get('sharpe_ratio'):
        metrics['sharpe_ratio'] = _calc_sharpe(portfolio)
    analysis = dict(data.get('analysis_data') or {})
    analysis['sqn'] = {'sqn': metrics.get('sqn')}
    if not (analysis.get('sharpe') or {}).get('sharperatio'):
        analysis['sharpe'] = {'sharperatio': metrics.get('sharpe_ratio')}

    data['schema_version'] = '2.0'
    data['kind'] = 'backtest_result'
    data['_readme'] = _BT_README
    data['orders_data'] = {'orders': norm_orders}
    data['trades_data'] = {'trades': trades}
    data['position_data'] = {'data': positions}
    data['metrics_data'] = metrics
    data['analysis_data'] = analysis

    os.makedirs(str(output_dir), exist_ok=True)
    out_path = os.path.join(str(output_dir), filename)
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    return out_path


def run_qlib_backtrader(
    pred_df: pd.DataFrame,
    price_df_dict: dict,
    benchmark_df: pd.DataFrame = None,
    strategy_class=EnhancedQlibStrategy,
    strategy_params=None,
    initial_cash=100000.0,
    commission=CFG_COMMISSION,
    stamp_duty=STAMP_DUTY,
    set_slippage_perc=CFG_SLIPPAGE,
    server_url='http://localhost:5888/api/backtest/upload',
    timeframe_label='1d',
    output_dir='./bt_output',
    start_date=None,
    end_date=None,
    result_file_name='backtest_result.json',
    engine=None,
):
    """
    运行基于 Qlib 预测结果的回测（默认 Backtrader，可切换 NautilusTrader）。

    引擎切换:
        engine 参数或环境变量 BACKTEST_ENGINE 取 'nautilus' 时，走 NautilusTrader 2.x
        子进程后端（见 nautilus_bridge.py），其余取值保持 Backtrader 行为不变。

    参数:
        pred_df: Qlib 预测结果，必须包含 MultiIndex ['datetime', 'instrument'] 和一列名为 'score'
        price_df_dict: 字典，键为股票代码(instrument)，值为包含 OHLCV 数据的 DataFrame
        strategy_class: 继承自 bt.Strategy 的回测策略类
        strategy_params: 策略参数字典
        initial_cash: 初始资金
        commission: 交易佣金费率
        set_slippage_perc: 滑点百分比
        server_url: SuperPlot 前端上传接口地址
        timeframe_label: 时间框标签
        output_dir: 结果目录（建议 outputs/backtest_results/<脚本名>/<生成时间>）
        start_date: 回测起始日期，若不指定则从 pred_df 推断
        end_date: 回测结束日期，若不指定则从 pred_df 推断
        result_file_name: 双前端通用回测 JSON 的文件名
        engine: 回测引擎，'backtrader'（默认）或 'nautilus'
    """

    # ==================== 引擎分发 ====================
    engine_name = str(engine or os.environ.get('BACKTEST_ENGINE') or 'backtrader').strip().lower()
    if engine_name in ('nautilus', 'nautilus_trader', 'nt'):
        if strategy_class is not EnhancedQlibStrategy:
            print(f"  [Nautilus] 警告: 策略类 {getattr(strategy_class, '__name__', strategy_class)} "
                  f"未移植到 Nautilus 后端，将使用等价的 EnhancedQlibNautilusStrategy 逻辑")
        from .nautilus_bridge import run_qlib_nautilus
        return run_qlib_nautilus(
            pred_df=pred_df,
            price_df_dict=price_df_dict,
            benchmark_df=benchmark_df,
            strategy_params=strategy_params,
            initial_cash=initial_cash,
            commission=commission,
            stamp_duty=stamp_duty,
            set_slippage_perc=set_slippage_perc,
            timeframe_label=timeframe_label,
            output_dir=output_dir,
            start_date=start_date,
            end_date=end_date,
            result_file_name=result_file_name,
        )

    # 确定回测日期范围（使用预测数据中的实际交易日，避免引入非交易日的 NaN）
    full_calendar = pred_df.index.get_level_values('datetime').unique().sort_values()

    # [Filter] 预处理：剔除上市不满250日的新股 + ST（引用 pipeline_config 统一开关）。
    # 注：pred_df 上游（训练端评分输出）已过滤 ST/次新/退市，此处为二次防线，消除单点依赖
    from qlworks.factors.filter_utils import filter_codes_post
    _all_instruments = pred_df.index.get_level_values("instrument").unique().tolist()
    _filtered_instruments = filter_codes_post(
        _all_instruments, str(full_calendar[0].date()),
        filter_new_stocks=FILTER_NEW_STOCKS, filter_st=FILTER_ST,
    )
    _filtered_set = set(_filtered_instruments)
    pred_df = pred_df[pred_df.index.get_level_values("instrument").isin(_filtered_set)]
    # 也从 price_df_dict 中移除被过滤的股票
    for _inst in list(price_df_dict.keys()):
        if _inst not in _filtered_set:
            del price_df_dict[_inst]
    print(f"  [Filter] 新股过滤后: {len(_filtered_instruments)} / {len(_all_instruments)} 只股票")
    print(f"回测日期范围: {full_calendar.min().date()} ~ {full_calendar.max().date()} ({len(full_calendar)} 个交易日)")
    
    cerebro = bt.Cerebro()
    cerebro.broker.setcash(initial_cash)
    # 禁止做空：A股不允许融券卖空
    cerebro.broker.set_shortcash(False)
    
    # [Virtu 改进] 注入 A 股真实手续费模型（区分买卖、印花税）
    comminfo = AShareCommission(stamp_duty=stamp_duty, commission=commission)
    cerebro.broker.addcommissioninfo(comminfo)
    
    if set_slippage_perc > 0:
        cerebro.broker.set_slippage_perc(set_slippage_perc)
    
    if strategy_params is None:
        strategy_params = {}
    cerebro.addstrategy(strategy_class, **strategy_params)
    
    # 优先添加基准数据，这样 SuperPlot 就可以把它识别为 benchmark_data 或 main feed
    if benchmark_df is not None:
        df_bench = benchmark_df.copy()
        if 'datetime' in df_bench.columns:
            df_bench = df_bench.set_index('datetime')
        elif df_bench.index.name != 'datetime':
            try:
                df_bench.index = pd.to_datetime(df_bench.index)
                df_bench.index.name = 'datetime'
            except:
                pass
        df_bench = df_bench[~df_bench.index.duplicated(keep='first')]
        # 手动重建索引以绕过 pandas reindex bug（同上）
        full_dates = pd.DatetimeIndex(full_calendar)
        matching_dates = full_dates.intersection(df_bench.index)
        df_new = pd.DataFrame(index=full_dates, columns=df_bench.columns, dtype="float64")
        for col in df_bench.columns:
            df_new.loc[matching_dates, col] = df_bench.loc[matching_dates, col].values.astype(np.float64)
        df_bench = df_new
        invalid_bench_mask = (
            df_bench['close'].isna() | (df_bench['close'] <= 0.01) | (df_bench['close'] > 1e6) |
            df_bench['open'].isna() | (df_bench['open'] <= 0.01) | (df_bench['open'] > 1e6) |
            df_bench['high'].isna() | (df_bench['high'] <= 0.01) | (df_bench['high'] > 1e6) |
            df_bench['low'].isna() | (df_bench['low'] <= 0.01) | (df_bench['low'] > 1e6) |
            df_bench['volume'].isna() | (df_bench['volume'] <= 0)
        )
        df_bench.loc[invalid_bench_mask, ['open', 'high', 'low', 'close']] = np.nan
        df_bench[['open', 'high', 'low', 'close']] = df_bench[['open', 'high', 'low', 'close']].ffill().fillna(1.0)
        df_bench['volume'] = df_bench['volume'].fillna(0)
        df_bench['score'] = np.nan # 补齐格式
        data_bench = QlibPandasData(dataname=df_bench, name='benchmark')
        cerebro.adddata(data_bench)
        print("已加载基准数据 (benchmark)")

    # 处理并添加数据源
    added_count = 0
    for idx, (inst, price_df) in enumerate(price_df_dict.items()):
        df = price_df.copy()

        # 将 MultiIndex 转换为单层 DatetimeIndex（Qlib 数据默认带 instrument 层级）
        if isinstance(df.index, pd.MultiIndex):
            df.index = df.index.droplevel('instrument')

        # 确保 datetime 为索引
        if 'datetime' in df.columns:
            df = df.set_index('datetime')
        elif df.index.name != 'datetime':
            try:
                df.index = pd.to_datetime(df.index)
                df.index.name = 'datetime'
            except:
                pass

        # 如果 score 列已在数据中（tree.py 提前 join 的），跳过二次 join
        if 'score' not in df.columns:
            # 提取当前股票的预测分数
            if 'instrument' in pred_df.index.names:
                if inst in pred_df.index.get_level_values('instrument'):
                    inst_pred = pred_df.xs(inst, level='instrument')
                    if 'score' not in inst_pred.columns and len(inst_pred.columns) == 1:
                        inst_pred.columns = ['score']
                    df = df.join(inst_pred['score'], how='left')
                else:
                    df['score'] = np.nan
            else:
                df['score'] = np.nan

        # 移除重复索引
        df = df[~df.index.duplicated(keep='first')]

        # 调试：打印第一个股票的 score 统计
        if idx == 0:
            import tempfile
            _debug_p = output_dir if os.access(str(output_dir), os.W_OK) else tempfile.gettempdir()
            _debug_f = os.path.join(str(_debug_p), '_bt_debug_runner.txt')
            debug_f = open(_debug_f, 'w')
            score_notna = df['score'].notna().sum() if 'score' in df.columns else 0
            close_ok = (df['close'] > 0.01).sum() if 'close' in df.columns else 0
            debug_f.write(f'First stock: {inst}\n')
            debug_f.write(f'df rows: {len(df)}\n')
            debug_f.write(f'columns: {list(df.columns)}\n')
            debug_f.write(f'score_notna: {score_notna}\n')
            debug_f.write(f'close>0.01: {close_ok}\n')
            if score_notna > 0:
                debug_f.write(f'score>0.7: {(df["score"] > 0.7).sum()}\n')
                debug_f.write(f'score max: {df["score"].max()}\n')
            debug_f.write(f'index_dates[:5]: {df.index[:5].astype(str).tolist()}\n')
            debug_f.write(f'pred dates from df: {sorted(pred_df.index.get_level_values("datetime").unique())[:5]}\n')
            debug_f.close()

        # 对齐到统一日期范围（所有数据源等长）
        # 手动重建索引以绕过 "cannot include dtype 'M' in a buffer" 的 pandas 内部 bug
        full_dates = pd.DatetimeIndex(full_calendar)
        matching_dates = full_dates.intersection(df.index)
        df_aligned = pd.DataFrame(index=full_dates, columns=df.columns, dtype="float64")
        for col in df.columns:
            df_aligned.loc[matching_dates, col] = df.loc[matching_dates, col].values.astype(np.float64)
        df = df_aligned

        # 调试：reindex 后第一个股票 score 情况
        if idx == 0:
            debug_f = open(_debug_f, 'a')
            score_notna_re = df['score'].notna().sum()
            debug_f.write(f'After reindex: score_notna={score_notna_re}, total={len(df)}\n')
            debug_f.write(f'matching_dates[:5]: {matching_dates[:5].astype(str).tolist() if len(matching_dates) > 0 else "EMPTY!"}\n')
            debug_f.close()

        # 找出真正的无效天（原本就没有数据的天，或者价格<=0.01的天，防范 1e-19 极小值脏数据，或者异常大的脏数据，或者停牌日 volume<=0）
        invalid_mask = (
            df['close'].isna() | (df['close'] <= 0.01) | (df['close'] > 1e6) |
            df['open'].isna() | (df['open'] <= 0.01) | (df['open'] > 1e6) |
            df['high'].isna() | (df['high'] <= 0.01) | (df['high'] > 1e6) |
            df['low'].isna() | (df['low'] <= 0.01) | (df['low'] > 1e6) |
            df['volume'].isna() | (df['volume'] <= 0)
        )

        # 把无效天的 score 强行置为 NaN，确保它在这天不会被策略选中买入
        df.loc[invalid_mask, 'score'] = np.nan

        # 调试：invalid_mask 后 score 情况
        if idx == 0:
            debug_f = open(_debug_f, 'a')
            score_notna_after = df['score'].notna().sum()
            invalid_count = invalid_mask.sum()
            debug_f.write(f'After invalid_mask: score_notna={score_notna_after}, invalid={invalid_count}/{len(df)}\n')
            debug_f.close()

        # 修复价格数据，过滤掉任何<=0.01的坏价格
        df.loc[invalid_mask, ['open', 'high', 'low', 'close']] = np.nan
        df[['open', 'high', 'low', 'close']] = df[['open', 'high', 'low', 'close']].ffill()
        
        # 兜底：如果连bfill都填不上（极小概率），填1.0防崩溃
        df[['open', 'high', 'low', 'close']] = df[['open', 'high', 'low', 'close']].fillna(1.0)
        
        df['volume'] = df['volume'].fillna(0)
        df['openinterest'] = 0

        # 现在 df 已经完美覆盖了 full_calendar，没有NaN价格，没有0价
        data = QlibPandasData(dataname=df, name=inst, timeframe=bt.TimeFrame.Days)
        cerebro.adddata(data)
        added_count += 1
            
    print(f"成功加载了 {added_count} 个股票的数据源。")
    # 诊断数据起始日期
    min_date = pd.Timestamp('2099-01-01')
    max_min_date = pd.Timestamp('1900-01-01')
    for d in cerebro.datas:
        d_min = d.p.dataname.index.min()
        min_date = min(min_date, d_min)
        max_min_date = max(max_min_date, d_min)
    print(f"[DEBUG] 数据最早起始日: {min_date}, 最晚起始日: {max_min_date}")
    has_superplot = False
    if SuperPlot is not None:
        cerebro.addanalyzer(SuperPlot, 
                            server_url=server_url,
                            autoconnect=True,
                            save_file=None,             # 只保留双前端通用结果文件，避免额外 debug JSON
                            timeframe=timeframe_label,
                            max_points=0)  # 0 表示不裁剪，保留全部历史数据，方便前端懒加载
        has_superplot = True
        print("已成功挂载 SuperPlot 分析器，将尝试向前端系统上传回测结果。")
    else:
        print("警告: 未找到 SuperPlot 分析器，请确认 backtrader_superplot 路径配置正确。")
        
    # 添加其他常用分析器
    cerebro.addanalyzer(bt.analyzers.TradeAnalyzer, _name='tradeanalyzer')
    cerebro.addanalyzer(bt.analyzers.DrawDown, _name='drawdown')
    cerebro.addanalyzer(bt.analyzers.TimeReturn, _name='returns')
    # annualize=True：backtrader 默认输出单日 Sharpe，需 ×√252 转为年化口径
    cerebro.addanalyzer(bt.analyzers.SharpeRatio, _name='sharpe', timeframe=bt.TimeFrame.Days, riskfreerate=0.0, annualize=True)
    # 注意：不添加 SQN 分析器，因其内部 Calmar 计算在净值归零时会 math.log(负数) 崩溃
        
    print(f"=== 开始回测 ===")
    print(f"初始资金: {cerebro.broker.get_value():.2f}")
    # 所有数据已经完全对齐，可以安全使用向量化模式加速
    try:
        results = cerebro.run()
    except Exception as e:
        print(f"[回测异常] {e}")
        print("回测运行过程中出现异常，将尝试输出已计算的中间结果。")
        results = None
    final_value = cerebro.broker.get_value()
    print(f"期末资金: {final_value:.2f}")
    
    if results:
        _print_backtest_report(results[0], initial_cash, final_value)

        # 保存双前端通用回测结果（A 股看板 + SuperPlotView）
        if has_superplot:
            try:
                sp_data = results[0].analyzers.superplot.get_analysis()
                out_path = _export_universal_bt_json(
                    sp_data,
                    getattr(results[0], 'all_orders', []),
                    initial_cash,
                    output_dir,
                    result_file_name,
                )
                print(f"回测结果已保存至: {out_path}")
                print("该 JSON 可直接对接 A股看板 plans/backtest_results 与 SuperPlotView goodbacktest。")
            except Exception as e:
                print(f"保存回测结果失败: {e}")
            
    return cerebro, results

def run_duckdb_backtrader(
    ts_codes: list,
    duckdb_path: str = None,
    start_date: str = '2020-01-01',
    end_date: str = '2025-12-31',
    benchmark_code: str = '000300.SH',
    strategy_class=bt.Strategy, 
    strategy_params=None,
    initial_cash=100000.0,
    commission=CFG_COMMISSION,
    set_slippage_perc=0.0,
    server_url='http://localhost:5888/api/backtest/upload',
    timeframe_label='1d',
    output_dir='./bt_output',
    result_file_name='backtest_result.json'
):
    """
    专为 A 股设计的常规 Backtrader 回测引擎。
    直接从本地 DuckDB 读取数据，无需经过 Qlib 预测阶段。
    
    参数:
        ts_codes: 需要回测的股票代码列表，例如 ['000001.SZ', '600000.SH']
        duckdb_path: DuckDB 数据库文件路径（默认使用 config.py 中的 DUCKDB_PATH）
        start_date: 回测起始日期 'YYYY-MM-DD'
        end_date: 回测结束日期 'YYYY-MM-DD'
        benchmark_code: 基准标的代码（默认沪深300），用于 SuperPlot 对比展示
        strategy_class: 回测策略类
        strategy_params: 策略参数字典
        ... 其他参数同 run_qlib_backtrader
    """
    cerebro = bt.Cerebro()
    cerebro.broker.setcash(initial_cash)
    cerebro.broker.setcommission(commission=commission)
    # 禁止做空：A股不允许融券卖空
    cerebro.broker.set_shortcash(False)
    
    if set_slippage_perc > 0:
        cerebro.broker.set_slippage_perc(set_slippage_perc)
    
    if strategy_params is None:
        strategy_params = {}
    cerebro.addstrategy(strategy_class, **strategy_params)

    print(f"正在连接 ClickHouse+DuckDB...")
    try:
        from qlworks.config import CH_HOST, CH_PORT, CH_USER, CH_PASSWORD, CH_DATABASE, DUCKDB_PATH as CFG_DUCKDB_PATH
        import clickhouse_connect
        ch_client = clickhouse_connect.get_client(
            host=CH_HOST,
            port=CH_PORT,
            user=CH_USER,
            password=CH_PASSWORD,
            database=CH_DATABASE
        )
    except Exception as e:
        print(f"连接 ClickHouse 失败: {e}")
        return None, None

    if duckdb_path is None:
        duckdb_path = str(CFG_DUCKDB_PATH)

    def fetch_data(code):
        query = f"""
            SELECT trade_date as datetime, open, high, low, close, vol as volume
            FROM daily_prices
            WHERE ts_code = '{code}'
              AND trade_date BETWEEN '{start_date}' AND '{end_date}'
            ORDER BY trade_date
        """
        try:
            arrow_table = ch_client.query_arrow(query)
            conn = duckdb.connect()
            conn.register("kline_data", arrow_table)
            df = conn.execute("SELECT * FROM kline_data").df()
            conn.close()
            if not df.empty:
                df['datetime'] = pd.to_datetime(df['datetime'])
                df = df.set_index('datetime')
                for col in ['open', 'high', 'low', 'close', 'volume']:
                    df[col] = pd.to_numeric(df[col], errors='coerce')
                df['openinterest'] = 0
            return df
        except Exception as e:
            print(f"查询 {code} 失败: {e}")
            return pd.DataFrame()

    # 1. 优先添加基准数据
    if benchmark_code:
        print(f"拉取基准数据: {benchmark_code}")
        df_bench = fetch_data(benchmark_code)
        if not df_bench.empty:
            data_bench = QlibPandasData(dataname=df_bench, name='benchmark', timeframe=bt.TimeFrame.Days)
            cerebro.adddata(data_bench)
            print(f"已加载基准数据 ({benchmark_code})")
        else:
            print(f"警告: 未找到基准 {benchmark_code} 的数据")

    # 2. 添加标的股票数据
    added_count = 0
    for code in ts_codes:
        df = fetch_data(code)
        if not df.empty:
            data = bt.feeds.PandasData(dataname=df, name=code, timeframe=bt.TimeFrame.Days)
            cerebro.adddata(data)
            added_count += 1
            print(f"已加载标的数据: {code} ({len(df)} 行)")
        else:
            print(f"跳过无数据标的: {code}")
    
    if added_count == 0:
        print("错误: 没有加载到任何有效标的数据，回测终止。")
        return None, None
        
    print(f"成功加载了 {added_count} 只标的股票。")

    # 尝试加载 SuperPlot 分析器
    has_superplot = False
    if SuperPlot is not None:
        cerebro.addanalyzer(SuperPlot, 
                            server_url=server_url,
                            autoconnect=True,
                            save_file=None,
                            timeframe=timeframe_label,
                            max_points=0)
        has_superplot = True
        print("已成功挂载 SuperPlot 分析器，将尝试向前端系统上传回测结果。")
    else:
        print("警告: 未找到 SuperPlot 分析器，请确认 backtrader_superplot 路径配置正确。")
        
    # 添加其他常用分析器
    cerebro.addanalyzer(bt.analyzers.TradeAnalyzer, _name='tradeanalyzer')
    cerebro.addanalyzer(bt.analyzers.DrawDown, _name='drawdown')
    cerebro.addanalyzer(bt.analyzers.TimeReturn, _name='returns')
    # annualize=True：backtrader 默认输出单日 Sharpe，需 ×√252 转为年化口径
    cerebro.addanalyzer(bt.analyzers.SharpeRatio, _name='sharpe', timeframe=bt.TimeFrame.Days, riskfreerate=0.0, annualize=True)
    # 注意：不添加 SQN 分析器，因其内部 Calmar 计算在净值归零时会 math.log(负数) 崩溃
        
    print(f"=== 开始回测 ===")
    print(f"初始资金: {cerebro.broker.get_value():.2f}")
    # runonce=False: 逐行处理兼容不等长数据
    try:
        results = cerebro.run(runonce=False)
    except Exception as e:
        print(f"[回测异常] {e}")
        print("回测运行过程中出现异常，将尝试输出已计算的中间结果。")
        results = None
    final_value = cerebro.broker.get_value()
    print(f"期末资金: {final_value:.2f}")
    
    if results:
        _print_backtest_report(results[0], initial_cash, final_value)

        # 保存双前端通用回测结果（A 股看板 + SuperPlotView）
        if has_superplot:
            try:
                sp_data = results[0].analyzers.superplot.get_analysis()
                out_path = _export_universal_bt_json(
                    sp_data,
                    getattr(results[0], 'all_orders', []),
                    initial_cash,
                    output_dir,
                    result_file_name,
                )
                print(f"回测结果已保存至: {out_path}")
                print("该 JSON 可直接对接 A股看板 plans/backtest_results 与 SuperPlotView goodbacktest。")
            except Exception as e:
                print(f"保存回测结果失败: {e}")

    return cerebro, results
