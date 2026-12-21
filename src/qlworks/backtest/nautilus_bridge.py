"""NautilusTrader 2.x 回测桥接（Qlib 侧，Python 3.12）。

职责：
    1. 把 Qlib 的预测分数与行情字典清洗成长表 parquet；
    2. 以子进程调用 Nautilus 环境（Python 3.13）执行 ``nautilus_side/_runner_entry.py``；
    3. 读回中间结果，组装成与 ``run_qlib_backtrader`` 完全一致的双前端通用 JSON
       （schema_version='2.0'、kind='backtest_result'），并返回兼容的 (engine, results)。

设计说明：
    - 两套环境零污染：本模块只依赖 qlib 侧已有依赖，Nautilus 侧由独立解释器执行；
    - 清洗链路与 ``run_qlib_backtrader`` 保持一致（ST/次新过滤、无效天处理、价格 ffill），
      保证两个后端在同一份数据上可比；
    - Nautilus 的 ``returns_series`` 是自然日序列（含周末 0 收益），这里按「行情出现过的
      交易日」重索引后再复利，得到与 Backtrader 交易日口径一致的净值曲线；
    - ``metrics_data.total_pnl`` 不使用 Nautilus 的 ``stats_pnls``（实测严重失真），
      改由 FIFO 重建的平仓明细汇总，其余指标按 SuperPlot 的口径逐条复算。

边界与注意：
    - 仅支持 ``EnhancedQlibStrategy`` 的等价逻辑；传入其它策略类时给出告警并回退到等价逻辑；
    - 子进程失败时抛出 RuntimeError，并附带 Nautilus 侧 stdout/stderr 片段；
    - 滑点 ``set_slippage_perc`` 由 Nautilus 侧 ``PercentSlippageFillModel`` 复刻：
      按比例偏移 bar 收盘成交价，价格按最小报价精度就近取整并保证方向不利。
"""
from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from qlworks.config import STAMP_DUTY, COMMISSION as CFG_COMMISSION
from qlworks.pipeline_config import FILTER_ST, FILTER_NEW_STOCKS

from .bt_strategy import EnhancedQlibStrategy
from .bt_runner import _build_trades_from_orders

# ---------------- 常量 ----------------
_SIDE_DIR = Path(__file__).resolve().parent / "nautilus_side"
_ENTRY_SCRIPT = _SIDE_DIR / "_runner_entry.py"
_STRATEGY_FILE = _SIDE_DIR / "_strategy.py"
_DEFAULT_NAUTILUS_PYTHON = r"E:\Quant\NautilusTrader\.venv\Scripts\python.exe"

_PRICE_COLS = ["open", "high", "low", "close"]


# ==================== 环境与数据准备 ====================
def _resolve_nautilus_python() -> str:
    """定位 Nautilus 解释器（优先环境变量 NAUTILUS_PYTHON）。

    返回:
        str: 可执行文件绝对路径
    异常:
        FileNotFoundError: 未找到解释器时抛出，提示通过环境变量指定
    """
    candidate = os.environ.get("NAUTILUS_PYTHON") or _DEFAULT_NAUTILUS_PYTHON
    if not Path(candidate).exists():
        raise FileNotFoundError(
            f"未找到 NautilusTrader 解释器: {candidate}；"
            "请设置环境变量 NAUTILUS_PYTHON 指向其 venv 的 python.exe"
        )
    return candidate


def _prep_index(df: pd.DataFrame) -> pd.DataFrame:
    """把数据源索引统一成单层 DatetimeIndex(name='datetime')，并去重。"""
    out = df.copy()
    if isinstance(out.index, pd.MultiIndex):
        out.index = out.index.droplevel("instrument")
    if "datetime" in out.columns:
        out = out.set_index("datetime")
    elif out.index.name != "datetime":
        out.index = pd.to_datetime(out.index)
        out.index.name = "datetime"
    return out[~out.index.duplicated(keep="first")]


def _align_and_clean(df: pd.DataFrame, full_calendar: pd.DatetimeIndex) -> pd.DataFrame:
    """把单只标的的数据对齐到统一日历，并执行与 Backtrader 后端一致的脏数据处理。

    入参:
        df: 已完成 score join 的数据（索引为 datetime）
        full_calendar: 预测数据中的交易日序列
    返回:
        DataFrame: 索引为 full_calendar；价格已 ffill（兜底 1.0），volume 缺失置 0
    边界:
        价格 <=0.01 或 >1e6、volume<=0 视为无效天：价格置 NaN 后 ffill，
        同时把该天的 score 置 NaN，避免策略在无效天选股
    """
    matching = full_calendar.intersection(df.index)
    out = pd.DataFrame(index=full_calendar, columns=df.columns, dtype="float64")
    for col in df.columns:
        out.loc[matching, col] = df.loc[matching, col].values.astype(np.float64)

    invalid = (
        out["close"].isna() | (out["close"] <= 0.01) | (out["close"] > 1e6) |
        out["open"].isna() | (out["open"] <= 0.01) | (out["open"] > 1e6) |
        out["high"].isna() | (out["high"] <= 0.01) | (out["high"] > 1e6) |
        out["low"].isna() | (out["low"] <= 0.01) | (out["low"] > 1e6) |
        out["volume"].isna() | (out["volume"] <= 0)
    )
    if "score" in out.columns:
        out.loc[invalid, "score"] = np.nan
    out.loc[invalid, _PRICE_COLS] = np.nan
    out[_PRICE_COLS] = out[_PRICE_COLS].ffill().fillna(1.0)
    out["volume"] = out["volume"].fillna(0.0)
    return out


def _build_long_tables(pred_df: pd.DataFrame, price_df_dict: dict):
    """清洗行情/分数并展开成长表。

    返回:
        (bars_df, scores_df, full_calendar, benchmark_code)
        bars_df: [code, date, open, high, low, close, volume]
        scores_df: [code, date, score]（仅保留有效分数）
    """
    full_calendar = pd.DatetimeIndex(
        sorted(pred_df.index.get_level_values("datetime").unique())
    )

    bar_frames, score_frames = [], []
    for inst, price_df in price_df_dict.items():
        df = _prep_index(price_df)
        if "score" not in df.columns:
            instruments = pred_df.index.get_level_values("instrument")
            if inst in instruments:
                inst_pred = pred_df.xs(inst, level="instrument")
                if "score" not in inst_pred.columns and len(inst_pred.columns) == 1:
                    inst_pred.columns = ["score"]
                df = df.join(inst_pred["score"], how="left")
            else:
                df["score"] = np.nan

        aligned = _align_and_clean(df, full_calendar)

        bars = aligned[["open", "high", "low", "close", "volume"]].reset_index()
        bars.columns = ["date"] + _PRICE_COLS + ["volume"]
        bars.insert(0, "code", str(inst))
        bar_frames.append(bars)

        scores = aligned["score"].dropna()
        if not scores.empty:
            score_frames.append(pd.DataFrame({
                "code": str(inst), "date": scores.index, "score": scores.to_numpy(dtype="float64"),
            }))

    bars_df = pd.concat(bar_frames, ignore_index=True) if bar_frames else pd.DataFrame()
    scores_df = pd.concat(score_frames, ignore_index=True) if score_frames else pd.DataFrame(
        columns=["code", "date", "score"])
    return bars_df, scores_df, full_calendar


# ==================== 指标复算（对齐 SuperPlot 口径） ====================
def _drawdown_stats(values: list) -> dict:
    """由净值序列计算回撤结构（当前回撤 + 最大回撤，含持续长度与金额）。"""
    if not values:
        return {"len": 0, "drawdown": 0.0, "moneydown": 0.0,
                "max": {"len": 0, "drawdown": 0.0, "moneydown": 0.0}}
    peak = float(values[0])
    cur_len, cur_dd, cur_amt = 0, 0.0, 0.0
    max_len, max_dd, max_amt = 0, 0.0, 0.0
    for v in values:
        v = float(v)
        if v >= peak:
            peak = v
            cur_len, cur_dd, cur_amt = 0, 0.0, 0.0
            continue
        cur_len += 1
        cur_amt = peak - v
        cur_dd = cur_amt / peak * 100.0 if peak > 0 else 0.0
        if cur_dd > max_dd:
            max_len, max_dd, max_amt = cur_len, cur_dd, cur_amt
    return {
        "len": cur_len, "drawdown": cur_dd, "moneydown": cur_amt,
        "max": {"len": max_len, "drawdown": max_dd, "moneydown": max_amt},
    }


def _hold_bars(trades: list, day_index: dict) -> list:
    """按交易日索引差计算每笔平仓的持仓 bar 数（至少 1）。"""
    out = []
    for t in trades:
        a = day_index.get(str(t.get("open_datetime", ""))[:10])
        b = day_index.get(str(t.get("close_datetime", ""))[:10])
        out.append(max((b - a) if (a is not None and b is not None) else 1, 1))
    return out


def _trade_analyzer(trades: list, open_count: int, day_index: dict) -> dict:
    """由 FIFO 平仓明细重建 TradeAnalyzer 结构（字段与 Backtrader 同名同义）。"""
    pnls = [float(t["pnl"]) for t in trades]
    comms = [float(t["commission"]) for t in trades]
    won = [p for p in pnls if p > 0]
    lost = [p for p in pnls if p < 0]
    n_closed = len(pnls)
    net_total = float(sum(pnls))
    gross_total = float(sum(pnls) + sum(comms))
    holds = _hold_bars(trades, day_index)
    won_hold = [h for h, p in zip(holds, pnls) if p > 0]
    lost_hold = [h for h, p in zip(holds, pnls) if p < 0]

    def _agg(vals):
        return {"total": sum(vals), "average": (sum(vals) / len(vals)) if vals else 0.0,
                "max": max(vals) if vals else 0.0}

    def _len_block(vals):
        return {
            "total": sum(vals), "average": (sum(vals) / len(vals)) if vals else 0.0,
            "max": max(vals) if vals else 0, "min": min(vals) if vals else 0,
        }

    won_block = {"total": len(won), "pnl": _agg(won)}
    lost_block = {"total": len(lost), "pnl": _agg(lost)}
    return {
        "total": {"total": n_closed + open_count, "open": open_count, "closed": n_closed},
        "streak": {
            "won": {"current": _current_streak(pnls, positive=True),
                    "longest": _longest_streak(pnls, positive=True)},
            "lost": {"current": _current_streak(pnls, positive=False),
                     "longest": _longest_streak(pnls, positive=False)},
        },
        "pnl": {
            "gross": {"total": gross_total,
                      "average": (gross_total / n_closed) if n_closed else 0.0},
            "net": {"total": net_total,
                    "average": (net_total / n_closed) if n_closed else 0.0},
        },
        "won": won_block,
        "lost": lost_block,
        "long": {
            "total": n_closed,
            "pnl": {"total": net_total,
                    "average": (net_total / n_closed) if n_closed else 0.0,
                    "won": won_block["pnl"], "lost": lost_block["pnl"]},
            "won": len(won), "lost": len(lost),
        },
        "short": {
            "total": 0,
            "pnl": {"total": 0.0, "average": 0.0,
                    "won": {"total": 0.0, "average": 0.0, "max": 0.0},
                    "lost": {"total": 0.0, "average": 0.0, "max": 0.0}},
            "won": 0, "lost": 0,
        },
        "len": {
            **_len_block(holds),
            "won": _len_block(won_hold),
            "lost": _len_block(lost_hold),
            "long": {
                **_len_block(holds),
                "won": _len_block(won_hold),
                "lost": _len_block(lost_hold),
            },
            "short": {
                "total": 0, "average": 0.0, "max": 0, "min": 2**63 - 1,
                "won": {"total": 0, "average": 0.0, "max": 0, "min": 2**63 - 1},
                "lost": {"total": 0, "average": 0.0, "max": 0, "min": 2**63 - 1},
            },
        },
    }


def _current_streak(pnls: list, positive: bool) -> int:
    """末尾连续盈利/亏损笔数。"""
    n = 0
    for p in reversed(pnls):
        if (p > 0) if positive else (p < 0):
            n += 1
        else:
            break
    return n


def _longest_streak(pnls: list, positive: bool) -> int:
    """历史最长连续盈利/亏损笔数。"""
    best = cur = 0
    for p in pnls:
        if (p > 0) if positive else (p < 0):
            cur += 1
            best = max(best, cur)
        else:
            cur = 0
    return best


def _daily_returns(values: list) -> list:
    """净值序列 → 逐日简单收益（首日 0.0）。"""
    out = [0.0]
    for i in range(1, len(values)):
        prev, cur = float(values[i - 1]), float(values[i])
        out.append((cur - prev) / prev if prev > 0 else 0.0)
    return out


def _calc_metrics(equity: list, rets: list, trades: list, ta: dict, dd: dict,
                  initial_cash: float, day_dates: list) -> dict:
    """按 SuperPlot 口径复算全部指标（total_roi/annual_roi/volatility 为小数）。"""
    start_val = float(initial_cash)
    end_val = float(equity[-1]) if equity else start_val
    total_roi = (end_val - start_val) / start_val if start_val > 0 else 0.0

    annual_roi = None
    if day_dates and len(day_dates) > 1:
        days = (day_dates[-1] - day_dates[0]).total_seconds() / 86400.0
        if days > 0 and start_val > 0:
            annual_roi = math.pow(end_val / start_val, 365.0 / days) - 1.0

    daily = rets[1:] if len(rets) > 1 else []
    mean_ret = float(np.mean(daily)) if daily else 0.0
    std_ret = float(np.std(daily)) if daily else 0.0
    volatility = std_ret * math.sqrt(252) if daily else None
    sharpe = (mean_ret / std_ret * math.sqrt(252)) if std_ret > 0 else None

    sortino = None
    if daily:
        downside = [x for x in daily if x < 0]
        down_dev = math.sqrt(sum(x * x for x in downside) / len(daily)) * math.sqrt(252)
        if down_dev > 0:
            sortino = (mean_ret * 252) / down_dev

    max_dd = dd.get("max", {}).get("drawdown", 0.0)
    calmar = (annual_roi * 100.0 / max_dd) if (annual_roi is not None and max_dd > 0) else None

    won_avg = ta["won"]["pnl"]["average"]
    lost_avg = abs(ta["lost"]["pnl"]["average"])
    avg_pl_ratio = (won_avg / lost_avg) if lost_avg > 0 else (999.0 if won_avg > 0 else None)

    pnls = [float(t["pnl"]) for t in trades]
    sqn = None
    if len(pnls) > 1:
        std_pnl = float(np.std(pnls))
        if std_pnl > 0:
            sqn = math.sqrt(len(pnls)) * (float(np.mean(pnls)) / std_pnl)

    return {
        "initial_capital": start_val,
        "final_value": end_val,
        "total_pnl": ta["pnl"]["net"]["total"],
        "total_roi": total_roi,
        "annual_roi": annual_roi,
        "max_drawdown": max_dd,
        "profit_factor": _ratio(ta["won"]["pnl"]["total"], abs(ta["lost"]["pnl"]["total"])),
        "win_rate": (ta["won"]["total"] / ta["total"]["total"] * 100.0) if ta["total"]["total"] else 0.0,
        "sharpe_ratio": round(sharpe, 4) if sharpe is not None else None,
        "volatility": volatility,
        "sortino_ratio": sortino,
        "calmar_ratio": calmar,
        "max_loss_streak": ta["streak"]["lost"]["longest"],
        "total_trades": len(trades),
        "avg_pl_ratio": avg_pl_ratio,
        "avg_pl": ta["pnl"]["net"]["average"],
        "sqn": sqn,
    }


def _ratio(numerator: float, denominator: float):
    """盈亏比：分母为 0 时按 SuperPlot 约定返回 999 或空值。"""
    if denominator > 0:
        return numerator / denominator
    return 999.0 if numerator > 0 else None


# ==================== 图表辅助数据 ====================
def _ohlcv_from_frame(frame: pd.DataFrame) -> list:
    """DataFrame（DatetimeIndex + OHLCV）→ 前端 ohlcv_data 列表。"""
    out = []
    for dt, row in frame.iterrows():
        out.append({
            "datetime": pd.Timestamp(dt).isoformat(),
            "open": float(row["open"]), "high": float(row["high"]),
            "low": float(row["low"]), "close": float(row["close"]),
            "volume": float(row["volume"]),
        })
    return out


def _indicator_entry(ind_id: str, name: str, line_name: str, values: list, subplot: bool) -> dict:
    """构造 indicators_data 单条目（字段与 SuperPlot 输出保持一致）。"""
    data = [None if (v is None or (isinstance(v, float) and not math.isfinite(v))) else float(v)
            for v in values]
    return {
        "id": ind_id, "name": name, "subplot": subplot,
        "background": None, "render_lines": None,
        "lines": [{
            "name": line_name, "color": None, "width": None, "method": None,
            "marker": None, "marker_position": None, "marker_shape": None,
            "marker_text": None, "marker_size": None, "style": None,
            "price_scale_id": None, "price_format": None, "opacity": None,
            "data": data,
        }],
    }


def _wilder_atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int) -> list:
    """Wilder ATR（与策略内部口径一致），返回 list 便于直接落盘。"""
    prev_close = close.shift(1)
    tr = pd.concat([(high - low).abs(), (high - prev_close).abs(), (low - prev_close).abs()],
                   axis=1).max(axis=1).to_numpy(dtype="float64")
    out = [float("nan")] * len(tr)
    if len(tr) < period:
        return out
    seed = float(np.nanmean(tr[:period]))
    out[period - 1] = seed
    prev = seed
    for i in range(period, len(tr)):
        v = tr[i] if math.isfinite(tr[i]) else prev
        prev = prev + (v - prev) / period
        out[i] = prev
    return out


def _build_indicators(first_frame: pd.DataFrame, atr_period: int) -> list:
    """复现 SuperPlot 的两个指标条目：首只标的的 ATR 与 20 日量均线。"""
    high = first_frame["high"].astype("float64")
    low = first_frame["low"].astype("float64")
    close = first_frame["close"].astype("float64")
    volume = first_frame["volume"].astype("float64")
    atr = _wilder_atr(high, low, close, atr_period)
    # Backtrader 的 ATR 线在预热期为 0.0（不是 null），这里按同口径展示
    atr_disp = [0.0 if not math.isfinite(v) else v for v in atr]
    sma = volume.rolling(20, min_periods=20).mean().to_numpy(dtype="float64")
    return [
        _indicator_entry("ATR_0_subplot", "ATR", "atr", atr_disp, True),
        _indicator_entry("SMA_0_overlay", "SMA", "sma", list(sma), False),
    ]


def _strategy_source() -> tuple:
    """读取 Nautilus 策略源码与文件名（失败时返回占位文本）。"""
    try:
        src = _STRATEGY_FILE.read_text(encoding="utf-8")
        idx = src.find("class EnhancedQlibNautilusStrategy")
        code = src[idx:] if idx >= 0 else src
        desc = ""
        start = code.find('"""')
        if start >= 0:
            end = code.find('"""', start + 3)
            if end > start:
                desc = code[start + 3:end]
        return code, str(_STRATEGY_FILE).replace("\\", "/"), desc
    except OSError:
        return "", str(_STRATEGY_FILE).replace("\\", "/"), ""


# ==================== 返回对象垫片（兼容 backtrader 调用方） ====================
class _AnalyzerShim:
    """模拟 backtrader Analyzer：仅提供 get_analysis()。"""

    def __init__(self, analysis: dict):
        self._analysis = analysis

    def get_analysis(self) -> dict:
        return self._analysis


class _AnalyzersShim:
    """模拟 strategy.analyzers：属性名即分析器名。"""

    def __init__(self, analysis_data: dict):
        for name, value in analysis_data.items():
            setattr(self, name, _AnalyzerShim(value))


class _StrategyResultShim:
    """模拟 cerebro.run() 返回的策略实例（供 ensemble 等调用方读取指标）。"""

    def __init__(self, analysis_data: dict, orders: list):
        self.analyzers = _AnalyzersShim(analysis_data)
        self.all_orders = orders


class _BrokerShim:
    """模拟 broker 的取值接口。"""

    def __init__(self, final_value: float):
        self._final_value = float(final_value)

    def get_value(self) -> float:
        return self._final_value

    def getcash(self) -> float:
        # Nautilus CASH 账户的现金口径无法在结束后精确回推，这里退化为净值
        return self._final_value


class _EngineShim:
    """模拟 Cerebro：仅暴露 broker 与 datas。"""

    def __init__(self, final_value: float):
        self.broker = _BrokerShim(final_value)
        self.datas = []


# ==================== 主流程 ====================
def _json_safe_params(params: dict) -> dict:
    """仅保留可 JSON 序列化的基础类型参数。"""
    return {k: v for k, v in (params or {}).items()
            if isinstance(v, (str, int, float, bool)) or v is None}


def run_qlib_nautilus(
    pred_df: pd.DataFrame,
    price_df_dict: dict,
    benchmark_df: pd.DataFrame = None,
    strategy_params=None,
    initial_cash: float = 100000.0,
    commission: float = CFG_COMMISSION,
    stamp_duty: float = STAMP_DUTY,
    set_slippage_perc: float = 0.001,
    timeframe_label: str = "1d",
    output_dir: str = "./bt_output",
    start_date=None,
    end_date=None,
    result_file_name: str = "backtest_result.json",
    nautilus_python: str = None,
) -> tuple:
    """运行 NautilusTrader 2.x 回测，产出与 Backtrader 后端一致的双前端通用 JSON。

    入参:
        pred_df: MultiIndex ['datetime','instrument'] + 'score' 列的预测结果
        price_df_dict: {股票代码: OHLCV DataFrame}
        benchmark_df: 基准日线（用于 ohlcv_data 展示），可为空
        strategy_params: 策略参数（与 EnhancedQlibStrategy.params 同名）
        initial_cash / commission / stamp_duty: 资金与费率
        set_slippage_perc: 按比例滑点（默认 0.001），由 Nautilus 侧成交模型施加
        timeframe_label: 时间框标签
        output_dir: 结果目录
        start_date / end_date: 保留入参；实际区间由 pred_df 决定（与 Backtrader 一致）
        result_file_name: 通用 JSON 文件名
        nautilus_python: 覆盖 Nautilus 解释器路径
    返回:
        (engine, results): 兼容 (cerebro, [strategy]) 的垫片对象
    异常:
        FileNotFoundError: 未找到 Nautilus 解释器
        RuntimeError: 行情为空或子进程执行失败
    """
    if strategy_params is None:
        strategy_params = {}

    full_calendar = pd.DatetimeIndex(
        sorted(pred_df.index.get_level_values("datetime").unique())
    )
    if len(full_calendar) == 0:
        raise RuntimeError("pred_df 为空，无法回测")

    # [Filter] 与 Backtrader 后端一致的 ST/次新二次过滤
    from qlworks.factors.filter_utils import filter_codes_post
    all_instruments = pred_df.index.get_level_values("instrument").unique().tolist()
    kept = set(filter_codes_post(
        all_instruments, str(full_calendar[0].date()),
        filter_new_stocks=FILTER_NEW_STOCKS, filter_st=FILTER_ST,
    ))
    pred_df = pred_df[pred_df.index.get_level_values("instrument").isin(kept)]
    price_df_dict = {k: v for k, v in price_df_dict.items() if k in kept}
    print(f"  [Filter] 新股过滤后: {len(kept)} / {len(all_instruments)} 只股票")
    print(f"回测日期范围: {full_calendar.min().date()} ~ {full_calendar.max().date()} "
          f"({len(full_calendar)} 个交易日)")

    bars_df, scores_df, full_calendar = _build_long_tables(pred_df, price_df_dict)
    if bars_df.empty:
        raise RuntimeError("行情长表为空，无法回测")

    # 基准收盘序列（olhcv 展示用），口径同 Backtrader：无效天 ffill、volume 置 0
    bench_frame = None
    if benchmark_df is not None and not benchmark_df.empty:
        bench_raw = _prep_index(benchmark_df)
        bench_frame = _align_and_clean(bench_raw, full_calendar)

    work_dir = Path(tempfile.mkdtemp(prefix="nautilus_bt_", dir=str(output_dir) if os.path.isdir(output_dir) else None))
    try:
        bars_path = work_dir / "bars.parquet"
        scores_path = work_dir / "scores.parquet"
        result_path = work_dir / "result.json"
        job_path = work_dir / "job.json"
        bars_df.to_parquet(bars_path, index=False)
        scores_df.to_parquet(scores_path, index=False)

        job = {
            "bars_path": str(bars_path),
            "scores_path": str(scores_path),
            "output_path": str(result_path),
            "catalog_dir": str(work_dir / "_catalog"),
            "venue": "ASHARE",
            "currency": "CNY",
            "initial_cash": float(initial_cash),
            "commission": float(commission),
            "stamp_duty": float(stamp_duty),
            "slippage_perc": float(set_slippage_perc),
            "strategy_params": _json_safe_params(strategy_params),
        }
        job_path.write_text(json.dumps(job, ensure_ascii=False, indent=2), encoding="utf-8")

        python_exe = nautilus_python or _resolve_nautilus_python()
        print(f"=== 启动 NautilusTrader 回测 | {python_exe} ===")
        proc = subprocess.run(
            [python_exe, str(_ENTRY_SCRIPT), str(job_path)],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        )
        _print_child_log(proc)
        if proc.returncode != 0 or not result_path.exists():
            raise RuntimeError(
                f"Nautilus 回测子进程失败(exit={proc.returncode})\n"
                f"--- stderr ---\n{(proc.stderr or '')[-4000:]}"
            )
        payload = json.loads(result_path.read_text(encoding="utf-8"))
        return _assemble_result(
            payload, bars_df, bench_frame, full_calendar,
            initial_cash, output_dir, result_file_name, strategy_params, timeframe_label,
        )
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


def _print_child_log(proc) -> None:
    """打印 Nautilus 子进程输出的尾部，避免刷屏。"""
    text = (proc.stdout or "").strip()
    if not text:
        return
    lines = text.splitlines()
    tail = lines[-8:] if proc.returncode == 0 else lines[-60:]
    print(f"--- Nautilus 日志（共 {len(lines)} 行，显示尾部 {len(tail)} 行）---")
    for line in tail:
        # 控制台可能为 GBK，遇到不可编码字符时降级替换，避免父进程崩溃
        print(line.encode("gbk", "replace").decode("gbk"))


def _assemble_result(payload: dict, bars_df: pd.DataFrame, bench_frame,
                     full_calendar: pd.DatetimeIndex, initial_cash: float,
                     output_dir: str, result_file_name: str, strategy_params: dict,
                     timeframe_label: str = "1d") -> tuple:
    """把 Nautilus 中间结果组装为双前端通用 JSON，并返回兼容垫片对象。"""
    from .bt_runner import _export_universal_bt_json

    # 1. 交易日口径的净值曲线（Nautilus returns_series 为自然日，需重索引）
    day_strs = [pd.Timestamp(d).strftime("%Y-%m-%d") for d in full_calendar]
    raw_returns = payload.get("returns_series") or {}
    equity, perf_dates = [], []
    value = float(initial_cash)
    for i, day in enumerate(day_strs):
        value *= 1.0 + float(raw_returns.get(day, 0.0))
        equity.append(value)
        perf_dates.append(pd.Timestamp(f"{day}T00:00:00"))

    rets = _daily_returns(equity)
    portfolio_data = [{"datetime": d.isoformat(), "value": round(v, 2)}
                      for d, v in zip(perf_dates, equity)]
    returns_map = {d.isoformat(): r for d, r in zip(perf_dates, rets)}

    # 2. 订单规范化 + FIFO 平仓重建
    orders = []
    for o in payload.get("orders") or []:
        item = dict(o)
        item["stock_code"] = item.get("stock_code") or item.get("code") or ""
        item["stock_name"] = item.get("stock_name") or item["stock_code"]
        orders.append(item)
    trades = _build_trades_from_orders([
        {**o, "code": o["stock_code"]} for o in orders
    ])

    net_by_code = {}
    for o in orders:
        net_by_code[o["stock_code"]] = net_by_code.get(o["stock_code"], 0.0) + float(o["size"])
    open_count = sum(1 for v in net_by_code.values() if abs(v) > 1e-9)

    day_index = {s: i for i, s in enumerate(day_strs)}
    ta = _trade_analyzer(trades, open_count, day_index)
    dd = _drawdown_stats(equity)
    metrics = _calc_metrics(equity, rets, trades, ta, dd, initial_cash, perf_dates)
    analysis_data = {
        "tradeanalyzer": ta,
        "drawdown": dd,
        "returns": returns_map,
        "sharpe": {"sharperatio": metrics["sharpe_ratio"]},
        "sqn": {"sqn": metrics["sqn"]},
    }

    # 3. 图表辅助数据：首只标的指标 + 基准（或首只标的）OHLCV
    codes = sorted(set(bars_df["code"])) if not bars_df.empty else []
    first_code = codes[0] if codes else None
    first_frame = None
    if first_code is not None:
        sub = bars_df[bars_df["code"] == first_code].sort_values("date")
        first_frame = sub.set_index(pd.to_datetime(sub["date"]))
    atr_period = int(strategy_params.get("atr_period") or 14)
    indicators = _build_indicators(first_frame, atr_period) if first_frame is not None else []
    ohlcv_frame = bench_frame if bench_frame is not None else first_frame
    ohlcv_data = _ohlcv_from_frame(ohlcv_frame) if ohlcv_frame is not None else []

    code, filename, desc = _strategy_source()
    payload_out = {
        "strategy_data": {
            "name": "EnhancedQlibNautilusStrategy",
            "timeframe": timeframe_label,
            "description": desc,
            "chart_config": {},
            "code": code,
            "filename": filename,
            "data_feeds": [{"name": "benchmark", "path": "Memory/DataFrame"}] +
                          [{"name": c, "path": "Memory/DataFrame"} for c in codes],
        },
        "ohlcv_data": {"data": ohlcv_data},
        "indicators_data": indicators,
        "portfolio_data": {"data": portfolio_data},
        "analysis_data": analysis_data,
        "metrics_data": metrics,
    }

    out_path = _export_universal_bt_json(
        payload_out, orders, initial_cash, output_dir, result_file_name)

    _print_nautilus_report(metrics, len(orders), len(trades), payload)
    print(f"回测结果已保存至: {out_path}")
    return _EngineShim(metrics["final_value"]), [_StrategyResultShim(analysis_data, orders)]


def _print_nautilus_report(metrics: dict, n_orders: int, n_trades: int, payload: dict) -> None:
    """打印与 Backtrader 后端结构一致的核心绩效报告。"""
    def _pct(v):
        return f"{v * 100:.2f}%" if isinstance(v, (int, float)) else "-"

    def _num(v, nd=3):
        return f"{v:.{nd}f}" if isinstance(v, (int, float)) else "-"

    print("\n" + "=" * 40)
    print("【量化回测核心绩效报告 - NautilusTrader (Institutional Metrics)】")
    print("=" * 40)
    print(f"引擎标的数: {payload.get('instrument_count')} | bar 数: {payload.get('bar_count')} | "
          f"成交: {n_orders} 笔 | 平仓: {n_trades} 笔")
    print(f"期末资金:   {metrics['final_value']:.2f}")
    print(f"总收益率:   {metrics['total_roi'] * 100:.2f}%")
    print(f"年化收益率: {_pct(metrics['annual_roi'])}")
    print(f"最大回撤:   {metrics['max_drawdown']:.2f}%")
    print(f"夏普比率:   {_num(metrics['sharpe_ratio'])} (Sharpe Ratio)")
    print(f"系统质量:   {_num(metrics['sqn'])} (SQN)")
    print(f"交易胜率:   {metrics['win_rate']:.2f}% ({metrics['total_trades']} 笔平仓)")
    print(f"收益回撤比: {_num(metrics['calmar_ratio'], 2)} (Calmar Ratio Proxy)")
    print("=" * 40 + "\n")
