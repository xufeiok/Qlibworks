"""
pipeline_config.py — 全流程单一事实源配置（Single Source of Truth）

[定位]
  集中管理跨阶段共享的管线级参数，避免标签表达式、股票池、统计阈值等
  在 screen_factors / select_factors / train_tree-doubao / 评测 / 准入等
  多个脚本中各自硬编码，导致"幸运一致"而非"机制一致"。

[使用约定]
  - 各脚本顶部配置区优先从本模块导入共享键，再叠加脚本本地特有参数。
  - 仅收录"跨脚本必须一致"的参数；脚本独有参数（rolling_windows、模型超参、
    select_factors 的每类 top_k 等）留在各脚本本地。
"""

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from datetime import date, timedelta
from pathlib import Path

# ── 标签管线（四处必须一致：粗筛 / 精选 / 训练 / 评测）──
# T+1 开盘买入、T+5 收盘卖出；DK_L 管线 = CSNeutralize(industry+mv) → CSQuantileNorm
LABEL_EXPR = "Ref($close, -5) / Ref($open, -1) - 1"
LABEL_NAME = "LABEL_5D"

# ── 股票池（全链路统一：筛选 / 评测 / 训练 / 回测）──
INSTRUMENTS = "main_board"  # 沪深主板（沪 600/601/603/605，深 000/001/002/003），支持 PIT 格式


def load_instrument_periods(instruments: str | None = None) -> list[tuple[str, str, str]]:
    """读取 instruments 文件的 PIT 区间。

    入参:
        instruments: 股票池名称；None 使用全局 INSTRUMENTS。
    出参:
        [(股票代码, 开始日期, 结束日期), ...]；代码统一大写，日期保持 ISO 字符串。
    异常:
        文件不存在或为空时抛出异常，避免静默退化到错误股票池。
    注意:
        9999-12-31 表示仍在上市；字符串比较即可完成日期区间判断，避免超出
        pandas Timestamp 的可表示范围。
    """
    from qlworks.config import QLIB_DATA_DIR

    pool_name = instruments or INSTRUMENTS
    pool_path = Path(QLIB_DATA_DIR) / "instruments" / f"{pool_name}.txt"
    if not pool_path.exists():
        raise FileNotFoundError(f"股票池文件不存在: {pool_path}")

    rows: list[tuple[str, str, str]] = []
    for line in pool_path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if not parts:
            continue
        code = parts[0].upper()
        start = parts[1] if len(parts) > 1 else "1900-01-01"
        end = parts[2] if len(parts) > 2 else "9999-12-31"
        rows.append((code, start, end))
    if not rows:
        raise ValueError(f"股票池为空: {pool_path}")
    return rows


def resolve_instrument_codes(instruments: str | None = None) -> list[str]:
    """
    读取指定 Qlib 股票池并返回标准化代码列表。

    入参:
        instruments: 股票池名称，默认为全局 INSTRUMENTS（当前为 main_board）。

    返回:
        去重且保持升序的股票代码列表。

    异常:
        股票池文件不存在或为空时抛出异常，避免静默回退到 all.txt。
    """
    return sorted({code for code, _start, _end in load_instrument_periods(instruments)})


def filter_df_by_instrument_periods(
    df,
    instruments: str | None = None,
    *,
    periods: list[tuple[str, str, str]] | None = None,
    start_time: str | None = None,
    end_time: str | None = None,
):
    """按 PIT 股票池区间裁剪 MultiIndex(instrument, datetime) 数据。

    入参:
        df: 索引包含 instrument/datetime 的 DataFrame。
        instruments: 股票池名称；periods 非空时忽略。
        periods: 可选 [(code, start, end), ...]。
        start_time/end_time: 额外日期裁剪边界，可为空。
    出参:
        过滤后的 DataFrame；空输入或索引不匹配时原样返回。
    边界:
        9999-12-31 视为仍在上市；日期以左闭右闭比较。
    异常:
        股票池文件缺失时由 load_instrument_periods 抛出异常。
    注意:
        该函数只做行级过滤，不改变索引顺序或列结构。
    """
    if df is None or getattr(df, "empty", True):
        return df
    if not hasattr(df, "index") or not hasattr(df.index, "names"):
        return df
    if df.index.nlevels < 2:
        return df
    if "instrument" not in df.index.names or "datetime" not in df.index.names:
        return df

    import numpy as np
    import pandas as pd

    rows = periods if periods is not None else load_instrument_periods(instruments)
    start_map: dict[str, pd.Timestamp] = {}
    end_map: dict[str, pd.Timestamp] = {}
    for code, start, end in rows:
        code_u = str(code).upper()
        start_ts = pd.Timestamp(str(start)[:10])
        end_text = str(end)[:10]
        if end_text.startswith("9999") or not end_text:
            end_ts = pd.Timestamp.max
        else:
            end_ts = pd.Timestamp(end_text)
            if end_ts < start_ts:
                end_ts = pd.Timestamp.max
        start_map[code_u] = start_ts
        end_map[code_u] = end_ts

    # 先对索引层编码，再只对唯一股票做字符串归一化，避免对百万行重复 upper()。
    codes, uniques = pd.factorize(
        df.index.get_level_values("instrument"), sort=False
    )
    unique_upper = [str(code).upper() for code in uniques]
    start_lookup = pd.to_datetime(pd.Series(
        [start_map.get(str(code), pd.NaT) for code in unique_upper]
    )).to_numpy(dtype="datetime64[ns]")
    end_lookup = pd.to_datetime(pd.Series(
        [end_map.get(str(code), pd.NaT) for code in unique_upper]
    )).to_numpy(dtype="datetime64[ns]")
    starts = start_lookup[codes]
    ends = end_lookup[codes]
    dates = df.index.get_level_values("datetime").to_numpy(dtype="datetime64[ns]")
    mask = (dates >= starts) & (dates <= ends)
    if start_time:
        mask &= dates >= np.datetime64(pd.Timestamp(str(start_time)[:10]))
    if end_time:
        mask &= dates <= np.datetime64(pd.Timestamp(str(end_time)[:10]))
    return df.loc[mask]

# ── 主训练时间范围（screen / train 共用主窗口；评测端保留 2010 起的独立长窗口）──
START_TIME = "2020-01-01"
END_TIME = "2025-12-31"

# ── 因子准入数据窗口（P0：杜绝测试期数据泄漏）──
# 候选池将供给 train_tree-doubao.py 的滚动测试窗口（最早 Test_2023 起始于 2023-01-01）。
# 准入评价窗口必须严格早于 ADMISSION_CUTOFF_DATE（截止日不含），
# 否则因子的"准入决策"会用上测试期数据 → 选择偏差泄漏，Test IC 不再是真正的样本外。
ADMISSION_CUTOFF_DATE = "2023-01-01"   # 准入数据截止日（不含），须 ≤ 下游最早测试窗口起点
ADMISSION_WINDOW_YEARS = 3             # 准入评价窗口长度（年），从截止日往前推
_ADMISSION_START = date.fromisoformat(ADMISSION_CUTOFF_DATE).replace(
    year=date.fromisoformat(ADMISSION_CUTOFF_DATE).year - ADMISSION_WINDOW_YEARS
)
ADMISSION_START_DATE = _ADMISSION_START.isoformat()
MINING_START_DATE = "2010-01-01"       # 快筛挖掘起点
MINING_END_DATE = (_ADMISSION_START - timedelta(days=1)).isoformat()


@dataclass(frozen=True)
class ResearchProtocol:
    """因子研究的冻结时间协议。

    入参: 各阶段起止日期由模块级常量注入。
    出参: 不可变协议对象；version() 返回协议内容摘要。
    边界: 时间为左闭右端口径；2023+ 已被历史审计访问，标记为 touched_validation。
    异常: 无；字段类型由 dataclass 构造时校验。
    注意: 本协议只冻结研究窗口，不替代因子计算与准入实现。
    """

    mining_start: str
    mining_end: str
    admission_start: str
    admission_cutoff: str
    validation_start: str
    validation_status: str = "touched_validation"
    require_walk_forward: bool = True

    def purge_days(self, horizon: int) -> int:
        """返回该标签周期所需的最小 purge 交易日数。

        入参: horizon 为标签持有交易日数；None 按 1 处理。
        出参: 不小于 1 的整数交易日数。
        边界: 契约要求 purge >= horizon，避免标签跨训练/验证边界。
        异常: int() 转换失败时直接抛出 ValueError。
        注意: 调用方应优先使用真实交易日历计算边界。
        """
        return max(int(horizon or 1), 1)

    def version(self) -> str:
        """返回协议内容摘要，用于缓存与试次版本隔离。

        入参: 无。
        出参: 12 位十六进制 SHA1 摘要。
        边界: 字段顺序通过 sort_keys 固定，修改任一协议字段会改变摘要。
        异常: JSON 序列化失败时不捕获，确保协议错误尽早暴露。
        注意: 仅作为版本标识，不包含数据文件内容摘要。
        """
        payload = json.dumps(asdict(self), ensure_ascii=False, sort_keys=True)
        return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:12]


# ==================== A 股现货原始费率（单一真源） ====================
# 回测端（backtrader AShareCommission + slippage）与研究端成本模型共用这一组原始费率，
# 禁止在脚本里重复硬编码；需要临时调整时统一走 .env 覆盖 qlworks.config 的同名常量。
A_SHARE_STAMP_DUTY = 0.0005   # 印花税：卖出单向
A_SHARE_COMMISSION = 0.0003   # 券商佣金：买卖双向
A_SHARE_SLIPPAGE = 0.001      # 滑点：单边比例（相对成交价）


@dataclass(frozen=True)
class TransactionCostModel:
    """统一的单腿往返交易成本模型。

    入参:
        entry_bps: 单腿建仓买入费率（基点）。
        exit_bps: 单腿平仓卖出费率（基点）。
        impact_bps: 单腿完整往返的冲击成本（基点）。
    出参:
        不可变成本模型；long_short_cost_rate 返回多空组合扣费比例。
    边界:
        turnover 为多空两腿平均单边换手比例，首期建仓可取 1.0。
    异常:
        构造时若费率为非数值、非有限或负数，抛出 ValueError。
    注意:
        多空组合含两腿，单腿往返成本为 entry + exit + impact，
        组合成本 = 2 * turnover * 单腿往返成本。
    """

    entry_bps: float = 10.0
    exit_bps: float = 10.0
    impact_bps: float = 5.0

    def __post_init__(self) -> None:
        """校验并归一化费率，避免非法成本污染实验身份。"""
        for name in ("entry_bps", "exit_bps", "impact_bps"):
            try:
                value = float(getattr(self, name))
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{name} 必须是数值，当前为 {getattr(self, name)!r}") from exc
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} 必须是非负有限数，当前为 {value!r}")
            object.__setattr__(self, name, value)

    @property
    def round_trip_per_leg_bps(self) -> float:
        """返回单腿完整往返成本（基点）。"""
        return float(self.entry_bps) + float(self.exit_bps) + float(self.impact_bps)

    @classmethod
    def from_leg_round_trip_bps(cls, bps: float) -> "TransactionCostModel":
        """用单腿往返总成本构造模型，供准入门槛档位复用。"""
        return cls(entry_bps=float(bps), exit_bps=0.0, impact_bps=0.0)

    @classmethod
    def from_round_trip_cost_bps(cls, bps: float) -> "TransactionCostModel":
        """用完整往返成本构造买卖对称模型，供多头净值情景复用。

        入参:
            bps: 单腿完整买入+卖出的往返成本（基点），必须非负有限。
        出参:
            买卖各占一半的 TransactionCostModel。
        边界:
            初始建仓只支付买入侧成本；完整换手（全卖+全买）才支付完整往返成本。
        异常:
            非法 bps 由 __post_init__ 抛出 ValueError。
        注意:
            仅用于显式成本情景；旧 from_leg_round_trip_bps 口径保持不变。
        """
        half = float(bps) / 2.0
        return cls(entry_bps=half, exit_bps=half, impact_bps=0.0)

    def long_short_cost_rate(self, turnover: float) -> float:
        """计算多空组合扣费比例。

        入参: turnover 为两腿平均单边换手比例。
        出参: 小数成本率；50bp 单腿往返成本在满换手时给两腿合计 0.01。
        边界: 负换手按 0 处理；高于 1 的换手上限由调用方约束。
        异常: float 转换失败时抛出 ValueError。
        注意: 该口径同时用于快筛、准入和深评。
        """
        t = max(float(turnover or 0.0), 0.0)
        return 2.0 * t * self.round_trip_per_leg_bps / 10000.0

    @classmethod
    def from_a_share_rates(
        cls,
        stamp_duty: float = A_SHARE_STAMP_DUTY,
        commission: float = A_SHARE_COMMISSION,
        slippage: float = A_SHARE_SLIPPAGE,
    ) -> "TransactionCostModel":
        """用 A 股现货原始费率（印花税/佣金/滑点）构造单腿往返成本模型。

        入参:
            stamp_duty: 印花税率，卖出单向。
            commission: 佣金率，买卖双向。
            slippage: 滑点比例，买卖各付一次。
        出参:
            单腿往返成本模型；entry_bps = (佣金+滑点)*1e4，exit_bps = (佣金+印花税+滑点)*1e4。
        边界:
            默认参数（万5 + 万3 + 千1）对应单腿往返 31bp，与回测端 backtrader 口径完全一致；
            非法费率由 __post_init__ 抛 ValueError。
        异常:
            费率非数值/负数/非有限时由 __post_init__ 抛出 ValueError。
        注意:
            冲击成本在此方法中置 0，多头实盘口径不使用 extra impact_bps；
            研究端多空口径继续用默认 DEFAULT_COST_MODEL（25bp）。
        """
        entry = (float(commission) + float(slippage)) * 10000.0
        exit_ = (float(commission) + float(stamp_duty) + float(slippage)) * 10000.0
        return cls(entry_bps=entry, exit_bps=exit_, impact_bps=0.0)

    def long_only_cost_rate(self, buy_turnover: float, sell_turnover: float) -> float:
        """计算可实施多头组合的买入与卖出成本率。

        入参:
            buy_turnover: 组合权重口径的买入成交比例。
            sell_turnover: 组合权重口径的卖出成交比例。
        出参:
            小数成本率；完整卖出+买入支付 entry+exit+impact 的往返成本。
        边界:
            负换手按 0 处理；冲击成本按买卖各半分摊。
        异常:
            float 转换失败时抛出 ValueError。
        注意:
            该口径只用于多头组合，多空研究口径继续使用 long_short_cost_rate。
        """
        buys = max(float(buy_turnover or 0.0), 0.0)
        sells = max(float(sell_turnover or 0.0), 0.0)
        entry_rate = (self.entry_bps + self.impact_bps / 2.0) / 10000.0
        exit_rate = (self.exit_bps + self.impact_bps / 2.0) / 10000.0
        return buys * entry_rate + sells * exit_rate

    def version(self) -> str:
        """返回成本模型版本摘要，供实验身份绑定。"""
        payload = json.dumps(asdict(self), sort_keys=True)
        return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:12]


RESEARCH_PROTOCOL = ResearchProtocol(
    mining_start=MINING_START_DATE,
    mining_end=MINING_END_DATE,
    admission_start=ADMISSION_START_DATE,
    admission_cutoff=ADMISSION_CUTOFF_DATE,
    validation_start=ADMISSION_CUTOFF_DATE,
)
RESEARCH_PROTOCOL_VERSION = RESEARCH_PROTOCOL.version()
DEFAULT_COST_MODEL = TransactionCostModel()
COST_MODEL_VERSION = DEFAULT_COST_MODEL.version()
COST_BPS = (DEFAULT_COST_MODEL.round_trip_per_leg_bps, 50.0)  # 单腿往返成本档位（基准/压力）
MIN_NET_LONG_SHORT = 0.0
REQUIRE_WALK_FORWARD = True

# ── 可实施组合净边际门默认参数（准入与离线评估共用）──
# 功能: 统一组合持仓规则、成本档位、覆盖率下限与净边际/稳定性门槛。
# 边界: 成本档位不得为放行因子下调；负边际与子区间恶化默认零容忍。
# 异常: 参数由下游在构造或调用时校验，非法值 fail-closed。
# 注意: 任何默认值调整须有截止日前时间分块校准证据，并同步回归测试与文档。
PORTFOLIO_GATE_TOP_K = 10
PORTFOLIO_GATE_MAX_POSITION_WEIGHT = 0.10
PORTFOLIO_GATE_MAX_INDUSTRY_WEIGHT = 0.30
PORTFOLIO_GATE_COST_BPS = (25.0, 50.0)
PORTFOLIO_GATE_MIN_FACTOR_COVERAGE = 0.80
PORTFOLIO_GATE_MIN_RETURN_COVERAGE = 0.80
PORTFOLIO_GATE_MIN_MARKET_COVERAGE = 0.80
PORTFOLIO_GATE_MIN_REBALANCE_PERIODS = 6
PORTFOLIO_GATE_MIN_SUBPERIOD_PERIODS = 2
PORTFOLIO_GATE_MIN_ABSOLUTE_NET_RETURN = 0.0
PORTFOLIO_GATE_MIN_NET_RETURN_MARGINAL = 0.0
PORTFOLIO_GATE_MIN_NET_SHARPE_MARGINAL = 0.0
PORTFOLIO_GATE_MAX_SUBPERIOD_RETURN_DEGRADATION = 0.0
PORTFOLIO_GATE_MAX_SUBPERIOD_SHARPE_DEGRADATION = 0.0
PORTFOLIO_GATE_REQUIRE_DIRECTION_CONSISTENCY = True
PORTFOLIO_GATE_INCLUDE_CANDIDATE_STANDALONE = True
PORTFOLIO_GATE_INCLUDE_PERIODS = False

# ── 因子家族核心门槛（快筛与深评共用，避免两处漂移）──
FAMILY_CORE_THRESHOLDS = {
    "quality": {"ic_min": 0.015, "icir_min": 0.30, "win_rate_min": 0.52},
    "value": {"ic_min": 0.025, "icir_min": 0.50, "win_rate_min": 0.53},
    "momentum_price": {"ic_min": 0.020, "icir_min": 0.40, "win_rate_min": 0.54},
    "sentiment": {"ic_min": 0.012, "icir_min": 0.40, "win_rate_min": 0.52},
    "risk": {"ic_min": None, "icir_min": None, "win_rate_min": None},
}

# 家族默认研究持有期；慢变量用 20 日，其余默认 5 日。
FAMILY_DEFAULT_HORIZON = {
    "quality": 20,
    "value": 20,
    "momentum_price": 5,
    "sentiment": 5,
    "risk": 5,
}
HORIZON_SCAN = (5, 10, 20, 40, 60)

# 深评/准入研究窗口：慢周期需要更长前置样本，但仍严格早于 ADMISSION_CUTOFF_DATE。
ADMISSION_WINDOW_YEARS_BY_HORIZON = {
    5: ADMISSION_WINDOW_YEARS,
    10: ADMISSION_WINDOW_YEARS,
    20: 5,
    40: 5,
    60: 5,
}


def admission_window_years_for_horizon(
    horizon: int,
    default: int = ADMISSION_WINDOW_YEARS,
) -> int:
    """返回指定标签周期的深评/准入研究窗口年数。"""
    try:
        h = int(horizon or 5)
    except (TypeError, ValueError):
        h = 5
    return int(ADMISSION_WINDOW_YEARS_BY_HORIZON.get(h, default))


def resolve_admission_eval_window(
    start_time: str,
    end_time: str,
    *,
    has_mining_candidate: bool,
    admit: bool,
    cutoff_date: str = ADMISSION_CUTOFF_DATE,
) -> tuple[str, str]:
    """为深评/准入计算不触及测试期的评估窗口。

    入参:
        start_time: 请求的评估起点。
        end_time: 请求的评估终点。
        has_mining_candidate: 名单中是否包含 M_ 自动挖掘因子。
        admit: 是否进入候选池准入决策。
        cutoff_date: 测试期起点，窗口终点严格早于该日期。
    出参:
        (start_time, effective_end_time)。
    边界:
        非挖掘因子且仅做深评时保留原窗口；挖掘因子或准入决策一律截断到
        cutoff_date 前一天，避免 2023 起的下游测试期进入因子选择。
    异常:
        start_time 已晚于允许的评估终点时抛出 ValueError，避免生成倒挂区间。
    """
    if not (has_mining_candidate or admit):
        return start_time, end_time
    cutoff = date.fromisoformat(str(cutoff_date)[:10])
    max_end = (cutoff - timedelta(days=1)).isoformat()
    if str(start_time)[:10] > max_end:
        raise ValueError(
            f"评估起点 {start_time} 晚于准入截止日 {max_end}，无法构造无泄漏窗口"
        )
    if str(end_time)[:10] > max_end:
        return start_time, max_end
    return start_time, end_time

# ── 统计阈值（粗筛 / 精选 / 训练统一）──
REDUNDANCY_THRESHOLD = 0.90   # 冗余剔除相关系数阈值
ICIR_WINDOW = 60              # ICIR 滚动窗口（交易日）
ICIR_KEEP_RATIO = 0.8         # ICIR 正向占比保留比例
TOP_K = 60                    # 粗筛阶段一候选数 = 训练端每窗口精选因子数

# ── 准入阈值（run_eval.py --admit 三关，2026-10-12 admit 合并）──
CORR_THRESHOLD = 0.70         # 第一关：与已有池因子相关性上限
ICIR_IMPROVE_MIN = 0.05       # 第二关：分时段平均增量 ICIR_NW 下限

# ── 可交易性过滤（全链路统一：粗筛 / 评测 / 精选 / 训练 / 实盘 / 回测）──
# 7 个环节必须引用同一组开关，杜绝"4 种设置并存"的口径分裂。
FILTER_ST = True              # 剔除 ST/风险警示股票（依赖 instruments/st_periods.csv）
FILTER_NEW_STOCKS = True      # 剔除上市不足 250 日的次新股
FILTER_SUSPENDED = True       # 剔除当日停牌（volume=0）
FILTER_LIMIT_UPDOWN = True    # 剔除涨跌停/一字板不可交易标签样本（filter_untradeable_labels）
ELIGIBILITY_VERSION = hashlib.sha1(
    json.dumps(
        {
            "filter_st": bool(FILTER_ST),
            "filter_new_stocks": bool(FILTER_NEW_STOCKS),
            "filter_suspended": bool(FILTER_SUSPENDED),
            "filter_limit_updown": bool(FILTER_LIMIT_UPDOWN),
        },
        sort_keys=True,
    ).encode("utf-8")
).hexdigest()[:12]
