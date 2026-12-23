"""
统一过滤工具模块

为 Qlib 各环节提供统一的动态股票池过滤配置。

用法：
    from qlworks.factors.filter_utils import get_tradeable_filter, get_stock_pool

    # 训练/推理时替换原有 instruments 配置
    handler = DataHandlerLP(
        instruments=get_stock_pool(),
        ...
    )

    # 回测时替换 get_instruments
    class MyStrategy(BaseStrategy):
        def get_instruments(self, date):
            return get_stock_pool(date=date)

设计决策（基于 qlib 0.9.7 验证）:
    - $money 字段不存在，使用 $amount 替代
    - $DaysSinceList() 在当前 qlib 版本中不可用，次新股过滤后置到 Python 层
    - NameDFilter 在当前版本中过滤的是股票代码而非名称，ST 过滤后置到 Python 层
    - 过滤集中于数据加载层，不修改 warehouse 数据（计算与消费分离）
"""

import functools
import logging
import re
from pathlib import Path
from typing import List, Optional, Set

from qlworks.pipeline_config import INSTRUMENTS

import numpy as np
import pandas as pd

# Conditional import to allow module to be loaded without qlib
_HAS_QLIB = False
try:
    from qlib.data import D
    from qlib.data.filter import ExpressionDFilter

    _HAS_QLIB = True
except ImportError:
    pass

logger = logging.getLogger(__name__)

# 截面上单只股票近20日最低日均成交额阈值
MIN_AVG_DAILY_AMOUNT = 5_000_000  # 500万

# 上市最少天数（约1年交易日）
MIN_LIST_DAYS = 250


def ashare_limit_thresholds(
    instrument: str,
    *,
    is_st: bool = False,
) -> tuple[float, float]:
    """返回 A 股单日涨跌停判定阈值。

    入参:
        instrument: 股票代码，兼容 sh600000 / 600000.SH / 纯数字格式。
        is_st: 是否处于 ST/风险警示状态；为真时使用 5% 涨跌停的安全阈值。
    出参:
        (涨停阈值, 跌停阈值) 小数元组；按既有实现预留价格取整缓冲。
    边界:
        主板 ±9.5%、创业板/科创板 ±19.5%、北交所 ±29.5%、ST ±4.8%
        （相对交易所名义限幅分别预留 0.5/0.5/0.5/0.2 个百分点）；
        未知代码前缀按主板阈值兜底。
    异常:
        输入仅做字符串归一化，不抛出异常。
    注意:
        快筛/深评标签过滤与可实施组合必须复用本函数，禁止各自硬编码阈值。
    """
    if bool(is_st):
        return 0.048, -0.048
    code = str(instrument or "").lower()
    digits = "".join(ch for ch in code if ch.isdigit())
    head3 = digits[:3]
    if head3 in ("600", "601", "603", "605", "000", "001", "002", "003"):
        return 0.095, -0.095
    if head3 in ("300", "301", "688"):
        return 0.195, -0.195
    if digits.startswith(("8", "4")):
        return 0.295, -0.295
    return 0.095, -0.095


def _instrument_age_flags(
    codes,
    dates,
    *,
    data_dir: Optional[Path] = None,
    min_days: int = MIN_LIST_DAYS,
) -> tuple[np.ndarray, np.ndarray]:
    """按交易日历计算次新与退市状态。

    入参:
        codes/dates: 等长股票代码与日期序列，日期可转 pandas Timestamp。
        data_dir: qlib_data 根目录；None 时按默认目录解析。
        min_days: 上市资格所需最少交易日数，默认 250。
    出参:
        (ipo_too_new, delisted) 两个与输入等长的 bool 数组。
    边界:
        all.txt 中 2010-01-01 或日历首日视为历史池起点占位，不按次新处理；
        缺少股票代码映射时两项均保持 False，由 build_tradeable_mask 统一判不合格。
    异常:
        all.txt/日历解析异常沿用现有加载函数的失败语义，不静默吞错。
    注意:
        本函数只服务状态分类；最终研究资格仍以 build_tradeable_mask 为准。
    """
    codes_arr = np.asarray([str(c).lower().strip() for c in codes], dtype=object)
    dates_arr = pd.to_datetime(dates).to_numpy(dtype="datetime64[ns]")
    n = len(codes_arr)
    too_new = np.zeros(n, dtype=bool)
    delisted = np.zeros(n, dtype=bool)
    if n == 0:
        return too_new, delisted
    name_map = _load_stock_name_map(data_dir)
    if not name_map:
        return too_new, delisted
    calendar = _load_calendar_dates(data_dir)
    data_start = (
        pd.Timestamp(calendar[0]).strftime("%Y-%m-%d")
        if len(calendar) else "2010-01-01"
    )
    code_codes, unique_codes = pd.factorize(codes_arr, sort=False)
    for pos_code, code in enumerate(unique_codes):
        info = name_map.get(str(code))
        if info is None:
            continue
        positions = np.flatnonzero(code_codes == pos_code)
        entry_text = str(info[0])[:10]
        exit_text = str(info[1])[:10]
        try:
            entry_ts = pd.Timestamp(entry_text)
        except Exception:
            continue
        row_dates = pd.to_datetime(dates_arr[positions])
        if exit_text and not exit_text.startswith("9999"):
            try:
                exit_ts = pd.Timestamp(exit_text)
                delisted[positions] = row_dates > exit_ts
            except Exception:
                pass
        if entry_text in ("2010-01-01", data_start):
            too_new[positions] = False
        elif len(calendar):
            start_pos = int(np.searchsorted(
                calendar, np.datetime64(entry_ts, "ns"), side="left"
            ))
            end_pos = np.searchsorted(
                calendar, row_dates.to_numpy(dtype="datetime64[ns]"), side="right"
            )
            too_new[positions] = (end_pos - start_pos) < int(min_days)
        else:
            bdays = np.asarray([
                len(pd.bdate_range(entry_ts, dt)) for dt in row_dates
            ])
            too_new[positions] = bdays < int(min_days)
    too_new &= ~delisted
    return too_new, delisted


def build_ashare_mask(
    panel: pd.DataFrame,
    *,
    filter_st: bool = True,
    filter_new_stocks: bool = True,
    data_dir: Optional[Path] = None,
    execution_dates: Optional[pd.Series] = None,
) -> pd.DataFrame:
    """构建 A 股逐行资格、停牌与涨跌停执行掩码。

    入参:
        panel: 含 datetime/instrument MultiIndex 的面板；可选列包括
            suspended、volume、change_pct、entry_gap、entry_one_liner、
            limit_up、limit_down、is_st、listed_days、delisted。
        filter_st: 是否将 ST 股票判为不具备研究准入资格。
        filter_new_stocks: 是否剔除上市不足 250 个交易日的次新股。
        data_dir: 可选 qlib_data 根目录；提供时复用 build_tradeable_mask 的
            ST、IPO 250 日与退市资格，不传入时不读取任何真实数据文件。
        execution_dates: 可选的逐行实际执行日；提供时文件级 ST/IPO/退市、
            涨跌停阈值与 ST 限幅均按该日期计算，不按信号日索引日期计算。
    出参:
        与 panel 同索引的布尔 DataFrame，包含 is_st、ipo_too_new、delisted、
        research_eligible、suspended、limit_up、limit_down、can_buy、can_sell。
    边界:
        无外部状态列且 data_dir 为空时按非 ST、非次新、未退市处理；
        停牌优先使用显式 suspended 列，否则由 volume<=0 推导；
        显式 suspended=False 不得覆盖执行日 volume<=0；
        涨跌停合并显式标记、change_pct 与 T+1 entry_gap 推导结果；
        entry_one_liner 视为无法成交并归入停牌；提供 data_dir 时，
        文件中的 ST 状态与显式 is_st 取并集，避免显式值低报 ST 风险。
    异常:
        panel 为空或缺少 MultiIndex 索引时返回空 DataFrame，由调用方拒绝；
        all.txt 或 ST 历史状态缺失时按 fail-closed 抛出异常。
    注意:
        can_buy 同时要求研究资格与可买入执行条件；can_sell 仅排除停牌、
        跌停和退市，允许已持有的 ST/次新股票退出，避免资格变化导致无法卖出。
    """
    if panel is None or getattr(panel, "empty", True):
        return pd.DataFrame()
    if not isinstance(panel.index, pd.MultiIndex):
        return pd.DataFrame(index=panel.index)

    frame = panel
    path = Path(data_dir) if data_dir is not None else None
    if "instrument" in frame.index.names and "datetime" in frame.index.names:
        codes_series = frame.index.get_level_values("instrument").astype(str)
        dates_series = pd.to_datetime(frame.index.get_level_values("datetime"))
    else:
        codes_series = pd.Series("", index=frame.index, dtype=object)
        dates_series = pd.Series(pd.NaT, index=frame.index)
    if execution_dates is not None:
        if isinstance(execution_dates, pd.Series):
            execution_series = pd.to_datetime(
                execution_dates.reindex(frame.index), errors="coerce"
            )
        else:
            execution_series = pd.Series(
                pd.to_datetime(execution_dates, errors="coerce"),
                index=frame.index,
            )
    else:
        execution_series = pd.to_datetime(dates_series, errors="coerce")
    valid_execution_date = execution_series.notna()

    explicit_is_st = (
        frame["is_st"].fillna(False).astype(bool)
        if "is_st" in frame.columns
        else pd.Series(False, index=frame.index, dtype=bool)
    )
    file_is_st = (
        _st_flags_for_index(
            frame.index, data_dir=path, dates=execution_series
        )
        if path is not None and filter_st and isinstance(frame.index, pd.MultiIndex)
        else pd.Series(False, index=frame.index, dtype=bool)
    )
    is_st = explicit_is_st | file_is_st

    age_too_new = None
    age_delisted = None
    if path is not None:
        age_too_new_arr, age_delisted_arr = _instrument_age_flags(
            codes_series,
            execution_series,
            data_dir=path,
            min_days=MIN_LIST_DAYS,
        )
        age_too_new = pd.Series(age_too_new_arr, index=frame.index, dtype=bool)
        age_delisted = pd.Series(age_delisted_arr, index=frame.index, dtype=bool)

    if "listed_days" in frame.columns:
        listed_days = pd.to_numeric(frame["listed_days"], errors="coerce")
        explicit_too_new = listed_days.notna() & (listed_days < MIN_LIST_DAYS)
        ipo_too_new = (
            explicit_too_new | age_too_new
            if age_too_new is not None else explicit_too_new
        )
    elif age_too_new is not None:
        ipo_too_new = age_too_new
    else:
        ipo_too_new = pd.Series(False, index=frame.index, dtype=bool)

    if "delisted" in frame.columns:
        explicit_delisted = frame["delisted"].fillna(False).astype(bool)
        delisted = (
            explicit_delisted | age_delisted
            if age_delisted is not None else explicit_delisted
        )
    elif age_delisted is not None:
        delisted = age_delisted
    else:
        delisted = pd.Series(False, index=frame.index, dtype=bool)

    if path is not None:
        unique_codes = sorted({str(c).lower() for c in codes_series})
        unique_dates = sorted(pd.unique(execution_series.dropna()))
        authoritative = build_tradeable_mask(
            unique_codes,
            unique_dates,
            filter_new_stocks=bool(filter_new_stocks),
            filter_st=bool(filter_st),
            data_dir=path,
        )
        eligible_arr = np.zeros(len(frame), dtype=bool)
        if authoritative is not None and unique_dates:
            dates_arr = execution_series.to_numpy(dtype="datetime64[ns]")
            codes_arr = np.asarray([str(c).lower() for c in codes_series], dtype=object)
            order = np.argsort(dates_arr, kind="stable")
            sorted_dates = dates_arr[order]
            boundaries = np.r_[
                0,
                np.flatnonzero(sorted_dates[1:] != sorted_dates[:-1]) + 1,
                len(sorted_dates),
            ]
            for left, right in zip(boundaries[:-1], boundaries[1:]):
                positions = order[left:right]
                dt = pd.Timestamp(sorted_dates[left])
                allowed = authoritative.get(dt, set())
                if allowed:
                    eligible_arr[positions] = np.isin(
                        codes_arr[positions], list(allowed)
                    )
        explicit_ok = ~(
            (is_st & bool(filter_st))
            | (ipo_too_new & bool(filter_new_stocks))
            | delisted
        )
        research_eligible = (
            pd.Series(eligible_arr, index=frame.index, dtype=bool)
            & explicit_ok
            & valid_execution_date
        )
    else:
        research_eligible = ~(
            (is_st & bool(filter_st))
            | (ipo_too_new & bool(filter_new_stocks))
            | delisted
        )

    one_liner = (
        frame["entry_one_liner"].fillna(False).astype(bool)
        if "entry_one_liner" in frame.columns
        else pd.Series(False, index=frame.index, dtype=bool)
    )
    if "suspended" in frame.columns:
        suspended = frame["suspended"].fillna(False).astype(bool)
    else:
        suspended = pd.Series(False, index=frame.index, dtype=bool)
    if "volume" in frame.columns:
        volume_suspended = pd.to_numeric(
            frame["volume"], errors="coerce"
        ).fillna(0.0) <= 0.0
        suspended = suspended | volume_suspended
    suspended = (suspended | one_liner).astype(bool)

    bounds = None
    if "change_pct" in frame.columns or "entry_gap" in frame.columns:
        bounds = [
            ashare_limit_thresholds(code, is_st=bool(st))
            for code, st in zip(codes_series, is_st)
        ]
        up = np.asarray([item[0] for item in bounds], dtype=float)
        down = np.asarray([item[1] for item in bounds], dtype=float)

    if "change_pct" in frame.columns:
        change = pd.to_numeric(frame["change_pct"], errors="coerce")
        change_arr = change.to_numpy(dtype=float)
        derived_up = np.isfinite(change_arr) & (change_arr >= up)
        derived_down = np.isfinite(change_arr) & (change_arr <= down)
    else:
        derived_up = np.zeros(len(frame), dtype=bool)
        derived_down = np.zeros(len(frame), dtype=bool)

    if "entry_gap" in frame.columns:
        gap = pd.to_numeric(frame["entry_gap"], errors="coerce")
        gap_arr = gap.to_numpy(dtype=float)
        gap_up = np.isfinite(gap_arr) & (gap_arr >= up)
        gap_down = np.isfinite(gap_arr) & (gap_arr <= down)
    else:
        gap_up = np.zeros(len(frame), dtype=bool)
        gap_down = np.zeros(len(frame), dtype=bool)

    explicit_up = (
        frame["limit_up"].fillna(False).astype(bool).to_numpy()
        if "limit_up" in frame.columns else np.zeros(len(frame), dtype=bool)
    )
    explicit_down = (
        frame["limit_down"].fillna(False).astype(bool).to_numpy()
        if "limit_down" in frame.columns else np.zeros(len(frame), dtype=bool)
    )
    limit_up = pd.Series(
        explicit_up | derived_up | gap_up, index=frame.index, dtype=bool
    )
    limit_down = pd.Series(
        explicit_down | derived_down | gap_down, index=frame.index, dtype=bool
    )
    can_buy = research_eligible & ~suspended & ~limit_up
    can_sell = (~suspended) & (~limit_down) & (~delisted)
    return pd.DataFrame(
        {
            "is_st": is_st,
            "ipo_too_new": ipo_too_new,
            "delisted": delisted,
            "research_eligible": research_eligible,
            "suspended": suspended,
            "limit_up": limit_up,
            "limit_down": limit_down,
            "can_buy": can_buy,
            "can_sell": can_sell,
        },
        index=frame.index,
    )


def _resolve_data_dir() -> Path:
    """获取项目 qlib_data 目录路径。"""
    # 尝试从 QLIB_DATA_DIR 环境变量读取
    qlib_data_dir = None
    try:
        from qlworks.config import QLIB_DATA_DIR
        qlib_data_dir = QLIB_DATA_DIR
    except ImportError:
        import os
        qlib_data_dir = os.environ.get("QLIB_DATA_DIR", "")

    p = Path(qlib_data_dir) if qlib_data_dir else Path("qlib_data")
    if not p.is_absolute():
        p = Path(__file__).resolve().parents[2] / p
    return p


def get_tradeable_filter() -> "list":
    """获取统一的动态可交易股票过滤器列表。

    过滤逻辑（拆分为两个独立 ExpressionDFilter，避免 Qlib 表达式引擎
    合并空格导致的 SyntaxError）：
    1. 当日有成交（$volume > 0），剔除停牌
    2. 近20日日均成交额 >= 500万，剔除低流动性僵尸股

    子新股和 ST 股票的过滤不在本函数中处理，而是在
    get_stock_pool() 中通过 Python 后置处理实现。原因：
        - qlib 0.9.7 中 $DaysSinceList() 表达式不可用
        - 当前版本 NameDFilter 过滤的是代码而非名称
    
    返回:
        ExpressionDFilter 列表，每个 keep=False
    """
    if not _HAS_QLIB:
        raise RuntimeError("qlib 未安装，无法创建 ExpressionDFilter")

    rules = [
        "$volume > 0",
        "Mean($amount, 20) > {min_amt}".format(min_amt=MIN_AVG_DAILY_AMOUNT),
    ]

    return [ExpressionDFilter(rule_expression=r, keep=False) for r in rules]


@functools.lru_cache(maxsize=4)
def _load_stock_name_map(data_dir: Optional[Path] = None) -> dict:
    """加载股票名称映射表（code -> name）。

    从 qlib_data/instruments/all.txt 读取所有股票的代码和
    上市/退市日期，判断交易状态。

    返回:
        {code_str: (list_date, delist_date)}
    """
    if data_dir is None:
        data_dir = _resolve_data_dir()

    inst_file = data_dir / "instruments" / "all.txt"
    if not inst_file.exists():
        logger.warning("instruments/all.txt 不存在，无法加载名称映射")
        return {}

    result = {}
    with open(inst_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) >= 3:
                code = parts[0].lower()
                entry_date = parts[1]
                exit_date = parts[2]
                result[code] = (entry_date, exit_date)
    return result


@functools.lru_cache(maxsize=4)
def _load_calendar_dates(data_dir: Optional[Path] = None) -> np.ndarray:
    """加载交易日历，用于按真实交易日计算上市天数。

    入参:
        data_dir: qlib_data 根目录；None 时自动解析。
    出参:
        升序 datetime64[ns] 数组；文件缺失时返回空数组。
    边界:
        读取 calendars/day.txt，单行一个交易日；无法解析的行跳过。
    """
    if data_dir is None:
        data_dir = _resolve_data_dir()
    cal_path = Path(data_dir) / "calendars" / "day.txt"
    if not cal_path.exists():
        return np.asarray([], dtype="datetime64[ns]")
    try:
        values = [
            pd.Timestamp(line.strip())
            for line in cal_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    except Exception:
        return np.asarray([], dtype="datetime64[ns]")
    if not values:
        return np.asarray([], dtype="datetime64[ns]")
    return np.sort(np.asarray(values, dtype="datetime64[ns]"))

@functools.lru_cache(maxsize=1)
def _load_st_periods(data_dir: Optional[Path] = None) -> dict:
    """Load ST stock periods {code: [(start_date, end_date), ...]} from local cache or tushare."""
    if data_dir is None:
        data_dir = _resolve_data_dir()

    cache_path = data_dir / "instruments" / "st_periods.csv"
    if cache_path.exists():
        import csv
        result = {}
        with open(cache_path, "r", encoding="utf-8") as f_st:
            reader = csv.reader(f_st)
            next(reader, None)
            for row in reader:
                if len(row) >= 3:
                    code, start, end = row[0].strip(), row[1].strip(), row[2].strip()
                    result.setdefault(code, []).append((start, end))
        if result:
            return result

    try:
        import tushare as ts
        import os
        token = os.environ.get("TUSHARE_TOKEN", "")
        if not token:
            token_path = Path.home() / ".tushare" / "token.conf"
            if token_path.exists():
                token = token_path.read_text().strip()
        if not token:
            raise RuntimeError(
                "ST 历史状态缺失：st_periods.csv 不存在且未配置 TUSHARE_TOKEN"
            )
        ts.set_token(token)
        pro = ts.pro_api()
        df = pro.namechange(fields="ts_code,name,start_date,end_date,change_reason")
        if df is None or df.empty:
            raise RuntimeError("Tushare namechange 返回空数据，无法构建 ST 历史状态")
        st_mask = df["name"].str.contains("ST", na=False)
        st_df = df[st_mask].copy()
        if st_df.empty:
            raise RuntimeError("Tushare namechange 未识别到 ST 历史记录")
        result = {}
        for _, row in st_df.iterrows():
            code = row["ts_code"].split(".")[0].lower()
            start = str(row["start_date"]) if pd.notna(row["start_date"]) else "19000101"
            end = str(row["end_date"]) if pd.notna(row["end_date"]) else "20991231"
            result.setdefault(code, []).append((start, end))
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with open(cache_path, "w", encoding="utf-8", newline="") as f_st:
            import csv
            writer = csv.writer(f_st)
            writer.writerow(["code", "start_date", "end_date"])
            for code, periods in result.items():
                for s, e in periods:
                    writer.writerow([code, s, e])
        return result
    except Exception as exc:
        logger.error(f"ST 历史状态加载失败: {exc}")
        raise RuntimeError(f"ST 历史状态加载失败: {exc}") from exc


def _filter_st_stocks(codes: List[str]) -> List[str]:
    """基于代码规则过滤 ST 股票。

    ST 股票在 A 股不更改代码，而是更改名称前缀。
    因此无法直接通过代码判断 ST 状态，此函数为预留接口。
    
    当前实现：保持全量，不做基于代码的 ST 过滤。
    实际 ST 过滤应配合外部数据源（如 tushare 的 name 字段）。

    参数:
        codes: 股票代码列表

    返回:
        过滤后的股票代码列表
    """
    # 当前 qlib_data 中没有股票名称字段，ST 判断需外部数据
    # 仅做代码格式校验（去除明显异常的代码）
    valid = []
    for c in codes:
        c_str = str(c).lower().strip()
        if not c_str:
            continue
        # 去除特殊字符异常代码
        if len(c_str) < 7:
            continue
        valid.append(c)
    return valid


def _filter_st_stocks_by_date(codes: List[str], date: str, data_dir: Optional[Path] = None) -> List[str]:
    """Filter stocks that are in ST status on the given date."""
    st_periods = _load_st_periods(data_dir)
    if not st_periods:
        return _filter_st_stocks(codes)

    date_int = int(date.replace("-", ""))
    result = []
    for c in codes:
        c_str = str(c).lower().strip().replace(".sh", "").replace(".sz", "")
        if not c_str or len(c_str) < 6:
            continue
        periods = st_periods.get(c_str, [])
        is_st = False
        for s, e in periods:
            if int(s) <= date_int <= int(e):
                is_st = True
                break
        if not is_st:
            result.append(c)
    return result

def _filter_new_stocks(
    codes: List[str],
    current_date: str,
    min_days: int = MIN_LIST_DAYS,
    data_dir: Optional[Path] = None,
) -> List[str]:
    """过滤上市不满 min_days 的次新股。

    以 current_date 为基准，检查每只股票在 all.txt 中的
    上市日期，剔除上市天数不足的股票。

    参数:
        codes: 输入股票代码列表
        current_date: 基准日期（YYYY-MM-DD）
        min_days: 最少上市天数
        data_dir: qlib_data 目录

    返回:
        过滤后的股票代码列表
    异常:
        instruments/all.txt 缺失或为空时抛出 RuntimeError，按 fail-closed 处理。
    """
    name_map = _load_stock_name_map(data_dir)
    if not name_map:
        raise RuntimeError(
            "股票上市/退市状态缺失：instruments/all.txt 不存在或为空，"
            "无法执行 IPO 250 日与退市过滤"
        )

    current_ts = pd.Timestamp(current_date)
    calendar = _load_calendar_dates(data_dir)
    data_start = (
        pd.Timestamp(calendar[0]).strftime("%Y-%m-%d")
        if len(calendar) else "2010-01-01"
    )
    result = []
    for c in codes:
        c_str = str(c).lower().strip()
        info = name_map.get(c_str)
        if info is None:
            continue
        entry_date = info[0]
        try:
            entry_ts = pd.Timestamp(entry_date)
        except Exception:
            result.append(c)
            continue

        entry_text = str(entry_date)[:10]
        exit_text = str(info[1])[:10]
        if exit_text and not exit_text.startswith("9999"):
            try:
                if pd.Timestamp(exit_text) < current_ts:
                    continue
            except Exception:
                pass
        if entry_ts > current_ts:
            continue

        # 2010-01-01 是历史股票池的起点占位，不能当作真实 IPO 日。
        if entry_text in ("2010-01-01", data_start):
            result.append(c)
            continue

        if len(calendar):
            start_pos = int(np.searchsorted(
                calendar, np.datetime64(entry_ts, "ns"), side="left"
            ))
            end_pos = int(np.searchsorted(
                calendar, np.datetime64(current_ts, "ns"), side="right"
            ))
            listed_days = max(end_pos - start_pos, 0)
        else:
            listed_days = len(pd.bdate_range(entry_ts, current_ts))
        if listed_days >= min_days:
            result.append(c)

    return result


def get_stock_pool(
    market: str = INSTRUMENTS,
    date: Optional[str] = None,
    filter_new_stocks: bool = True,
    filter_st: bool = True,
    filter_liquidity: bool = True,
    base_pool: Optional[List[str]] = None,
) -> object:
    """获取统一的动态股票池。

    这是项目中所有环节的标准入口：
    - 训练：handler = DataHandlerLP(instruments=get_stock_pool(), ...)
    - 推理：同训练，用相同 pool
    - 回测：base_pool = get_stock_pool()[作为 instruments 参数]

    参数:
        market: Qlib market 名称（"all", "main_board", "csi500" 等）
        date: 单日查询时指定日期（YYYY-MM-DD）
        filter_new_stocks: 是否过滤上市不足250日股票
        filter_st: 是否过滤 ST 股票
        filter_liquidity: 是否过滤停牌/低流动性
        base_pool: 可选基础股票池列表，传入后代替 market 参数

    返回:
        如果 _HAS_QLIB，返回已配置 filter_pipe 的 instruments 对象；
        否则返回股票代码列表。
    """
    if not _HAS_QLIB:
        logger.warning("qlib 不可用，get_stock_pool 返回空列表")
        return []

    if filter_liquidity:
        tradeable_filter = get_tradeable_filter()
        filter_pipe = [tradeable_filter]
    else:
        filter_pipe = []

    if base_pool is not None:
        # 使用已有股票代码列表
        instrument_obj = D.instruments(market=market, filter_pipe=filter_pipe)
        # base_pool 后续通过 date-level 裁剪
        return D.instruments(market=market, filter_pipe=filter_pipe)

    return D.instruments(market=market, filter_pipe=filter_pipe)


def filter_codes_post(
    codes: List[str],
    date: str,
    filter_new_stocks: bool = True,
    filter_st: bool = True,
    data_dir: Optional[Path] = None,
) -> List[str]:
    """后置过滤：对代码列表执行 ST/次新过滤。

    这些过滤无法通过 ExpressionDFilter 在当前 qlib 版本中实现，
    需要在加载数据之后、训练/推理之前用 Python 过滤。

    参数:
        codes: Qlib 返回的股票代码列表
        date: 当前交易日
        filter_new_stocks: 过滤次新
        filter_st: 过滤 ST
        data_dir: qlib_data 目录

    返回:
        过滤后的股票代码列表
    """
    filtered = list(codes)

    if filter_st:
        filtered = _filter_st_stocks_by_date(filtered, date, data_dir=data_dir)

    if filter_new_stocks and date:
        filtered = _filter_new_stocks(filtered, date, data_dir=data_dir)

    return filtered


def build_tradeable_mask(
    codes: List[str],
    dates,
    *,
    filter_new_stocks: bool = True,
    filter_st: bool = True,
    data_dir: Optional[Path] = None,
) -> Optional[dict]:
    """逐日构建 ST/次新股资格掩码。

    入参:
        codes: 股票代码集合；支持大小写与带交易所后缀。
        dates: 交易日序列，元素可转 pd.Timestamp。
        filter_new_stocks/filter_st: 是否启用次新与 ST 过滤。
        data_dir: qlib_data 根目录；None 时使用项目配置。
    出参:
        {Timestamp: set(小写代码)}；两个开关均关闭时返回 None。
    边界:
        只过滤研究资格，不删除因子面板；不合格日期的标签应置 NaN。
    异常:
        ST/IPO 基础数据缺失时由 filter_codes_post 抛出，按 fail-closed 处理。
    注意:
        逐日结果供快筛、深评与准入共享，避免三条链路口径漂移。
    """
    if not (filter_new_stocks or filter_st):
        return None
    code_list = [str(c).lower() for c in codes]
    mask: dict = {}
    for dt in dates:
        ts = pd.Timestamp(dt)
        date_str = ts.strftime("%Y-%m-%d")
        ok = filter_codes_post(
            code_list,
            date_str,
            filter_new_stocks=filter_new_stocks,
            filter_st=filter_st,
            data_dir=data_dir,
        )
        mask[ts] = {str(c).lower() for c in ok}
    return mask


def mask_label_frame_by_tradeable_mask(
    frame,
    mask: Optional[dict],
    label_col: str,
):
    """按逐日资格掩码把不可投资样本的标签列置为 NaN。

    入参:
        frame: MultiIndex(instrument, datetime) 或日期/标的反序的 DataFrame。
        mask: build_tradeable_mask 的输出；None 表示不过滤。
        label_col: 需要置 NaN 的标签列名。
    出参:
        同形状 DataFrame 副本；因子特征列保持不变。
    边界:
        缺少 instrument/datetime 索引层级或标签列时原样返回。
    异常:
        无；索引值转换失败时按不可投资处理，避免静默放行。
    注意:
        仅对标签列置空，不直接删除股票/日期行。
    """
    if frame is None or getattr(frame, "empty", True) or mask is None:
        return frame
    if label_col not in frame.columns:
        return frame
    idx = frame.index
    if (
        not isinstance(idx, pd.MultiIndex)
        or "instrument" not in idx.names
        or "datetime" not in idx.names
    ):
        return frame
    codes = [str(c).lower() for c in idx.get_level_values("instrument")]
    dates = pd.to_datetime(idx.get_level_values("datetime"))
    keep = np.zeros(len(frame), dtype=bool)
    cache: dict = {}
    for i, (code, dt) in enumerate(zip(codes, dates)):
        allowed = cache.get(dt)
        if allowed is None:
            allowed = mask.get(pd.Timestamp(dt))
            cache[dt] = allowed
        keep[i] = allowed is not None and code in allowed
    out = frame.copy()
    if (~keep).any():
        out.loc[~keep, label_col] = np.nan
    return out


# ==============================================================================
# 标签可交易性过滤
# ==============================================================================

def _check_qlib_available():
    """检查 qlib 是否可用。"""
    if not _HAS_QLIB:
        raise RuntimeError("qlib 未安装，无法执行标签可交易性过滤")


def _st_flags_for_index(
    index,
    data_dir: Optional[Path] = None,
    *,
    dates: Optional[pd.Series] = None,
) -> pd.Series:
    """按 MultiIndex(instrument, datetime) 计算逐行 ST 状态。

    入参:
        index: 因子/标签索引。
        data_dir: 可选 qlib_data 根目录。
        dates: 可选逐行执行日期序列；缺省使用 index 的 datetime 层级。
    出参: 与 index 对齐的 bool Series；无法识别索引时返回全 False。
    边界: 仅判断历史 ST 区间，不替代逐日新股/流动性过滤。
    异常: ST 基础数据缺失时由 _load_st_periods 抛出，按 fail-closed 处理。
    注意: 使用代码与日期整数区间比较，避免逐行调用外部接口。
    """
    flags = pd.Series(False, index=index, dtype=bool)
    if (
        not isinstance(index, pd.MultiIndex)
        or "instrument" not in index.names
        or "datetime" not in index.names
    ):
        return flags
    st_periods = _load_st_periods(data_dir)
    if not st_periods:
        return flags
    raw_codes = [str(c).lower().strip() for c in index.get_level_values("instrument")]
    codes = np.asarray(
        [c.replace(".sh", "").replace(".sz", "") for c in raw_codes],
        dtype=object,
    )
    if dates is None:
        dates = pd.Series(
            pd.to_datetime(index.get_level_values("datetime")),
            index=index,
        )
    elif isinstance(dates, pd.Series):
        dates = pd.to_datetime(dates.reindex(index), errors="coerce")
    else:
        dates = pd.Series(
            pd.to_datetime(dates, errors="coerce"),
            index=index,
        )
    date_int = pd.to_numeric(
        dates.dt.strftime("%Y%m%d"), errors="coerce"
    ).fillna(0).to_numpy(dtype=np.int64)
    out = np.zeros(len(index), dtype=bool)
    for code in pd.unique(codes):
        periods = st_periods.get(str(code), [])
        if not periods:
            continue
        positions = np.flatnonzero(codes == code)
        vals = date_int[positions]
        code_mask = np.zeros(len(positions), dtype=bool)
        for start, end in periods:
            try:
                s_int, e_int = int(str(start)[:8]), int(str(end)[:8])
            except (TypeError, ValueError):
                continue
            code_mask |= (vals >= s_int) & (vals <= e_int)
        out[positions] = code_mask
    return pd.Series(out, index=index, dtype=bool)


def filter_untradeable_labels(label_df, instruments, start_time, end_time,
                              horizon: int = 5, filter_st: bool = False,
                              data_dir: Optional[Path] = None):
    """剔除无法买入的标签样本（涨跌停 / 一字板 / 持仓期停牌）。

    根据策略 T+1 开盘买入、T+horizon 收盘卖出的执行规则，检查：
    1. T+1 开盘时是否涨跌停无法成交或出现一字板跳空
    2. T+horizon 收盘时是否停牌（成交量=0，收盘价可能为停牌前价格）

    检测逻辑：
    1. 跳空检测：T+1 开盘相对 T 收盘涨跌幅达到对应板块或 ST 涨跌停阈值
    2. 一字板检测：T+1 全天 high==low（无成交/无对手盘）
    3. 持仓期末停牌检测：T+horizon 成交量=0（收盘价不可靠）

    参数：
    - label_df: 标签 DataFrame，MultiIndex(datetime, instrument) 或 plain index
    - instruments: Qlib 股票列表
    - start_time: 起始时间 YYYY-MM-DD
    - end_time: 结束时间 YYYY-MM-DD
    - horizon: 标签持有交易日数，默认 5；20 日标签检查 T+20 停牌

    返回:
    - 清洗后的标签 DataFrame（不可交易样本标签为 NaN）
    异常:
        价格、一字板或停牌检测失败时抛出 RuntimeError，由调用方按 fail-closed 处理。
    """
    _check_qlib_available()

    label_df_clean = label_df.copy()
    if label_df_clean.empty:
        return label_df_clean

    h = max(int(horizon or 5), 1)
    label_name = label_df_clean.columns[0]

    # 加载 T+1 开盘价与 T 收盘价
    entry_gap_expr = "Ref($open, -1) / $close - 1"
    try:
        price_df = D.features(
            instruments, [entry_gap_expr],
            start_time=start_time, end_time=end_time, freq="day",
        )
    except Exception as exc:
        raise RuntimeError(f"T+1 跳空检测失败: {exc}") from exc
    if price_df is None or price_df.empty:
        raise RuntimeError("T+1 跳空检测无数据")

    if isinstance(price_df.columns, pd.MultiIndex):
        price_df.columns = price_df.columns.droplevel(1)

    gap_col = price_df.columns[0]

    # 对齐 MultiIndex
    if isinstance(label_df_clean.index, pd.MultiIndex):
        price_df = price_df.reindex(label_df_clean.index)
        untradeable_mask = label_df_clean.index.isin(price_df.index)
    else:
        price_df = price_df.reindex(label_df_clean.index)
        untradeable_mask = pd.Series(True, index=label_df_clean.index)

    # 跳空检测：T+1 open / T close - 1 达到对应板块或 ST 涨跌停阈值
    gap_val = price_df[gap_col]
    st_flags = (
        _st_flags_for_index(label_df_clean.index, data_dir=data_dir)
        if filter_st else pd.Series(False, index=label_df_clean.index, dtype=bool)
    )
    if (
        isinstance(label_df_clean.index, pd.MultiIndex)
        and "instrument" in label_df_clean.index.names
    ):
        codes = label_df_clean.index.get_level_values("instrument").astype(str)
    else:
        codes = pd.Series("", index=label_df_clean.index, dtype=object)
    bounds = [
        ashare_limit_thresholds(code, is_st=bool(st))
        for code, st in zip(codes, st_flags)
    ]
    up = np.asarray([item[0] for item in bounds], dtype=float)
    down = np.asarray([item[1] for item in bounds], dtype=float)
    gap_arr = gap_val.to_numpy(dtype=float)
    untradeable = pd.Series(
        (gap_arr >= up) | (gap_arr <= down),
        index=label_df_clean.index,
    )

    # 一字板检测：T+1 全天一字板时 open≈close，gap 可能未达涨跌停阈值，
    # 但实际无成交/无对手盘，无法买入。用 Ref($high,-1)==Ref($low,-1) 取 T+1 日数据。
    try:
        one_liner = D.features(
            instruments, ["Ref($high, -1) == Ref($low, -1)"],
            start_time=start_time, end_time=end_time, freq="day",
        )
    except Exception as exc:
        raise RuntimeError(f"一字板检测失败: {exc}") from exc
    if one_liner is None or one_liner.empty:
        raise RuntimeError("一字板检测无数据")
    if isinstance(one_liner.columns, pd.MultiIndex):
        one_liner.columns = one_liner.columns.droplevel(1)
    one_liner = one_liner.reindex(price_df.index, fill_value=False)
    untradeable = untradeable | (one_liner[one_liner.columns[0]] == True)

    # 持仓期末停牌检测：T+horizon 成交量=0 时收盘价为停牌前价格，标签不可靠。
    suspend_expr = f"Ref($volume, -{h}) == 0"
    try:
        vol_end = D.features(
            instruments, [suspend_expr],
            start_time=start_time, end_time=end_time, freq="day",
        )
    except Exception as exc:
        raise RuntimeError(f"T+{h} 停牌检测失败: {exc}") from exc
    if vol_end is None or vol_end.empty:
        raise RuntimeError(f"T+{h} 停牌检测无数据")
    if isinstance(vol_end.columns, pd.MultiIndex):
        vol_end.columns = vol_end.columns.droplevel(1)
    vol_end = vol_end.reindex(price_df.index, fill_value=False)
    end_suspended = vol_end[vol_end.columns[0]] == True
    untradeable = untradeable | end_suspended
    _susp_n = end_suspended.sum()
    if _susp_n > 0:
        print(f"      [停牌检测] 剔除 {_susp_n} 个 T+{h} 停牌样本 "
              f"({start_time} ~ {end_time})")

    # 标注不可交易
    label_df_clean.loc[untradeable[untradeable].index, label_name] = float("nan")
    removed = untradeable.sum()
    if removed > 0:
        print(f"      [标签过滤] 剔除 {removed} 个不可交易样本 "
              f"({start_time} ~ {end_time}, 总 {len(label_df_clean)})")

    return label_df_clean


def apply_label_filter(frame: pd.DataFrame, instruments, start_time, end_time,
                       label_names) -> pd.DataFrame:
    """对已 prepared 的训练/验证帧应用标签可交易性过滤。

    从 MultiIndex 列结构中提取标签列 → 过滤 → 写回帧。
    涨跌停股的特征列保持不动，仅标签标 NaN。

    参数：
    - frame: Qlib DataHandlerLP.prepare() 输出的 DataFrame
    - instruments: Qlib 股票列表
    - start_time, end_time: 时间范围
    - label_names: 标签列名列表，如 ["LABEL_5D"]

    返回：
    - 过滤后的 DataFrame
    """
    if frame.empty:
        return frame

    result = frame.copy()
    for label_name in label_names:
        # 兼容 MultiIndex 列和 flat 列
        if isinstance(result.columns, pd.MultiIndex):
            col_key = ("label", label_name)
            if col_key not in result.columns:
                continue
            label_series = result[col_key]
        else:
            col_key = label_name
            if col_key not in result.columns:
                continue
            label_series = result[col_key]

        label_df = label_series.to_frame(label_name)
        match = re.search(r"(\d+)D", str(label_name))
        horizon = int(match.group(1)) if match else 5
        label_df_clean = filter_untradeable_labels(
            label_df, instruments, start_time, end_time, horizon=horizon
        )
        result[col_key] = label_df_clean[label_name]

    return result
