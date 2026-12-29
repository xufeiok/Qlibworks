# -*- coding: utf-8 -*-
"""
factor_stats.py — 单因子统计核心（机构单一事实源，2026-10-12 抽取）

统一全链路的单因子统计口径，消除"筛选端 / 深评端 / 准入端各算一遍"的分裂：
  - 逐日截面 Spearman IC
  - Newey-West 自相关修正 ICIR
  - 因子间 RankIC 相关矩阵
  - 三关准入（低相关 / 增量 ICIR 边际贡献 / IC 方向一致性）
  - 候选池（Alpha Book v2）读写与准入编排

所有函数无全局副作用：路径 / 阈值 / 准入窗口均由调用方传入（机构"薄脚本 + 厚核心库"）。
下游消费方：factor_screen.py（唯一评测入口脚本）、（历史）run_eval.py。
候选池格式 v2 逐字节保持（factors[].status），train_tree-doubao.py 只读 status，训练端零改动。
"""
from __future__ import annotations

import json
import hashlib
import logging
import os
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Callable, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from qlworks.pipeline_config import (
    PORTFOLIO_GATE_COST_BPS,
    PORTFOLIO_GATE_INCLUDE_CANDIDATE_STANDALONE,
    PORTFOLIO_GATE_INCLUDE_PERIODS,
    PORTFOLIO_GATE_MAX_INDUSTRY_WEIGHT,
    PORTFOLIO_GATE_MAX_POSITION_WEIGHT,
    PORTFOLIO_GATE_MAX_SUBPERIOD_RETURN_DEGRADATION,
    PORTFOLIO_GATE_MAX_SUBPERIOD_SHARPE_DEGRADATION,
    PORTFOLIO_GATE_MIN_ABSOLUTE_NET_RETURN,
    PORTFOLIO_GATE_MIN_FACTOR_COVERAGE,
    PORTFOLIO_GATE_MIN_MARKET_COVERAGE,
    PORTFOLIO_GATE_MIN_NET_RETURN_MARGINAL,
    PORTFOLIO_GATE_MIN_NET_SHARPE_MARGINAL,
    PORTFOLIO_GATE_MIN_REBALANCE_PERIODS,
    PORTFOLIO_GATE_MIN_RETURN_COVERAGE,
    PORTFOLIO_GATE_MIN_SUBPERIOD_PERIODS,
    PORTFOLIO_GATE_REQUIRE_DIRECTION_CONSISTENCY,
    PORTFOLIO_GATE_TOP_K,
)

from .weekly_ic import (
    WEEKLY_IC_VERSION,
    WeeklyICBundle,
    aggregate_weekly_ic,
)

logger = logging.getLogger("factor_stats")


def resolve_portfolio_gate_config(
    portfolio_config: Optional[Mapping] = None,
    *,
    fallback_cost_bps: Optional[Sequence[float]] = None,
) -> dict:
    """解析可实施组合净边际门配置，统一默认值与显式覆盖。

    入参:
        portfolio_config: 可选的准入配置字典；未提供键使用全局默认值。
        fallback_cost_bps: 调用方旧成本参数；仅在配置未给出有效 cost_bps 时使用。
    出参:
        规范化配置字典，包含组合仓位、覆盖率、边际/稳定性阈值及控制开关。
    边界:
        成本档位转换为浮点元组；未配置时用 fallback 或全局默认，显式空元组保持为空。
    异常:
        空成本档位由评估门 fail-closed，不在解析阶段静默补齐。
    注意:
        所有默认值来自 pipeline_config，避免准入配置与纯评估入口漂移。
    """
    cfg = dict(portfolio_config or {})
    configured_cost = cfg.get("cost_bps", fallback_cost_bps)
    if configured_cost is None:
        cost_values: tuple[float, ...] = tuple(PORTFOLIO_GATE_COST_BPS)
    elif isinstance(configured_cost, (int, float, np.number)):
        cost_values = (float(configured_cost),)
    elif configured_cost:
        cost_values = tuple(float(value) for value in configured_cost)
    else:
        cost_values = ()
    return {
        "cost_bps": cost_values,
        "portfolio_rebalance_days": cfg.get("portfolio_rebalance_days"),
        "top_k": int(cfg.get("portfolio_top_k", PORTFOLIO_GATE_TOP_K)),
        "max_position_weight": float(
            cfg.get("portfolio_max_position_weight", PORTFOLIO_GATE_MAX_POSITION_WEIGHT)
        ),
        "max_industry_weight": float(
            cfg.get("portfolio_max_industry_weight", PORTFOLIO_GATE_MAX_INDUSTRY_WEIGHT)
        ),
        "min_factor_coverage": float(
            cfg.get("min_portfolio_factor_coverage", PORTFOLIO_GATE_MIN_FACTOR_COVERAGE)
        ),
        "min_return_coverage": float(
            cfg.get("min_portfolio_return_coverage", PORTFOLIO_GATE_MIN_RETURN_COVERAGE)
        ),
        "min_market_coverage": float(
            cfg.get("min_portfolio_market_coverage", PORTFOLIO_GATE_MIN_MARKET_COVERAGE)
        ),
        "min_rebalance_periods": int(
            cfg.get("min_portfolio_rebalance_periods", PORTFOLIO_GATE_MIN_REBALANCE_PERIODS)
        ),
        "min_subperiod_periods": int(
            cfg.get("min_portfolio_subperiod_periods", PORTFOLIO_GATE_MIN_SUBPERIOD_PERIODS)
        ),
        "min_absolute_net_return": float(
            cfg.get(
                "min_portfolio_absolute_net_return",
                PORTFOLIO_GATE_MIN_ABSOLUTE_NET_RETURN,
            )
        ),
        "min_absolute_net_sharpe": cfg.get("min_portfolio_absolute_net_sharpe"),
        "min_net_return_marginal": float(
            cfg.get(
                "min_portfolio_net_return_marginal",
                PORTFOLIO_GATE_MIN_NET_RETURN_MARGINAL,
            )
        ),
        "min_net_sharpe_marginal": float(
            cfg.get(
                "min_portfolio_net_sharpe_marginal",
                PORTFOLIO_GATE_MIN_NET_SHARPE_MARGINAL,
            )
        ),
        "max_subperiod_return_degradation": float(
            cfg.get(
                "max_subperiod_return_degradation",
                PORTFOLIO_GATE_MAX_SUBPERIOD_RETURN_DEGRADATION,
            )
        ),
        "max_subperiod_sharpe_degradation": float(
            cfg.get(
                "max_subperiod_sharpe_degradation",
                PORTFOLIO_GATE_MAX_SUBPERIOD_SHARPE_DEGRADATION,
            )
        ),
        "require_direction_consistency": bool(
            cfg.get(
                "require_direction_consistency",
                PORTFOLIO_GATE_REQUIRE_DIRECTION_CONSISTENCY,
            )
        ),
        "include_candidate_standalone": bool(
            cfg.get(
                "include_portfolio_candidate_standalone",
                PORTFOLIO_GATE_INCLUDE_CANDIDATE_STANDALONE,
            )
        ),
        "include_periods": bool(
            cfg.get("include_portfolio_periods", PORTFOLIO_GATE_INCLUDE_PERIODS)
        ),
    }


# ══════════════════════════════════════════════════════════════════════
# 因子家族口径（全链路唯一事实源：筛查端 / 候选池 / 训练端类别名称前后统一）
# ══════════════════════════════════════════════════════════════════════

# 五大家族；其余归入 other
FACTOR_FAMILIES = ("quality", "value", "momentum_price", "sentiment", "risk")

# 候选池 admitted 方向溯源合法来源；未知历史回填必须显式标注，禁止伪装为假设先验。
DIRECTION_SOURCE_PRE_EVALUATION = "pre_evaluation_metadata"
DIRECTION_SOURCE_HYPOTHESIS = "pre_evaluation_hypothesis"
DIRECTION_SOURCE_UNKNOWN_BACKFILL = "unknown_backfill"
KNOWN_DIRECTION_SOURCES = frozenset({
    DIRECTION_SOURCE_PRE_EVALUATION,
    DIRECTION_SOURCE_HYPOTHESIS,
    DIRECTION_SOURCE_UNKNOWN_BACKFILL,
})

# 关键词用于把"家族名 / 策略(文件 stem)名 / YAML 中文子类"统一归一化到家族口径
# [2026-12-15 补全中文子类] 此前只收录部分中文词，导致 420 条已入库因子里 164 条
# （39%）落到 other——other 在 FAMILY_DEFS 里没有配置，ic_min/icir_min 均为 None，
# 等于完全免检。遗漏的正是"滚动统计""规模与流动性""龙虎榜/涨停/热搜""筹码/股东"等
# 高频子类。匹配按此表顺序进行，momentum_price 优先，故新增词不得与前面的族冲突。
_FAMILY_KEYWORDS = (
    ("momentum_price", ("momentum", "price", "量价", "动量", "滚动统计", "技术形态")),
    ("sentiment", ("sentiment", "情绪", "资金", "筹码", "股东", "龙虎榜", "涨停",
                   "热搜", "换手", "北向", "两融")),
    ("quality", ("quality", "质量", "成长", "财务", "基本面", "盈利")),
    ("value", ("value", "价值", "估值")),
    ("risk", ("risk", "风险", "波动", "规模", "流动性", "杠杆", "风格", "溢价")),
)



def normalize_factor_family(category) -> str:
    """将任意类别标识归一化为五大家族口径（其余归入 other）。

    输入可能是家族名（momentum_price）、策略/文件 stem（momentum_price_factors）
    或 YAML 中文子类（量价形态 / 动量与反转 / 质量…），统一映射为同一家族名，
    保证筛查端 → 候选池 → 训练端类别名称前后一致。
    """
    c = str(category or "").lower()
    for fam, keys in _FAMILY_KEYWORDS:
        if any(k in c for k in keys):
            return fam
    return "other"


# ══════════════════════════════════════════════════════════════════════
# 准入窗口（严格早于 ADMISSION_CUTOFF_DATE，避免测试期泄漏）
# ══════════════════════════════════════════════════════════════════════

def build_admission_window(cutoff_date: str, years: int) -> dict:
    """准入窗口 = 截止日前 N 年，按年切片（机构：样本外评测切分先于准入检验）。"""
    cutoff = pd.Timestamp(cutoff_date)
    end_dt = cutoff - pd.Timedelta(days=1)
    start_dt = end_dt - pd.DateOffset(years=years) + pd.Timedelta(days=1)
    sub = []
    for y in range(start_dt.year, end_dt.year + 1):
        ys = f"{y}-01-01"
        ye = f"{y}-12-31"
        if y == end_dt.year:
            ye = end_dt.strftime("%Y-%m-%d")
        sub.append((str(y), ys, ye))
    return {
        "sub_periods": sub,
        "corr_start": start_dt.strftime("%Y-%m-%d"),
        "corr_end": end_dt.strftime("%Y-%m-%d"),
    }


# ══════════════════════════════════════════════════════════════════════
# 标签与因子序列加载（warehouse 单文件 data.parquet，instrument 统一小写）
# ══════════════════════════════════════════════════════════════════════

_LABEL_CACHE_VERSION = "admission_label_cache_v4"


def _default_label_cache_dir() -> Path:
    """返回准入标签持久化缓存目录。"""
    return Path(__file__).resolve().parents[3] / "factor_data" / "mining" / "cache" / "labels"


def _file_digest(path: Path) -> str:
    """计算小文件内容摘要；文件不存在或不可读时返回空串。"""
    try:
        return hashlib.sha1(Path(path).read_bytes()).hexdigest()
    except Exception:
        return ""


def qlib_source_signature(
    qlib_data_dir: Path,
    instruments: str,
    fields: Sequence[str] = (
        "close", "open", "high", "low", "volume", "amount", "circ_mv", "sw_l1",
    ),
) -> str:
    """生成标签/暴露缓存的数据源签名。

    覆盖日历、股票池、相关字段 bin 及标签管线源码；任一文件更新都会使旧缓存
    失效，避免 Qlib 数据重物化后静默复用过期标签或暴露。
    """
    qdir = Path(qlib_data_dir)
    pool_file = qdir / "instruments" / f"{instruments}.txt"
    cal_file = qdir / "calendars" / "day.txt"
    try:
        pool_stat = pool_file.stat()
        cal_stat = cal_file.stat()
        pool_key = (pool_stat.st_mtime_ns, pool_stat.st_size)
        cal_key = (cal_stat.st_mtime_ns, cal_stat.st_size)
    except OSError:
        pool_key = cal_key = (0, 0)

    code_dirs: list[str] = []
    try:
        with open(pool_file, encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split()
                if parts:
                    code_dirs.append(str(parts[0]).lower())
    except OSError:
        pass

    label_pipeline = Path(__file__).with_name("label_pipeline.py")
    filter_utils = Path(__file__).resolve().parents[1] / "factors" / "filter_utils.py"
    pipeline_config = Path(__file__).resolve().parents[1] / "pipeline_config.py"
    source_key = (
        _file_digest(label_pipeline),
        _file_digest(filter_utils),
        _file_digest(pipeline_config),
        _LABEL_CACHE_VERSION,
    )
    # 注意：校验特征 bin 元数据不做进程级缓存，否则同进程内数据重物化后会复用旧签名，
    # 导致标签/暴露缓存键无法随数据源变化失效。
    digest = hashlib.sha1()
    digest.update("|".join(source_key).encode("ascii", errors="ignore"))
    digest.update(f"|{pool_key}|{cal_key}|".encode("ascii"))
    features_dir = qdir / "features"
    for code in code_dirs:
        code_dir = features_dir / code
        for field in fields:
            fpath = code_dir / f"{field}.day.bin"
            try:
                st = fpath.stat()
                digest.update(
                    f"|{code}/{field}:{st.st_mtime_ns}:{st.st_size}".encode("ascii")
                )
            except OSError:
                continue
    sig = digest.hexdigest()[:16]
    return sig


def _label_cache_path(
    cache_dir: Optional[Path],
    *,
    label_expr: str,
    label_name: str,
    instruments: str,
    qlib_data_dir: Path,
    start: str,
    end: str,
    horizon: int,
    source_sig: str,
    neutralize: bool = True,
    apply_eligibility_filter: bool = True,
    apply_execution_filter: bool = True,
    style_set: str = "base",
) -> Path:
    """构造准入标签缓存路径；键包含完整口径与数据源版本。"""
    payload = "|".join([
        _LABEL_CACHE_VERSION,
        str(label_expr),
        str(label_name),
        str(instruments),
        str(Path(qlib_data_dir).resolve()),
        str(start)[:10],
        str(end)[:10],
        str(int(horizon)),
        str(source_sig),
        "neutralize=1" if neutralize else "neutralize=0",
        "eligibility=1" if apply_eligibility_filter else "eligibility=0",
        "execution=1" if apply_execution_filter else "execution=0",
        f"style={style_set}",
    ])
    digest = hashlib.sha1(payload.encode("utf-8")).hexdigest()[:20]
    root = Path(cache_dir) if cache_dir is not None else _default_label_cache_dir()
    return root / f"label_h{int(horizon)}_{digest}.parquet"


def _atomic_write_parquet(df: pd.DataFrame, path: Path) -> None:
    """原子写入标签缓存，异常时删除临时文件。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(
        prefix=path.stem, suffix=".parquet", dir=str(path.parent)
    )
    os.close(fd)
    try:
        df.to_parquet(tmp, compression="zstd")
        os.replace(tmp, path)
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def load_label_frame(label_expr: str, label_name: str, instruments: str,
                     qlib_data_dir: Path, start: str, end: str,
                     horizon: int = 5, cache_dir: Optional[Path] = None,
                     neutralize: bool = True,
                     apply_eligibility_filter: bool = True,
                     apply_execution_filter: bool = True,
                     style_set: str = "base") -> Optional[pd.Series]:
    """准入窗口标签（DK_L 中性化 + 可交易过滤）。qlib.init 幂等。

    入参:
        apply_eligibility_filter: 是否把文件级 ST/IPO/退市资格写入标签 NaN。
        apply_execution_filter: 是否执行 T+1 跳空/一字板/期末停牌等未来执行过滤。
            生产 forward_returns 必须传 False，把未来执行约束留给 T+1 交易层。
        style_set: "base"（行业+市值，历史口径）或 "extended"（追加 6 列风格暴露）。
    边界:
        默认两个过滤均开启以兼容 IC 标签；原始收益调用方可同时关闭两者，
        仅保留原始 forward return 与股票池范围。
    异常:
        读取或过滤失败返回 None，由调用方 fail-closed。
    注意:
        中性化与过滤开关、style_set 均进入缓存键，禁止复用不同口径的缓存。
    """
    try:
        ins_file = qlib_data_dir / "instruments" / f"{instruments}.txt"
        if not ins_file.exists():
            return None
        insts = []
        with open(ins_file, encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split()
                if parts:
                    insts.append(parts[0])
        if not insts:
            return None

        source_sig = qlib_source_signature(qlib_data_dir, instruments)
        cache_path = _label_cache_path(
            cache_dir,
            label_expr=label_expr,
            label_name=label_name,
            instruments=instruments,
            qlib_data_dir=qlib_data_dir,
            start=start,
            end=end,
            horizon=horizon,
            source_sig=source_sig,
            neutralize=neutralize,
            apply_eligibility_filter=apply_eligibility_filter,
            apply_execution_filter=apply_execution_filter,
            style_set=style_set,
        )
        if cache_path.exists():
            try:
                cached = pd.read_parquet(cache_path)
                if cached is not None and not cached.empty and cached.shape[1] >= 1:
                    series = cached.iloc[:, 0]
                    if series.index.names != ["instrument", "datetime"]:
                        series = series.swaplevel().sort_index()
                    series.index = series.index.set_levels(
                        [
                            lv.str.lower() if lv.name == "instrument" else lv
                            for lv in series.index.levels
                        ]
                    )
                    series = series.sort_index().rename(label_name)
                    logger.debug(f"[factor_stats] 准入标签缓存命中: {cache_path.name}")
                    return series.astype(float)
            except Exception as exc:
                logger.warning(f"[factor_stats] 标签缓存损坏，忽略并重算: {exc}")

        import qlib
        from qlib.config import REG_CN
        from qlib.config import C as _QCLIB_CONFIG
        from qlib.data import D
        from qlworks.factors.filter_utils import (
            build_tradeable_mask,
            filter_untradeable_labels,
            mask_label_frame_by_tradeable_mask,
        )
        from qlworks.pipeline_config import (
            FILTER_NEW_STOCKS,
            FILTER_ST,
            filter_df_by_instrument_periods,
        )
        from .label_pipeline import build_dk_label

        qlib.init(
            provider_uri=str(qlib_data_dir),
            region=REG_CN,
            joblib_backend="threading",
            mute_warning=True,
        )
        _QCLIB_CONFIG.dataloader_workers = 1

        # 标签列置首：filter_untradeable_labels 仅按 columns[0] 置不可交易样本为 NaN
        style_fields = ["$close", "$turnover_rate", "$pe_ttm"] \
            if (neutralize and style_set == "extended") else []
        raw = D.features(
            insts, [label_expr, "$sw_l1", "$circ_mv", *style_fields], start, end
        )
        if raw is None or raw.empty:
            return None
        if isinstance(raw.columns, pd.MultiIndex):
            raw.columns = raw.columns.droplevel(1)
        col_names = [label_name, "sw_l1", "circ_mv",
                     "close", "turnover_rate", "pe_ttm"][:len(raw.columns)]
        raw.columns = col_names
        if apply_execution_filter:
            raw = filter_untradeable_labels(
                raw, insts, start, end, horizon=horizon, filter_st=FILTER_ST,
                data_dir=Path(qlib_data_dir),
            )
            if raw is None or raw.empty:
                return None
        raw = filter_df_by_instrument_periods(
            raw, instruments=instruments, start_time=start, end_time=end
        )
        if raw is None or raw.empty:
            return None

        if apply_eligibility_filter:
            trade_mask = build_tradeable_mask(
                insts,
                raw.index.get_level_values("datetime").unique(),
                filter_new_stocks=FILTER_NEW_STOCKS,
                filter_st=FILTER_ST,
                data_dir=Path(qlib_data_dir),
            )
            raw = mask_label_frame_by_tradeable_mask(
                raw, trade_mask, label_name
            )

        flat = raw.reset_index()
        flat["instrument"] = flat["instrument"].str.lower()
        flat["datetime"] = pd.to_datetime(flat["datetime"])

        # 标签 DK_L 中性化（行业+市值[+风格]）；失败按缺失处理，不退回原始标签。
        if neutralize:
            try:
                style_cols = None
                if style_set == "extended":
                    from .label_pipeline import compute_style_exposures, STYLE_EXPOSURE_COLS

                    styles = compute_style_exposures(flat)
                    style_cols = styles[list(STYLE_EXPOSURE_COLS)]
                neu = build_dk_label(
                    flat, label_name, "sw_l1", "circ_mv",
                    quantile_norm=False, strict_exposures=True,
                    style_set=style_set, style_cols=style_cols,
                )
                if neu.notna().sum() < 30:
                    logger.error("[factor_stats] 准入标签中性化样本不足，返回 None")
                    return None
                flat[label_name] = neu
            except Exception as e:
                logger.error(f"[factor_stats] 准入标签中性化失败({e})，返回 None")
                return None
        else:
            flat[label_name] = pd.to_numeric(flat[label_name], errors="coerce")

        series = flat.set_index(["instrument", "datetime"]).sort_index()[label_name]
        try:
            _atomic_write_parquet(series.rename("value").to_frame(), cache_path)
        except Exception as exc:
            logger.warning(f"[factor_stats] 准入标签缓存写入失败（不影响本次结果）: {exc}")
        return series
    except Exception as e:
        logger.error(f"[factor_stats] 标签加载失败（{e}）")
        return None


def _normalize_factor_series_frame(
    df: Optional[pd.DataFrame],
    start: str,
    end: str,
) -> Optional[pd.Series]:
    """把 warehouse/scratch 因子 DataFrame 规范为准入序列。

    入参:
        df: 索引为 (instrument, datetime)、至少含一个数值列的 DataFrame。
        start/end: 准入窗口日期。
    出参:
        标准化后的 Series；空数据或无效数据返回 None。
    边界:
        MultiIndex 会应用项目主板 PIT 过滤，股票代码统一小写。
    """
    if df is None or df.empty:
        return None
    if isinstance(df.index, pd.MultiIndex):
        from qlworks.pipeline_config import filter_df_by_instrument_periods
        df = filter_df_by_instrument_periods(
            df, start_time=start, end_time=end
        )
        if df.empty:
            return None
        dts = df.index.get_level_values("datetime")
        df = df.loc[(dts >= start) & (dts <= end)]
        if df.empty:
            return None
        series = df.iloc[:, 0]
        if series.index.nlevels == 2:
            series = series.rename_axis(index=["instrument", "datetime"])
            series.index = series.index.set_levels(
                [lv.str.lower() if lv.name == "instrument" else lv for lv in series.index.levels],
            )
    else:
        series = df.iloc[:, 0]
    series = series.replace([np.inf, -np.inf], np.nan).dropna()
    if series.empty:
        return None
    return series


def load_warehouse_series(warehouse_root: Path, name: str, start: str, end: str) -> Optional[pd.Series]:
    """从 warehouse 读取因子在窗口内序列（单文件 data.parquet，MultiIndex，instrument 小写化）。"""
    pf = warehouse_root / name / "data.parquet"
    if not pf.exists():
        return None
    try:
        from .factor_store import read_warehouse_parquet

        df = read_warehouse_parquet(
            pf, start_date=start, end_date=end, columns=["value"]
        )
    except Exception as e:
        logger.warning(f"[factor_stats] {name} data.parquet 读取失败: {e}")
        return None
    return _normalize_factor_series_frame(df, start, end)


def slice_period(series: pd.Series, start: str, end: str) -> pd.Series:
    dts = series.index.get_level_values("datetime")
    return series[(dts >= start) & (dts <= end)]


def _series_cache_key(path: Path, start: str, end: str) -> tuple:
    """构造 warehouse 序列缓存键；文件更新后自动失效。"""
    try:
        st = path.stat()
        stamp = (st.st_mtime_ns, st.st_size)
    except OSError:
        stamp = (0, 0)
    return (str(path.resolve()), stamp, str(start)[:10], str(end)[:10])


def prime_series_cache_from_frame(
    warehouse_root: Path,
    name: str,
    start: str,
    end: str,
    frame: Optional[pd.DataFrame],
    series_cache: Optional[dict] = None,
) -> Optional[pd.Series]:
    """把 scratch 深评数据注入准入序列缓存，避免提前写正式 warehouse。

    入参:
        warehouse_root: 正式 warehouse 根路径。
        name: 因子名。
        start/end: 准入窗口起止日期。
        frame: scratch 读数 DataFrame，口径与 warehouse 单因子文件一致。
        series_cache: factor_screen 的多因子准入序列缓存。
    出参:
        归一化后的因子序列；空数据返回 None。
    说明:
        缓存键按正式 warehouse 路径构造，只有缺失正式数据时才应由调用方注入；
        后续相关矩阵、边际贡献、方向一致性和样本外强度会直接读取该序列。
    """
    series = _normalize_factor_series_frame(frame, start, end)
    if series is None:
        return None
    if series_cache is not None:
        path = Path(warehouse_root) / name / "data.parquet"
        series_cache[_series_cache_key(path, start, end)] = series
    return series


def _load_series_cached(
    warehouse_root: Path,
    name: str,
    start: str,
    end: str,
    series_cache: Optional[dict] = None,
) -> Optional[pd.Series]:
    """读取 warehouse 序列；可选的进程内缓存减少同一准入周期的重复读盘。"""
    if series_cache is None:
        return load_warehouse_series(warehouse_root, name, start, end)
    path = warehouse_root / name / "data.parquet"
    key = _series_cache_key(path, start, end)
    if key in series_cache:
        return series_cache[key]
    series = load_warehouse_series(warehouse_root, name, start, end)
    series_cache[key] = series
    return series


def _rowwise_corr_arrays(
    X: np.ndarray,
    Y: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """逐行成对剔除缺失后的 Pearson 相关及辅助统计量。

    返回 (corr, n, var_x, var_y)；样本不足或任一侧无方差时 corr 为 NaN。
    """
    X = np.asarray(X, dtype="float64")
    Y = np.asarray(Y, dtype="float64")
    valid = np.isfinite(X) & np.isfinite(Y)
    n = valid.sum(axis=1).astype("float64")
    X0 = np.where(valid, X, 0.0)
    Y0 = np.where(valid, Y, 0.0)
    sx = X0.sum(axis=1)
    sy = Y0.sum(axis=1)
    sxx = (X0 * X0).sum(axis=1)
    syy = (Y0 * Y0).sum(axis=1)
    sxy = (X0 * Y0).sum(axis=1)
    safe_n = np.maximum(n, 1.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        cov = sxy - sx * sy / safe_n
        vx = sxx - sx * sx / safe_n
        vy = syy - sy * sy / safe_n
        corr = cov / np.sqrt(vx * vy)
    bad = (n < 2) | (vx <= 1e-18) | (vy <= 1e-18) | ~np.isfinite(corr)
    corr[bad] = np.nan
    return corr, n, vx, vy


# ══════════════════════════════════════════════════════════════════════
# 逐日 IC / NW-ICIR（唯一口径：全链路统一）
# ══════════════════════════════════════════════════════════════════════

def daily_ic_series(factor_s: pd.Series, label_s: pd.Series, min_cross: int = 20) -> pd.Series:
    """逐日截面 Spearman IC（无区分度截面记 0；与筛选端 compute_daily_ic_frame 同源口径）。"""
    frame = pd.concat({"f": factor_s, "y": label_s}, axis=1).dropna()
    if frame.empty:
        return pd.Series(dtype=float)
    if (
        isinstance(frame.index, pd.MultiIndex)
        and "datetime" in frame.index.names
        and "instrument" in frame.index.names
        and not frame.index.duplicated().any()
    ):
        try:
            f_wide = frame["f"].unstack("instrument")
            y_wide = frame["y"].reindex(index=f_wide.index, columns=f_wide.columns)
            f_np = f_wide.to_numpy(dtype="float64")
            y_np = y_wide.to_numpy(dtype="float64")
            counts = (np.isfinite(f_np) & np.isfinite(y_np)).sum(axis=1)
            keep = counts >= int(min_cross)
            if not keep.any():
                return pd.Series(dtype=float)
            f_keep = f_wide.iloc[np.flatnonzero(keep)]
            y_keep = y_wide.iloc[np.flatnonzero(keep)]
            mask = f_keep.notna() & y_keep.notna()
            fr = f_keep.where(mask).rank(axis=1).to_numpy(dtype="float64")
            yr = y_keep.where(mask).rank(axis=1).to_numpy(dtype="float64")
            corr, n, vx, vy = _rowwise_corr_arrays(fr, yr)
            vals = np.full(len(corr), np.nan, dtype="float64")
            flat = (n >= int(min_cross)) & ((vx <= 1e-18) | (vy <= 1e-18))
            vals[flat] = 0.0
            vals[np.isfinite(corr)] = corr[np.isfinite(corr)]
            out = pd.Series(vals, index=f_keep.index, dtype=float)
            return out[np.isfinite(out.to_numpy())]
        except Exception:
            pass
    daily = {}
    for dt, g in frame.groupby(level="datetime"):
        if len(g) < min_cross:
            continue
        f_rank = g["f"].rank()
        y_rank = g["y"].rank()
        if f_rank.nunique() < 2 or y_rank.nunique() < 2:
            daily[dt] = 0.0
            continue
        ic = f_rank.corr(y_rank)
        if pd.notna(ic):
            daily[dt] = ic
    return pd.Series(daily, dtype=float)


def nw_icir(ic_series: pd.Series, annual_factor: float = 252.0,
            horizon: int = 1) -> float:
    """Newey-West 自相关修正 ICIR，按标签持有期设置最小滞后阶数。"""
    ic_clean = ic_series.dropna()
    n = len(ic_clean)
    if n < 10:
        return 0.0
    mean = float(ic_clean.mean())
    std = float(ic_clean.std())
    if std <= 1e-12 or abs(mean) <= 1e-12:
        return 0.0
    from qlworks.evaluation.ic_analysis import calc_newey_west_tstat
    nw = calc_newey_west_tstat(ic_clean, min_lags=max(0, int(horizon or 1) - 1))
    nw_se = nw.get("nw_std") or 0.0
    n_obs = nw.get("n_obs") or n
    nw_std_series = nw_se * np.sqrt(n_obs) if n_obs > 0 else std
    if nw_std_series <= 1e-12:
        return 0.0
    return mean / nw_std_series * np.sqrt(annual_factor)


def weekly_ic_from_daily(
    daily_ic,
    *,
    min_valid_days: int = 1,
) -> WeeklyICBundle:
    """复用日历 W-FRI 口径聚合日频 IC，保留每周有效计数。"""
    if daily_ic is None:
        daily_ic = pd.Series(dtype=float)
    elif not isinstance(daily_ic, (pd.Series, pd.DataFrame)):
        daily_ic = pd.Series(daily_ic, dtype=float)
    return aggregate_weekly_ic(daily_ic, min_valid_days=min_valid_days)


def attach_weekly_ic_stats(
    ic_stats: dict,
    *,
    min_valid_days: int = 1,
) -> dict:
    """把统一周频 IC 结果、计数与口径版本写入深评 ic_stats。

    入参:
        ic_stats: 至少可含 ic_series（日频 IC Series）；缺失时输出空周频结果。
        min_valid_days: 每周最少有效日数，默认 1（包含首尾部分交易周）。
    出参:
        原字典（就地更新）并返回，新增 weekly_ic/weekly_ic_counts 与版本元数据。
    边界:
        缺失或非法日频序列不伪造零信号，由下游 DSR/准入门 fail-closed。
    """
    stats = ic_stats if isinstance(ic_stats, dict) else {}
    bundle = weekly_ic_from_daily(
        stats.get("ic_series"), min_valid_days=min_valid_days
    )
    stats["weekly_ic"] = bundle.mean
    stats["weekly_ic_counts"] = bundle.counts
    stats["weekly_ic_version"] = bundle.version
    stats["weekly_ic_boundary_week_rule"] = bundle.boundary_week_rule
    stats["weekly_ic_min_valid_days"] = bundle.min_valid_days
    return stats


# ══════════════════════════════════════════════════════════════════════
# 相关矩阵 / 三关准入（机构：低相关 + 增量贡献 + 方向一致）
# ══════════════════════════════════════════════════════════════════════

def compute_correlation_matrix(
    warehouse_root: Path,
    factor_names: list[str],
    start: str,
    end: str,
    series_cache: Optional[dict] = None,
) -> pd.DataFrame:
    """两两 RankIC 相关矩阵（单文件 data.parquet 结构，按日截面均值）。"""
    factor_data = {}
    missing = []
    for name in factor_names:
        series = _load_series_cached(
            warehouse_root, name, start, end, series_cache=series_cache
        )
        if series is None:
            missing.append(name)
            continue
        factor_data[name] = series.rename(name)

    if missing:
        logger.warning(f"[factor_stats] warehouse 无 {start[:4]}~{end[:4]} 数据: {missing}")
        if not factor_data:
            return pd.DataFrame()

    merged = pd.concat(factor_data.values(), axis=1, keys=factor_data.keys())
    merged.columns = merged.columns.get_level_values(0)
    merged = merged.replace([np.inf, -np.inf], np.nan)
    if merged.empty:
        return pd.DataFrame()

    cols = list(merged.columns)
    n_cols = len(cols)
    values = merged.to_numpy(dtype="float64")
    dts = merged.index.get_level_values("datetime")
    dt_codes, _ = pd.factorize(dts, sort=True)
    order = np.argsort(dt_codes, kind="stable")
    sorted_codes = dt_codes[order]
    if len(sorted_codes) == 0:
        return pd.DataFrame()
    boundaries = np.r_[
        0,
        np.flatnonzero(sorted_codes[1:] != sorted_codes[:-1]) + 1,
        len(sorted_codes),
    ]
    corr_sum = np.zeros((n_cols, n_cols), dtype="float64")
    corr_cnt = np.zeros((n_cols, n_cols), dtype="float64")
    for left, right in zip(boundaries[:-1], boundaries[1:]):
        positions = order[left:right]
        block = values[positions]
        valid_rows = ~np.isnan(block).all(axis=1)
        if int(valid_rows.sum()) < 50:
            continue
        raw = pd.DataFrame(block[valid_rows])
        ranked = raw.rank(axis=0, method="average")
        if np.isfinite(ranked.to_numpy(dtype="float64")).all():
            # 完整截面上一秩映射即可，Spearman 与秩的 Pearson 完全等价。
            values_r = ranked.to_numpy(dtype="float64")
            centered = values_r - values_r.mean(axis=0, keepdims=True)
            gram = centered.T @ centered
            sd = np.sqrt(np.diag(gram))
            with np.errstate(divide="ignore", invalid="ignore"):
                corr = gram / np.outer(sd, sd)
        else:
            # 缺测时 Pandas 会按两两公共样本重新秩化，保留该口径确保结果一致。
            corr = ranked.corr(method="spearman").to_numpy(dtype="float64")
        finite = np.isfinite(corr)
        corr_sum[finite] += corr[finite]
        corr_cnt[finite] += 1.0
    if not np.isfinite(corr_cnt).any() or corr_cnt.max() <= 0:
        return pd.DataFrame()
    with np.errstate(divide="ignore", invalid="ignore"):
        out = corr_sum / corr_cnt
    return pd.DataFrame(out, index=cols, columns=cols)


def check_correlation(new_factor: str, existing_factors: list[dict],
                      corr_matrix: pd.DataFrame,
                      threshold: float = 0.70) -> tuple[bool, list[str]]:
    """第一关：与候选池已有因子相关性检验。"""
    if not existing_factors:
        return True, []
    if corr_matrix is None or corr_matrix.empty or new_factor not in corr_matrix.index:
        return False, ["相关矩阵缺失或未包含新因子"]
    missing_cols = [
        str(e.get("name")) for e in existing_factors
        if e.get("name") and e.get("name") not in corr_matrix.columns
    ]
    if missing_cols:
        return False, [f"相关矩阵缺少候选池因子列: {', '.join(missing_cols[:5])}"]
    high_corr = []
    invalid = []
    for e in existing_factors:
        ename = e.get("name")
        if ename and ename in corr_matrix.columns:
            r = abs(corr_matrix.loc[new_factor, ename])
            if pd.isna(r):
                invalid.append(str(ename))
            elif r > threshold:
                high_corr.append(f"{ename}({r:.2f})")
    if invalid:
        return False, [f"相关性不可计算: {', '.join(invalid[:5])}"]
    return (len(high_corr) == 0), high_corr


def _cross_sectional_residual(
    new_series: pd.Series,
    base_rank: pd.DataFrame,
) -> pd.Series:
    """将新因子在每个截面相对已有池因子做线性回归，返回残差序列。

    入参:
        new_series: 新因子序列，MultiIndex(instrument, datetime)。
        base_rank: 已有池因子的截面排名宽表，列=因子名。
    出参:
        与 new_series 同索引的残差序列；截面样本不足的位置为 NaN。
    说明:
        仅用于准入报告中的“剥离已有信息后是否仍有 alpha”诊断，
        不直接改变准入结果。
    """
    if base_rank is None or base_rank.empty:
        return pd.Series(np.nan, index=new_series.index, dtype=float)
    frame = base_rank.copy()
    frame["__new_factor__"] = new_series
    out_vals = np.full(len(frame), np.nan, dtype="float64")
    if frame.empty:
        return pd.Series(out_vals, index=frame.index, dtype=float)
    base_cols = list(base_rank.columns)
    values = frame[base_cols + ["__new_factor__"]].to_numpy(dtype="float64")
    if not isinstance(frame.index, pd.MultiIndex) or "datetime" not in frame.index.names:
        return pd.Series(out_vals, index=frame.index, dtype=float)
    dts = frame.index.get_level_values("datetime")
    dt_codes, _ = pd.factorize(dts, sort=True)
    order = np.argsort(dt_codes, kind="stable")
    sorted_codes = dt_codes[order]
    boundaries = np.r_[
        0,
        np.flatnonzero(sorted_codes[1:] != sorted_codes[:-1]) + 1,
        len(sorted_codes),
    ]
    for left, right in zip(boundaries[:-1], boundaries[1:]):
        positions = order[left:right]
        block = values[positions]
        y = block[:, -1]
        x = block[:, :-1]
        valid = np.isfinite(y) & np.all(np.isfinite(x), axis=1)
        if valid.sum() < max(10, len(base_cols) + 2):
            continue
        design = np.column_stack([np.ones(valid.sum()), x[valid]])
        try:
            beta = np.linalg.lstsq(design, y[valid], rcond=None)[0]
            out_vals[positions[valid]] = y[valid] - design @ beta
        except Exception:
            continue
    return pd.Series(out_vals, index=frame.index, dtype=float)


def _long_short_gross_turnover(
    signal: pd.Series,
    label: pd.Series,
    horizon: int = 5,
    quantile: float = 0.2,
) -> tuple[float, float]:
    """计算多空组合的毛收益与单边换手（用于成本后边际贡献检验）。

    入参:
        signal: 因子/组合得分序列，MultiIndex(instrument, datetime)。
        label: 未来收益标签序列，索引与 signal 对齐。
        horizon: 调仓间隔（交易日），按非重叠采样降低标签重叠。
        quantile: 多头/空头各自选取的截面分位比例。
    出参:
        (平均每期方向对齐后的毛多空收益, 平均单腿单边换手)。
        样本不足时返回 (nan, nan)。
    边界:
        首期从空仓建仓按满换手 1.0 计费，这是真实初始交易成本，
        不做稳态换手平滑；`horizon=None` 按 5 日处理。
    说明:
        多空各 1 单位名义：若单腿单边换手为 t，多空两腿合计成本为
        `2 × 换手 × 单腿往返成本`，与深评 TransactionCostModel 同源。
    """
    if signal is None or label is None:
        return float("nan"), float("nan")
    frame = pd.concat({"sig": signal, "ret": label}, axis=1).dropna()
    if frame.empty or not isinstance(frame.index, pd.MultiIndex):
        return float("nan"), float("nan")
    if "datetime" not in frame.index.names:
        return float("nan"), float("nan")
    dates = frame.index.get_level_values("datetime").unique().sort_values()
    step = max(int(horizon or 5), 1)
    rebal_dates = dates[::step]
    prev_long: Optional[set] = None
    prev_short: Optional[set] = None
    raw_gross: list[float] = []
    turn_list: list[float] = []
    for dt in rebal_dates:
        try:
            day = frame.xs(dt, level="datetime")
        except KeyError:
            continue
        vals = day["sig"].to_numpy(dtype="float64")
        rets = day["ret"].to_numpy(dtype="float64")
        valid = np.isfinite(vals) & np.isfinite(rets)
        n_valid = int(valid.sum())
        if n_valid < 20:
            continue
        vals = vals[valid]
        rets = rets[valid]
        names = day.index.to_numpy()[valid]
        n = max(int(n_valid * float(quantile)), 1)
        if n * 2 >= n_valid:
            n = max(n_valid // 4, 1)
        order = np.argsort(vals, kind="stable")
        short_idx = order[:n]
        long_idx = order[-n:]
        gross = float(rets[long_idx].mean() - rets[short_idx].mean())
        long_set = set(names[long_idx].tolist())
        short_set = set(names[short_idx].tolist())
        if prev_long is None or prev_short is None:
            turn = 1.0
        else:
            turn = 0.5 * (
                len(long_set - prev_long) / max(n, 1)
                + len(short_set - prev_short) / max(n, 1)
            )
        raw_gross.append(gross)
        turn_list.append(float(turn))
        prev_long, prev_short = long_set, short_set
    if len(raw_gross) < 3:
        return float("nan"), float("nan")
    # 用前 60% 调仓期确定方向，避免用全样本收益方向制造前视偏差。
    cut = max(1, int(round(len(raw_gross) * 0.6)))
    head = np.asarray(raw_gross[:cut], dtype="float64")
    head = head[np.isfinite(head)]
    direction = -1.0 if (head.size and float(np.mean(head)) < 0.0) else 1.0
    return float(np.mean(direction * np.asarray(raw_gross, dtype="float64"))), float(
        np.mean(turn_list)
    )


def check_marginal_contribution(new_factor: str, existing_factors: list[dict],
                                label_frame: Optional[pd.Series],
                                corr_matrix: Optional[pd.DataFrame],
                                start: str, end: str,
                                sub_periods: list[tuple[str, str, str]],
                                improve_min: float = 0.0,
                                warehouse_root: Optional[Path] = None,
                                horizon: int = 5,
                                series_cache: Optional[dict] = None,
                                cost_bps: Sequence[float] = (25.0, 50.0),
                                min_net_long_short: float = 0.0,
                                return_frame: Optional[pd.Series] = None,
                                portfolio_config: Optional[Mapping] = None,
                                portfolio_panel: Optional[pd.DataFrame] = None,
                                qlib_data_dir: Optional[Path | str] = None,
                                report_out: Optional[dict] = None,
                                candidate_direction: Optional[object] = None,
                                allow_legacy_compatibility: bool = False) -> tuple[bool, str]:
    """第二关：同标签周期候选池的增量 ICIR 与成本后边际贡献。

    入参:
        new_factor/existing_factors: 候选及现有池因子元数据。
        label_frame/return_frame: 中性化标签与原始可交易收益序列。
        sub_periods: 按年或自定义子区间列表。
        portfolio_panel: 可实施组合市场上下文；提供时启用组合净边际门。
        portfolio_config: 准入阈值字典，可覆盖组合仓位、覆盖率与边际阈值。
        qlib_data_dir: 可选 Qlib 目录，供共享 A 股资格掩码读取。
        report_out: 可选字典；返回 gate_mode 与完整组合净边际报告。
        candidate_direction: 严格早于评估区间的候选方向元数据或调用方显式方向。
        allow_legacy_compatibility: 仅用于诊断/离线兼容的显式旧门禁开关。
    出参:
        (是否通过, 中文说明)；缺序列或组合门未通过时 fail-closed。
    边界:
        默认要求 portfolio_panel 与可实施组合净边际门；缺失即 fail-closed。
        仅显式 allow_legacy_compatibility=True 且未强制组合门时才允许旧路径。
    异常:
        数据缺失转为主流程拒绝；组合评估内部异常按 fail-closed 写入报告。
    注意:
        空池不豁免成本门；组合门只比较候选池与候选加入后的可实施组合，
        不以候选自身 ls_net_annual 替代组合净边际。
    """
    require_portfolio = bool(
        (portfolio_config or {}).get("require_portfolio_net_marginal", False)
    )
    if report_out is not None:
        if portfolio_panel is not None:
            initial_mode = "implementable_portfolio"
        elif allow_legacy_compatibility and not require_portfolio:
            initial_mode = "legacy_compatibility"
        else:
            initial_mode = "portfolio_context_missing"
        report_out.clear()
        report_out.update({
            "gate_mode": initial_mode,
            "portfolio_net_marginal": None,
            "failure_class": (
                "data_unavailable"
                if initial_mode == "portfolio_context_missing"
                else ""
            ),
            "failure_detail": "",
        })
    def _mark_failure(kind: str, detail: str) -> None:
        """在早退路径记录明确的失败类别与审计说明。"""
        if report_out is not None:
            report_out["failure_class"] = str(kind or "")
            report_out["failure_detail"] = str(detail or "")
    if portfolio_panel is None and (
        not allow_legacy_compatibility or require_portfolio
    ):
        detail = "可实施组合净边际缺少市场上下文"
        _mark_failure("data_unavailable", detail)
        return False, detail
    new_horizon = int(horizon or 5)
    same_horizon = [
        f for f in existing_factors
        if _resolve_factor_horizon(f, f.get("label_horizon")) == new_horizon
    ]
    if label_frame is None:
        detail = "准入标签缺失，边际贡献无法检验"
        _mark_failure("data_unavailable", detail)
        return False, detail
    if warehouse_root is None:
        detail = "无 warehouse 根路径，边际贡献无法检验"
        _mark_failure("data_unavailable", detail)
        return False, detail
    if not cost_bps:
        detail = "成本门槛未配置，无法进行成本后检验"
        _mark_failure("data_unavailable", detail)
        return False, detail
    existing_names = [f["name"] for f in same_horizon]
    factor_frames = {}
    missing = []
    for name in existing_names + [new_factor]:
        series = _load_series_cached(
            warehouse_root, name, start, end, series_cache=series_cache
        )
        if series is None:
            missing.append(name)
        else:
            factor_frames[name] = series
    have_existing = [n for n in existing_names if n in factor_frames]
    if new_factor not in factor_frames:
        detail = f"新因子缺少仓库数据，无法检验（缺 {', '.join(missing[:5])}）"
        _mark_failure("data_unavailable", detail)
        return False, detail
    missing_existing = [n for n in existing_names if n not in factor_frames]
    if missing_existing:
        detail = (
            f"候选池因子缺少仓库数据，无法检验增量: "
            f"{', '.join(missing_existing[:5])}"
        )
        _mark_failure("data_unavailable", detail)
        return False, detail
    cost_label = return_frame if return_frame is not None else label_frame

    def _emit_portfolio_report(report: Optional[dict]) -> None:
        """把组合净边际报告写入调用方提供的输出字典。"""
        if report_out is None:
            return
        gate = (report or {}).get("gate") or {}
        report_out.clear()
        report_out.update({
            "gate_mode": "implementable_portfolio",
            "portfolio_net_marginal": report,
            "failure_class": str(gate.get("failure_class") or ""),
            "failure_detail": str(gate.get("detail") or ""),
        })

    def _run_portfolio_gate(pool_frames: dict[str, pd.Series]) -> tuple[bool, str, dict]:
        """运行可实施组合净边际门并返回 (通过, 中文说明, 报告)。"""
        from qlworks.evaluation.ashare_portfolio import (
            _classify_portfolio_gate_failure,
            evaluate_portfolio_net_marginal,
        )

        cfg = resolve_portfolio_gate_config(
            portfolio_config,
            fallback_cost_bps=cost_bps,
        )
        cost_values = cfg["cost_bps"]
        rebalance_days = int(cfg["portfolio_rebalance_days"] or new_horizon)
        directions: dict[str, str] = {}
        for item in same_horizon:
            name = str(item.get("name") or "")
            direction = _factor_direction_metadata(item)
            if name and direction is not None:
                directions[name] = direction
        try:
            report = evaluate_portfolio_net_marginal(
                pool_frames,
                factor_frames[new_factor],
                cost_label,
                market_panel=portfolio_panel,
                pool_directions=directions,
                candidate_direction=candidate_direction,
                qlib_data_dir=qlib_data_dir,
                horizon=new_horizon,
                rebalance_days=rebalance_days,
                top_k=cfg["top_k"],
                max_position_weight=cfg["max_position_weight"],
                max_industry_weight=cfg["max_industry_weight"],
                cost_bps_scenarios=cost_values,
                sub_periods=sub_periods,
                min_factor_coverage=cfg["min_factor_coverage"],
                min_return_coverage=cfg["min_return_coverage"],
                min_market_coverage=cfg["min_market_coverage"],
                min_rebalance_periods=cfg["min_rebalance_periods"],
                min_subperiod_periods=cfg["min_subperiod_periods"],
                min_absolute_net_return=(
                    float(cfg["min_absolute_net_return"])
                    if "min_portfolio_absolute_net_return" in (portfolio_config or {})
                    else float(min_net_long_short)
                ),
                min_absolute_net_sharpe=cfg["min_absolute_net_sharpe"],
                min_net_return_marginal=cfg["min_net_return_marginal"],
                min_net_sharpe_marginal=cfg["min_net_sharpe_marginal"],
                max_subperiod_return_degradation=cfg[
                    "max_subperiod_return_degradation"
                ],
                max_subperiod_sharpe_degradation=cfg[
                    "max_subperiod_sharpe_degradation"
                ],
                require_direction_consistency=cfg["require_direction_consistency"],
                include_candidate_standalone=cfg["include_candidate_standalone"],
                include_periods=cfg["include_periods"],
            )
        except Exception as exc:
            # 异常即失败，但必须留下可复核证据：此前只存 str(exc)，
            # 空消息会退化成 "simulation_error:ValueError"，无法定位根因。
            import traceback

            detail = f"可实施组合净边际评估异常: {type(exc).__name__}: {exc}"
            report = {
                "gate_mode": "error",
                "constraints": {
                    "simulation_error": f"{type(exc).__name__}: {exc}",
                    "simulation_traceback": traceback.format_exc(),
                },
                "gate": {
                    "passed": False,
                    "status": "failed",
                    "mode": "error",
                    "failure_class": "data_error",
                    "reasons": [f"portfolio_error:{type(exc).__name__}"],
                    "detail": detail,
                },
            }
        gate = report.setdefault("gate", {})
        failure_class = str(gate.get("failure_class") or "")
        if not failure_class:
            failure_class = _classify_portfolio_gate_failure(
                gate.get("reasons") or [],
                report.get("gate_mode"),
                report.get("constraints"),
            )
            gate["failure_class"] = failure_class
        return bool(gate.get("passed")), str(gate.get("detail") or ""), report

    def _cost_stats(score: pd.Series) -> list[tuple[float, float]]:
        """按子区间计算方向对齐后的毛收益与单腿单边换手。

        入参: score 为因子或组合得分序列。
        出参: [(毛多空收益, 单腿单边换手), ...]；不足 3 期的区间跳过。
        边界: 使用原始可交易收益标签做成本检验，缺失时调用方已拒绝。
        异常: 不捕获下游索引错误，交由准入主流程 fail-closed。
        注意: 成本计算统一由 TransactionCostModel 按 2 * turn * 单腿往返成本扣除。
        """
        out_stats: list[tuple[float, float]] = []
        for _label, ys, ye in sub_periods:
            g, t = _long_short_gross_turnover(
                slice_period(score, ys, ye),
                slice_period(cost_label, ys, ye),
                horizon=new_horizon,
            )
            if np.isfinite(g) and np.isfinite(t):
                out_stats.append((float(g), float(t)))
        return out_stats

    def _cost_gate(stats: list[tuple[float, float]], baseline: Optional[list[tuple[float, float]]] = None) -> tuple[bool, str]:
        """计算单腿往返成本下的成本后净多空收益与边际变化。

        入参: stats 为候选/组合统计，baseline 为原池统计（冷启动为空）。
        出参: (是否通过, 中文说明)。
        边界: 所有费率档位均须严格高于阈值；非冷启动还须不低于原池。
        异常: 无。
        注意: 多空两腿合计按 2 × turnover × 单腿往返成本扣费。
        """
        from qlworks.pipeline_config import TransactionCostModel

        parts: list[str] = []
        for bp in cost_bps:
            model = TransactionCostModel.from_leg_round_trip_bps(float(bp))
            net_new = float(np.mean([
                g - model.long_short_cost_rate(t) for g, t in stats
            ]))
            if baseline is None:
                ok = net_new > float(min_net_long_short)
                parts.append(f"{float(bp):.0f}bp 成本后净多空 {net_new:+.2%}")
            else:
                net_base = float(np.mean([
                    g - model.long_short_cost_rate(t) for g, t in baseline
                ]))
                ok = net_new > float(min_net_long_short) and net_new >= net_base
                parts.append(
                    f"{float(bp):.0f}bp 成本后净多空 {net_new:+.2%}"
                    f"（原池 {net_base:+.2%}，Δ{net_new - net_base:+.2%}）"
                )
            if not ok:
                return False, "成本后边际贡献未通过: " + "，".join(parts)
        return True, "，".join(parts)

    # 冷启动不能绕过绝对成本门；空池只豁免“与原池比较”，不豁免净收益阈值。
    if not same_horizon:
        if portfolio_panel is not None:
            gate_passed, gate_detail, gate_report = _run_portfolio_gate({})
            _emit_portfolio_report(gate_report)
            if not gate_passed:
                return False, f"可实施组合绝对门未通过: {gate_detail}"
            return True, (
                f"同周期（{new_horizon}日）候选池为空，"
                f"按候选可实施组合绝对门通过；{gate_detail}"
            )
        seed_stats = _cost_stats(factor_frames[new_factor])
        if not seed_stats:
            detail = "同周期候选池为空，且候选成本后收益样本不足"
            _mark_failure("data_unavailable", detail)
            return False, detail
        cost_ok, cost_detail = _cost_gate(seed_stats)
        if not cost_ok:
            _mark_failure("negative_marginal", cost_detail)
            return False, cost_detail
        return True, (
            f"同周期（{new_horizon}日）候选池为空，"
            f"按候选绝对成本门通过；{cost_detail}"
        )
    base = pd.DataFrame({n: factor_frames[n] for n in have_existing})
    base_rank = base.groupby(level="datetime").rank(pct=True)
    s0 = base_rank.mean(axis=1)
    joined = pd.concat({"s0": s0, "new": factor_frames[new_factor]}, axis=1)
    joined_rank = joined.groupby(level="datetime").rank(pct=True)
    s1 = (joined_rank["s0"] + joined_rank["new"]) / 2
    residual_series = _cross_sectional_residual(
        factor_frames[new_factor], base_rank
    )
    details = []
    deltas = []
    residual_icirs = []
    for label, ys, ye in sub_periods:
        ic0 = daily_ic_series(slice_period(s0, ys, ye), slice_period(label_frame, ys, ye))
        ic1 = daily_ic_series(slice_period(s1, ys, ye), slice_period(label_frame, ys, ye))
        if len(ic0) < 10 or len(ic1) < 10:
            continue
        icir0 = nw_icir(ic0, horizon=new_horizon)
        icir1 = nw_icir(ic1, horizon=new_horizon)
        deltas.append(icir1 - icir0)
        details.append(f"{label} ICIR_NW {icir0:.3f}→{icir1:.3f} (Δ{icir1 - icir0:+.3f})")
        try:
            ric = daily_ic_series(
                slice_period(residual_series, ys, ye),
                slice_period(label_frame, ys, ye),
            )
            if len(ric) >= 10:
                residual_icirs.append(nw_icir(ric, horizon=new_horizon))
        except Exception:
            pass
    if not deltas:
        detail = "增量 ICIR 检验子时段样本不足"
        _mark_failure("data_unavailable", detail)
        return False, detail
    avg_delta = float(np.mean(deltas))
    residual_note = (
        f"; 剥离已有时序独立残差 ICIR_NW={float(np.mean(residual_icirs)):+.3f}"
        if residual_icirs else ""
    )
    if avg_delta < improve_min:
        _mark_failure(
            "negative_marginal",
            f"增量 ICIR 边际贡献为负: {avg_delta:+.3f}",
        )
        return False, (
            f"增量 ICIR 边际贡献为负: {avg_delta:+.3f} "
            f"({'; '.join(details)}){residual_note}"
        )

    if portfolio_panel is not None:
        pool_frames = {name: factor_frames[name] for name in have_existing}
        gate_passed, gate_detail, gate_report = _run_portfolio_gate(pool_frames)
        _emit_portfolio_report(gate_report)
        if not gate_passed:
            return False, f"可实施组合净边际未通过: {gate_detail}"
        return True, (
            f"增量 ICIR 边际贡献: {avg_delta:+.3f} "
            f"({'; '.join(details)}){residual_note}；"
            f"可实施组合净边际: {gate_detail}"
        )

    # 成本后多空收益门：基准 25bp 与压力 50bp 均须为正，且加入新因子后不得
    # 低于原池组合（成本后边际贡献非负）；冷启动另走绝对成本门。
    base_stats = _cost_stats(s0)
    comb_stats = _cost_stats(s1)
    if not base_stats or not comb_stats:
        detail = "成本后多空收益样本不足，无法检验"
        _mark_failure("data_unavailable", detail)
        return False, detail
    cost_ok, cost_detail = _cost_gate(comb_stats, base_stats)
    cost_note = "；成本后: " + cost_detail
    if not cost_ok:
        _mark_failure("negative_marginal", cost_detail)
        return False, (
            f"成本后边际贡献未通过: {avg_delta:+.3f} "
            f"({'; '.join(details)}){cost_note}"
        )
    return True, (
        f"增量 ICIR 边际贡献: {avg_delta:+.3f} "
        f"({'; '.join(details)}){residual_note}{cost_note}"
    )


def check_direction_consistency(new_factor: str, label_frame: Optional[pd.Series],
                                start: str, end: str,
                                sub_periods: list[tuple[str, str, str]],
                                warehouse_root: Optional[Path] = None,
                                series_cache: Optional[dict] = None) -> tuple[bool, str]:
    """第三关：分年度 IC 方向一致性（子时段 IC 同号）。"""
    if warehouse_root is None:
        return False, "无 warehouse 根路径，方向一致性无法检验"
    series = _load_series_cached(
        warehouse_root, new_factor, start, end, series_cache=series_cache
    )
    if series is None:
        return False, "因子无 warehouse 数据，方向一致性无法检验"
    if len(series) < 1000:
        return False, "数据量不足，方向一致性无法检验"
    if label_frame is None:
        return False, "准入标签缺失，方向一致性无法检验"
    ic_means = []
    details = []
    for label, ys, ye in sub_periods:
        ic_series = daily_ic_series(slice_period(series, ys, ye), slice_period(label_frame, ys, ye))
        if ic_series.empty:
            continue
        ic_means.append(ic_series.mean())
        details.append(f"{label} IC={ic_series.mean():.4f}")
    if len(ic_means) < 2:
        return False, "有效子时段不足，方向一致性无法检验"
    if all(v > 0 for v in ic_means) or all(v < 0 for v in ic_means):
        return True, "IC 方向一致: " + "; ".join(details)
    return False, "IC 方向不一致: " + "; ".join(details)


def check_oos_strength(new_factor: str, label_frame: Optional[pd.Series],
                       start: str, end: str, min_icir: float,
                       warehouse_root: Optional[Path] = None,
                       horizon: int = 5,
                       series_cache: Optional[dict] = None) -> tuple[bool, str]:
    """准入窗样本外绝对强度：窗口内 |ICIR_NW| ≥ min_icir。

    与边际贡献关互补：边际关检验"加入后组合 ICIR 不降"（防冗余），
    本关检验因子自身在样本外窗口的绝对强度（防弱因子入库）。
    负向反转因子按 |ICIR| 判定强度。

    数据不足时按 fail-closed 返回未通过，避免缺失数据静默放行。
    """
    if warehouse_root is None:
        return False, "无 warehouse 根路径，强度检验无法执行"
    series = _load_series_cached(
        warehouse_root, new_factor, start, end, series_cache=series_cache
    )
    if series is None:
        return False, "因子无 warehouse 数据，强度检验无法执行"
    if len(series) < 1000:
        return False, "数据量不足，强度检验无法执行"
    if label_frame is None:
        return False, "标签缺失，强度检验无法执行"
    ic_series = daily_ic_series(slice_period(series, start, end),
                               slice_period(label_frame, start, end))
    if len(ic_series) < 10:
        return False, "IC 样本不足，强度检验无法执行"
    icir = abs(nw_icir(ic_series, horizon=horizon))
    if icir < min_icir:
        return False, f"样本外 ICIR_NW={icir:.3f} < {min_icir}"
    return True, f"样本外 ICIR_NW={icir:.3f} ≥ {min_icir}"


def build_factor_horizon_profile(
    warehouse_root: Path,
    factor_name: str,
    label_frames: dict[int, Optional[pd.Series]],
    *,
    horizons: Sequence[int] = (5, 10, 20, 40, 60),
    start: str,
    end: str,
    direction: Optional[str] = None,
    min_obs: int = 10,
    series_cache: Optional[dict] = None,
) -> dict:
    """生成因子多周期画像，供说明文件给出调仓周期建议。

    入参:
        warehouse_root: 因子仓库根目录。
        factor_name: 因子名。
        label_frames: {horizon: 已对齐标签序列}，由调用方按统一窗口加载。
        horizons: 待评估周期列表。
        start/end: 评估区间。
        direction: 准入方向 positive/negative；用于优先选同方向周期。
        min_obs: 单周期最少有效 IC 天数。
    出参:
        含 evaluated/best_horizon/suggested_rebalance_days 的诊断字典。
    说明:
        多周期画像只作建议，不改变准入使用的 label_horizon，避免用多个
        周期反复挑最优结果造成选择偏差。
    """
    series = _load_series_cached(
        warehouse_root, factor_name, start, end, series_cache=series_cache
    )
    if series is None:
        return {
            "status": "error",
            "error": "factor warehouse series missing",
            "evaluated": [],
            "selection_method": "diagnostic_profile",
        }
    rows = []
    for h in sorted({max(int(x or 5), 1) for x in horizons}):
        label = label_frames.get(h)
        if label is None:
            rows.append({"horizon": h, "status": "missing_label"})
            continue
        try:
            ic = daily_ic_series(
                slice_period(series, start, end),
                slice_period(label, start, end),
            )
        except Exception as exc:
            rows.append({"horizon": h, "status": "error", "error": str(exc)})
            continue
        n_obs = int(len(ic))
        if n_obs < int(min_obs or 10):
            rows.append({
                "horizon": h, "status": "insufficient_data", "n_obs": n_obs,
            })
            continue
        mean = float(ic.mean())
        icir = float(nw_icir(ic, horizon=h))
        if not np.isfinite(icir):
            rows.append({
                "horizon": h, "status": "non_finite", "n_obs": n_obs,
                "ic_mean": mean,
            })
            continue
        rows.append({
            "horizon": h,
            "status": "ok",
            "ic_mean": round(mean, 6),
            "icir_nw": round(icir, 4),
            "positive_ic_ratio": round(float((ic > 0).mean()), 4),
            "n_obs": n_obs,
            "n_independent_periods": round(n_obs / float(h), 1),
        })

    valid = [r for r in rows if r.get("status") == "ok"]
    if not valid:
        return {
            "status": "insufficient_data",
            "evaluated": rows,
            "best_horizon": None,
            "suggested_rebalance_days": None,
            "selection_method": "diagnostic_profile",
        }
    direction_text = str(direction or "").lower()
    direction_sign = 1 if direction_text in {"positive", "long", "1", "+1"} else (
        -1 if direction_text in {"negative", "short", "-1"} else 0
    )
    candidates = valid
    if direction_sign:
        same_sign = [
            r for r in valid
            if (float(r["ic_mean"]) * direction_sign) > 0
        ]
        if same_sign:
            candidates = same_sign
    best = max(candidates, key=lambda r: (abs(float(r["icir_nw"])), -int(r["horizon"])))
    best_h = int(best["horizon"])
    return {
        "status": "ok",
        "evaluated": rows,
        "best_horizon": best_h,
        "suggested_rebalance_days": best_h,
        "suggested_holding_days": best_h,
        "selection_method": "diagnostic_profile",
        "note": "周期画像仅作建议；准入决策仍以 label_horizon 为准，避免多周期择优偏差",
    }


def check_walk_forward_gate(
    walk_forward: Optional[dict],
    *,
    min_icir: float = 0.5,
    min_direction_match: float = 0.55,
    min_windows: int = 2,
) -> tuple[bool, str]:
    """检查 Walk-Forward 估计-外推结果是否达到准入底线。

    入参:
        walk_forward: FactorEvaluator 输出的 walk_forward 字典。
        min_icir: 外推对齐 ICIR 最低值。
        min_direction_match: 有效窗口方向兑现率最低值。
        min_windows: 最少有效外推窗口数。
    出参:
        (是否通过, 中文说明)；缺少结果或字段异常时 fail-closed。
    边界:
        只消费样本内/外推窗口结果，不读取 2023+ 最终测试数据。
    异常:
        不抛出；字段缺失或无法转 float 时直接拒绝。
    注意:
        wf_icir 已按训练段方向对齐，必须为正，不能再次取绝对值。
    """
    if not isinstance(walk_forward, dict) or not walk_forward:
        return False, "缺少 Walk-Forward 结果"
    try:
        n_eval = int(walk_forward.get("n_evaluated") or 0)
        wf_icir = float(walk_forward.get("wf_icir"))
        match = float(walk_forward.get("direction_match_ratio"))
    except (TypeError, ValueError):
        return False, "Walk-Forward 结果字段非法"
    if n_eval < int(min_windows):
        plan = walk_forward.get("fold_plan") or {}
        extra = ""
        if isinstance(plan, dict) and plan:
            extra = (
                f"（方案 {plan.get('mode')}: train={plan.get('train_days')}, "
                f"valid={plan.get('valid_days')}, step={plan.get('step_days')}）"
            )
        return False, f"Walk-Forward 有效窗口不足: {n_eval} < {int(min_windows)}{extra}"
    if not np.isfinite(wf_icir) or wf_icir < float(min_icir):
        return False, f"Walk-Forward ICIR 不足: {wf_icir:.3f} < {float(min_icir):.3f}"
    if not np.isfinite(match) or match < float(min_direction_match):
        return False, (
            f"Walk-Forward 方向兑现率不足: {match:.3f} "
            f"< {float(min_direction_match):.3f}"
        )
    return True, (
        f"Walk-Forward 通过: ICIR={wf_icir:.3f}, "
        f"方向兑现={match:.1%}, 窗口={n_eval}"
    )


def _factor_direction_metadata(factor_info: Optional[Mapping]) -> Optional[str]:
    """从严格早于评估区间的因子元数据提取候选方向。

    入参:
        factor_info: 因子定义/队列元数据，可含 direction、expected_direction、
            logic.expected_direction 或 mining_meta 方向字段。
    出参:
        positive/negative 字符串；缺失或非法时返回 None，由组合门 fail-closed。
    边界:
        不读取任何评估区间收益或 IC，不从数据反推符号。
    异常:
        无；仅做保守文本归一化。
    注意:
        自动挖掘的 expected_direction 必须在求值前由假设策略/显式元数据确定，
        不得由 ICIR、IC 或评估期表现回填。
    """
    if not isinstance(factor_info, Mapping):
        return None
    logic = factor_info.get("logic")
    logic = logic if isinstance(logic, Mapping) else {}
    mining_meta = factor_info.get("mining_meta")
    mining_meta = mining_meta if isinstance(mining_meta, Mapping) else {}
    parsed: set[str] = set()
    for value in (
        factor_info.get("direction"),
        factor_info.get("expected_direction"),
        logic.get("expected_direction"),
        logic.get("direction"),
        mining_meta.get("direction"),
        mining_meta.get("expected_direction"),
    ):
        if value is None:
            continue
        if isinstance(value, (bool, np.bool_)):
            return None
        if isinstance(value, (int, float, np.integer, np.floating)):
            if pd.isna(value):
                return None
            number = float(value)
            if number == 1.0:
                parsed.add("positive")
            elif number == -1.0:
                parsed.add("negative")
            else:
                return None
            continue
        text = str(value).strip().lower()
        if not text:
            continue
        if text in ("positive", "pos", "+1", "1", "long"):
            parsed.add("positive")
        elif text in ("negative", "neg", "-1", "short"):
            parsed.add("negative")
        else:
            return None
    return next(iter(parsed)) if len(parsed) == 1 else None


def _validate_admitted_direction_traceability(entry: Mapping) -> tuple[str, str]:
    """校验 admitted 条目的方向与溯源字段，缺失或冲突时 fail-closed。

    入参:
        entry: 候选池 admitted 条目，必须含 direction、expected_direction
            与 direction_source。
    出参:
        (规范化方向, direction_source)。
    边界:
        仅接受合法方向值；direction 与 expected_direction 必须一致，且不得与
        logic/mining_meta 中的方向字段冲突。
    异常:
        条目结构非法、字段缺失、冲突或来源不在白名单时抛出 ValueError。
    注意:
        direction_source 必须来自真实链路或显式 unknown_backfill，禁止用
        IC/ICIR 证据伪装为预评估来源。
    """
    if not isinstance(entry, Mapping):
        raise ValueError("admitted 候选池条目结构非法")
    label = str(entry.get("name") or "<unknown>")
    direction = _factor_direction_metadata({"direction": entry.get("direction")})
    expected = _factor_direction_metadata({
        "expected_direction": entry.get("expected_direction"),
    })
    combined = _factor_direction_metadata(entry)
    if direction is None:
        raise ValueError(f"admitted 条目缺少合法方向 direction: {label}")
    if expected is None:
        raise ValueError(f"admitted 条目缺少合法方向 expected_direction: {label}")
    if direction != expected or combined != direction:
        raise ValueError(
            f"admitted 条目方向 direction 与 expected_direction 冲突: {label}"
        )
    source = str(entry.get("direction_source") or "").strip()
    if source not in KNOWN_DIRECTION_SOURCES:
        raise ValueError(
            f"admitted 条目缺少合法方向溯源 direction_source: {label} ({source!r})"
        )
    return str(direction), source


def _validate_candidate_pool_directions(pool: Mapping) -> None:
    """校验候选池 factors 区所有 admitted 条目的方向溯源字段。

    入参:
        pool: 候选池字典。
    出参:
        无；校验通过时静默返回。
    边界:
        仅校验 factors 区；watchlist/rejected/retired 不要求方向溯源。
    异常:
        factors 区结构非法或任一 admitted 条目缺字段/冲突时抛出 ValueError。
    注意:
        在目录同步与文件落盘前调用，保证失败时不留下部分写入。
    """
    if not isinstance(pool, Mapping):
        raise ValueError("候选池结构非法")
    for entry in pool.get("factors") or []:
        if not isinstance(entry, Mapping):
            raise ValueError("候选池 factors 条目结构非法")
        if entry.get("status") not in (None, "admitted"):
            continue
        _validate_admitted_direction_traceability(entry)


def admit_factor(new_factor_name: str, new_factor_info: dict,
                 existing_factors: list[dict], corr_matrix: pd.DataFrame,
                 label_frame: Optional[pd.Series],
                 thresholds: dict,
                 sub_periods: list[tuple[str, str, str]],
                 corr_start: str, corr_end: str,
                 warehouse_root: Optional[Path] = None,
                 horizon: int = 5,
                 series_cache: Optional[dict] = None,
                 return_frame: Optional[pd.Series] = None,
                 walk_forward: Optional[dict] = None,
                 portfolio_panel: Optional[pd.DataFrame] = None,
                 qlib_data_dir: Optional[Path | str] = None,
                 allow_legacy_cost_gate: bool = False) -> dict:
    """四关准入检验（低相关 + 增量贡献 + 方向一致 + 样本外强度）。

    portfolio_panel 提供时，成本后边际关升级为可实施组合净边际门；
    allow_legacy_cost_gate 仅用于显式诊断/离线兼容，生产路径不得默认开启。
    qlib_data_dir 供共享 A 股资格/执行掩码读取。
    """
    result = {
        "name": new_factor_name,
        "tier": new_factor_info.get("_tier", "satellite"),
        "category": normalize_factor_family(new_factor_info.get("category", "")),
        "sub_category": new_factor_info.get("sub_category", ""),
        "meaning": new_factor_info.get("meaning", ""),
        "_source_file": new_factor_info.get("_source_file", ""),
        "admitted": False,
        "reasons": [],
        "corr_check": {"passed": False, "high_corr_factors": []},
        "marginal_check": {"passed": False, "detail": ""},
        "direction_check": {"passed": False, "detail": ""},
        "strength_check": {"passed": False, "detail": ""},
        "walk_forward_check": {"passed": False, "detail": ""},
        "horizon_profile": new_factor_info.get("horizon_profile") or {},
    }
    corr_passed, high_corr = check_correlation(
        new_factor_name, existing_factors, corr_matrix,
        threshold=thresholds.get("max_correlation_existing", 0.70))
    result["corr_check"]["passed"] = corr_passed
    result["corr_check"]["high_corr_factors"] = high_corr
    if not corr_passed:
        result["reasons"].append(f"相关性检验未通过: 与 {', '.join(high_corr)} 高度相关")

    marginal_report: dict = {}
    marginal_passed, marginal_detail = check_marginal_contribution(
        new_factor_name, existing_factors, label_frame, corr_matrix,
        start=corr_start, end=corr_end, sub_periods=sub_periods,
        improve_min=thresholds.get("icir_improve_min", 0.05),
        warehouse_root=warehouse_root, horizon=horizon,
        series_cache=series_cache,
        cost_bps=thresholds.get("cost_bps", (25.0, 50.0)),
        min_net_long_short=thresholds.get("min_net_long_short", 0.0),
        return_frame=return_frame,
        portfolio_config=thresholds,
        portfolio_panel=portfolio_panel,
        qlib_data_dir=qlib_data_dir,
        report_out=marginal_report,
        candidate_direction=_factor_direction_metadata(new_factor_info),
        allow_legacy_compatibility=bool(allow_legacy_cost_gate))
    result["marginal_check"]["passed"] = marginal_passed
    result["marginal_check"]["detail"] = marginal_detail
    if marginal_report:
        result["marginal_check"].update(marginal_report)
    if not marginal_passed:
        result["reasons"].append(f"边际贡献检验未通过: {marginal_detail}")

    dir_passed, dir_detail = check_direction_consistency(
        new_factor_name, label_frame, start=corr_start, end=corr_end,
        sub_periods=sub_periods, warehouse_root=warehouse_root,
        series_cache=series_cache)
    result["direction_check"]["passed"] = dir_passed
    result["direction_check"]["detail"] = dir_detail
    if not dir_passed:
        result["reasons"].append(f"方向一致性未通过: {dir_detail}")

    strength_passed, strength_detail = check_oos_strength(
        new_factor_name, label_frame, start=corr_start, end=corr_end,
        min_icir=thresholds.get("min_oos_icir", 0.5),
        warehouse_root=warehouse_root, horizon=horizon,
        series_cache=series_cache)
    result["strength_check"]["passed"] = strength_passed
    result["strength_check"]["detail"] = strength_detail
    if not strength_passed:
        result["reasons"].append(f"样本外强度未通过: {strength_detail}")

    require_wf = bool(thresholds.get("require_walk_forward", False)) or walk_forward is not None
    if require_wf:
        wf_passed, wf_detail = check_walk_forward_gate(
            walk_forward,
            min_icir=float(thresholds.get("min_wf_icir", thresholds.get("min_oos_icir", 0.5))),
            min_direction_match=float(thresholds.get("min_wf_direction_match", 0.55)),
            min_windows=int(thresholds.get("min_wf_windows", 2)),
        )
        result["walk_forward_check"]["passed"] = wf_passed
        result["walk_forward_check"]["detail"] = wf_detail
        if not wf_passed:
            result["reasons"].append(f"Walk-Forward 未通过: {wf_detail}")
    else:
        wf_passed, wf_detail = True, "当前阈值未要求 Walk-Forward"
        result["walk_forward_check"]["passed"] = True
        result["walk_forward_check"]["detail"] = wf_detail

    result["admitted"] = (
        corr_passed and marginal_passed and dir_passed
        and strength_passed and wf_passed
    )
    return result


# ══════════════════════════════════════════════════════════════════════
# 候选池（Alpha Book v2）读写 / 准入编排
# ══════════════════════════════════════════════════════════════════════

def _catalog_root_for_pool_path(pool_path: Path) -> Optional[Path]:
    """标准 factor_data/registry/candidate_pool.json 路径启用统一资产目录。"""
    path = Path(pool_path).resolve()
    expected = ("factor_data", "registry", "candidate_pool.json")
    if len(path.parts) >= 3 and tuple(path.parts[-3:]) == expected:
        return path.parents[2]
    return None


def load_candidate_pool(pool_path: Path, thresholds: dict) -> dict:
    """读取候选池；标准路径从统一资产目录生成，临时路径保留旧文件兼容。"""
    catalog_root = _catalog_root_for_pool_path(pool_path)
    if catalog_root is not None:
        from qlworks.asset_catalog import FactorAssetCatalog

        with FactorAssetCatalog(root=catalog_root) as catalog:
            catalog.ensure_bootstrapped(catalog_root)
            return catalog.export_candidate_pool(thresholds)
    if pool_path.exists():
        with open(pool_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if "factors" not in data:
            legacy = data.get("candidate_pool") or []
            return {
                "_meta": {"version": "2.0", "set_version": "v1",
                          "description": "多因子准入候选池（Alpha Book）— 由唯一评测脚本三关检验写入，下游 train_tree-doubao.py 从此读取因子名单",
                          "pipeline_note": "v1 旧格式自动迁移，遗留候选仅登记 rejected",
                          "updated_at": pd.Timestamp.now().isoformat()[:19],
                          "admit_thresholds": thresholds},
                "factors": [], "rejected": legacy,
                "stats": {"total_candidates": len(legacy), "admitted": 0,
                          "rejected_corr": 0, "rejected_marginal": 0, "rejected_direction": 0},
            }
        data.setdefault("watchlist", [])
        data.setdefault("stats", {})
        _validate_candidate_pool_directions(data)
        return data
    return {
        "_meta": {"version": "2.0", "set_version": "v1",
                  "description": "多因子准入候选池（Alpha Book）— 由唯一评测脚本三关检验写入，下游 train_tree-doubao.py 从此读取因子名单",
                  "updated_at": pd.Timestamp.now().isoformat()[:19],
                  "admit_thresholds": thresholds},
        "factors": [], "rejected": [], "watchlist": [],
        "stats": {"total_candidates": 0, "admitted": 0,
                  "rejected_corr": 0, "rejected_marginal": 0, "rejected_direction": 0,
                  "watchlisted": 0},
    }


def save_candidate_pool(pool: dict, pool_path: Path, run_id: str = ""):
    """同步统一资产目录并原子写候选池投影，避免状态分叉与截断。"""
    _validate_candidate_pool_directions(pool)
    catalog_root = _catalog_root_for_pool_path(pool_path)
    catalog = None
    target_pool = pool
    if catalog_root is not None:
        from qlworks.asset_catalog import FactorAssetCatalog

        catalog = FactorAssetCatalog(root=catalog_root)
        try:
            catalog.ensure_bootstrapped(catalog_root)
            thresholds = (pool.get("_meta") or {}).get("admit_thresholds") or {}
            catalog.sync_candidate_pool(
                pool,
                change_reason="candidate_pool_save",
                manifest={"data_cutoff": (pool.get("_meta") or {}).get("updated_at")},
                run_id=run_id,
            )
            target_pool = catalog.export_candidate_pool(thresholds)
        except Exception:
            catalog.close()
            raise
    pool_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(
        prefix=pool_path.name, suffix=".tmp", dir=str(pool_path.parent)
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(target_pool, f, ensure_ascii=False, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, pool_path)
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        if catalog is not None:
            catalog.close()
        raise
    if catalog is not None:
        catalog.record_projection("candidate_pool", pool_path)
        catalog.close()
    logger.info(f"[factor_stats] 候选池已更新: {pool_path}（factors={len(target_pool['factors'])}, watchlist={len(target_pool.get('watchlist', []))}, rejected={len(target_pool['rejected'])}）")


def bump_set_version(pool: dict) -> str:
    meta = pool.setdefault("_meta", {})
    cur = meta.get("set_version", "v1")
    try:
        n = int(str(cur).lstrip("v")) + 1
    except (ValueError, TypeError):
        n = 2
    meta["set_version"] = f"v{n}"
    return meta["set_version"]


def _resolve_factor_horizon(factor_info: dict, explicit: Optional[int] = None) -> int:
    """从显式参数或因子元数据解析标签持有期。"""
    candidates = [
        explicit,
        (factor_info or {}).get("label_horizon"),
        ((factor_info or {}).get("mining_meta") or {}).get("label_horizon"),
        ((factor_info or {}).get("parameters") or {}).get("label_horizon"),
    ]
    for value in candidates:
        if value is None:
            continue
        try:
            h = int(value)
        except (TypeError, ValueError):
            continue
        if h > 0:
            return h
    return 5


def admit_entry(factor_name: str, factor_info: dict, result: dict, tier: str,
                ic_mean: float, icir_nw: float, eval_tags: Optional[dict] = None,
                label_horizon: Optional[int] = None,
                experiment_id: str = "",
                experiment_identity: Optional[dict] = None) -> Optional[dict]:
    """构造候选池 Alpha Book 标准条目，并保留预评估方向元数据。

    eval_tags: [2026-11-20] 深评环境标签（普适性/近期有效性/趋势/成本特征），
              供下游训练按行情环境选用因子；缺省为空 dict。
    """
    if ic_mean is None:
        print(f"[admit] {factor_name}: 评测无 IC 指标，判 pending_data，不入池")
        return None
    metadata_direction = _factor_direction_metadata(factor_info)
    if metadata_direction is None:
        print(f"[admit] {factor_name}: 缺少合法预评估方向元数据，拒绝入池")
        return None
    direction = metadata_direction
    explicit_source = str(factor_info.get("direction_source") or "").strip()
    if explicit_source:
        if explicit_source not in KNOWN_DIRECTION_SOURCES:
            print(
                f"[admit] {factor_name}: 非法 direction_source="
                f"{explicit_source!r}，拒绝入池"
            )
            return None
        direction_source = explicit_source
    else:
        direction_source = DIRECTION_SOURCE_PRE_EVALUATION
    horizon = _resolve_factor_horizon(factor_info, label_horizon)
    horizon_profile = factor_info.get("horizon_profile") or {}
    now = datetime.now().isoformat(timespec="seconds")
    ic_mean_val = float(ic_mean) if ic_mean is not None else None
    icir_val = float(icir_nw) if icir_nw is not None else None
    result["latest_icir"] = icir_val
    eval_tags = eval_tags or {}
    entry = {
        "name": factor_name,
        "tier": tier,
        "direction": direction,
        "expected_direction": direction,
        "direction_source": direction_source,
        "category": normalize_factor_family(factor_info.get("category", "")),
        "sub_category": factor_info.get("sub_category", ""),
        "meaning": factor_info.get("meaning", ""),
        "source_file": factor_info.get("_source_file", ""),
        "latest_icir": float(icir_val or 0),
        "label_horizon": horizon,
        "suggested_rebalance_days": (
            horizon_profile.get("suggested_rebalance_days") or horizon
        ),
        "horizon_profile": horizon_profile,
        "admitted_at": now,
        "eval_date": now,
        "rolling_ic": {},
        "tier_history": [{"tier": tier, "at": now}],
        "status": "admitted",
        # [2026-11-20] 环境/时效标签：普适性分段、近期有效性、边际趋势、成本特征
        "eval_tags": eval_tags,
        "_metrics": {"ic_mean": ic_mean_val, "icir_nw": icir_val},
        "_screening": result,
    }
    if experiment_id:
        entry["experiment_id"] = str(experiment_id)
    if isinstance(experiment_identity, dict) and experiment_identity:
        entry["experiment_identity"] = dict(experiment_identity)
    return entry


def _remove_from_other_pool_sections(pool: dict, name: str, keep: str) -> None:
    """确保同一因子只保留在一个候选池状态区段中。

    入参:
        pool: 候选池字典。
        name: 因子名。
        keep: 当前决策应该保留的区段。
    说明:
        重新准入此前为 rejected/watchlist 的因子时，旧条目若不先移除，
        sync_candidate_pool 会按区段顺序再次覆盖新状态。
    """
    for section in ("factors", "watchlist", "rejected", "retired"):
        if section == keep:
            continue
        pool[section] = [
            item for item in (pool.get(section) or [])
            if not (isinstance(item, dict) and str(item.get("name") or "") == name)
        ]


def run_admit_decision(pool_path: Path, thresholds: dict,
                       warehouse_root: Path,
                       factor_name: str, factor_info: dict, tier: str,
                       ic_mean: float, icir_nw: float,
                       label_frame: Optional[pd.Series] = None,
                       eval_tags: Optional[dict] = None,
                       label_horizon: Optional[int] = None,
                       admission_window: Optional[dict] = None,
                       series_cache: Optional[dict] = None,
                       horizon_profile_builder: Optional[Callable[[], dict]] = None,
                       catalog_run_id: str = "",
                       return_frame: Optional[pd.Series] = None,
                       walk_forward: Optional[dict] = None,
                       experiment_id: str = "",
                       experiment_identity: Optional[dict] = None,
                       portfolio_panel: Optional[pd.DataFrame] = None,
                       qlib_data_dir: Optional[Path | str] = None,
                       allow_legacy_cost_gate: bool = False) -> bool:
    """单因子评测完成后立即执行准入决策并写候选池。

    admission_window 可由调用方按 horizon 传入更长前置窗口；未传时按
    horizon 的默认窗口年数构造，但始终严格早于 admission_cutoff_date。
    """
    cutoff = thresholds.get("admission_cutoff_date")
    if not cutoff:
        raise ValueError("[factor_stats] thresholds 缺少 admission_cutoff_date")
    horizon = _resolve_factor_horizon(factor_info, label_horizon)
    if admission_window is None:
        from qlworks.pipeline_config import admission_window_years_for_horizon

        years = admission_window_years_for_horizon(
            horizon, thresholds.get("admission_window_years", 3)
        )
        win = build_admission_window(cutoff, years)
    else:
        win = dict(admission_window)
    sub_periods = win["sub_periods"]
    corr_start, corr_end = win["corr_start"], win["corr_end"]

    pool = load_candidate_pool(pool_path, thresholds)
    existing = list(pool.get("factors", []))
    if any(f.get("name") == factor_name for f in existing):
        print(f"  [admit] {factor_name} 已在候选池中，跳过")
        return True
    corr_matrix = compute_correlation_matrix(
        warehouse_root,
        [factor_name] + [f["name"] for f in existing],
        corr_start, corr_end,
        series_cache=series_cache)
    result = admit_factor(factor_name, factor_info, existing, corr_matrix,
                          label_frame, thresholds, sub_periods,
                          corr_start, corr_end, warehouse_root,
                          horizon=horizon, series_cache=series_cache,
                          return_frame=return_frame,
                          walk_forward=walk_forward,
                          portfolio_panel=portfolio_panel,
                          qlib_data_dir=qlib_data_dir,
                          allow_legacy_cost_gate=allow_legacy_cost_gate)
    print(f"   [准入] 相关:{'✓' if result['corr_check']['passed'] else '✗'} "
          f"边际:{'✓' if result['marginal_check']['passed'] else '✗'} "
          f"方向:{'✓' if result['direction_check']['passed'] else '✗'}")
    if result["admitted"]:
        # 多周期画像只在四关通过后计算，避免为最终被拒因子加载多套标签。
        if horizon_profile_builder is not None:
            try:
                profile = horizon_profile_builder()
            except Exception as exc:
                profile = {
                    "status": "error",
                    "error": str(exc),
                    "selection_method": "diagnostic_profile",
                }
            if profile:
                factor_info["horizon_profile"] = profile
                result["horizon_profile"] = profile
        resolved_identity = dict(
            experiment_identity
            or factor_info.get("experiment_identity")
            or result.get("experiment_identity")
            or {}
        )
        resolved_experiment_id = str(
            experiment_id
            or factor_info.get("experiment_id")
            or result.get("experiment_id")
            or ""
        ).strip()
        if not resolved_experiment_id and resolved_identity:
            from qlworks.experiment_identity import experiment_id_from_identity

            resolved_experiment_id = experiment_id_from_identity(resolved_identity)
        entry = admit_entry(
            factor_name, factor_info, result, tier, ic_mean, icir_nw,
            eval_tags=eval_tags, label_horizon=horizon,
            experiment_id=resolved_experiment_id,
            experiment_identity=resolved_identity,
        )
        if entry is None:
            return False
        _remove_from_other_pool_sections(pool, factor_name, "factors")
        pool["factors"].append(entry)
        print(f"   [准入] {factor_name} (tier={tier}, direction={entry['direction']}, icir={entry['latest_icir']:.2f})")
        try:
            from qlworks.mining import stage_events as _SE

            _SE.record_event(
                factor_name, "admission", "pass",
                reason_text=f"三关全过（tier={tier}，direction={entry['direction']}）",
                metrics={
                    "tier": tier, "direction": entry.get("direction"),
                    "ic_mean": ic_mean, "icir_nw": icir_nw,
                    "corr_passed": result["corr_check"].get("passed"),
                    "marginal_passed": result["marginal_check"].get("passed"),
                    "direction_passed": result["direction_check"].get("passed"),
                },
                engine="factor_stats.run_admit_decision",
            )
        except Exception:  # noqa: BLE001 旁路审计不得影响入池
            pass
    else:
        # 观察池分流：相关✓ + 方向✓ + 仅边际✗ + 信号本身达 satellite/core（≥70 分）
        # → 进 watchlist 替补池（池内同方向因子衰退时可重启用），而非冷宫 rejected
        corr_ok = result['corr_check']['passed']
        dir_ok = result['direction_check']['passed']
        marg_ok = result['marginal_check']['passed']
        signal_ok = tier in ("core", "satellite")
        gate_mode = str(result["marginal_check"].get("gate_mode") or "")
        failure_class = str(result["marginal_check"].get("failure_class") or "")
        is_collinear_marginal = (
            gate_mode in ("implementable_portfolio", "legacy_compatibility")
            and failure_class == "negative_marginal"
        )
        if (
            corr_ok
            and dir_ok
            and not marg_ok
            and signal_ok
            and is_collinear_marginal
        ):
            result["watch_reason"] = "信号有效但与池内共线（边际增量为负），池内同方向因子衰退时可替补"
            result["added_to_watchlist_at"] = pd.Timestamp.now().isoformat()[:19]
            _remove_from_other_pool_sections(pool, factor_name, "watchlist")
            pool.setdefault("watchlist", []).append(result)
            print(f"   [观察池] {factor_name} (tier={tier}) 信号有效但边际共线 → watchlist 替补池")
            try:
                from qlworks.mining import stage_events as _SE

                _SE.record_event(
                    factor_name, "admission", "pass",
                    reason_code="watchlist_collinear_marginal",
                    reason_text=str(result.get("watch_reason") or ""),
                    metrics={
                        "tier": tier,
                        "corr_passed": corr_ok, "direction_passed": dir_ok,
                        "marginal_passed": marg_ok, "failure_class": failure_class,
                        "ic_mean": ic_mean, "icir_nw": icir_nw,
                    },
                    engine="factor_stats.run_admit_decision",
                )
            except Exception:  # noqa: BLE001
                pass
        else:
            if not marg_ok:
                result["marginal_audit"] = {
                    "watchlist_eligible": False,
                    "failure_class": failure_class or "unclassified",
                    "gate_mode": gate_mode or "unknown",
                    "detail": str(result["marginal_check"].get("detail") or ""),
                }
            _remove_from_other_pool_sections(pool, factor_name, "rejected")
            pool["rejected"].append(result)
            print(f"   [拒绝] {factor_name} 原因: {'; '.join(result['reasons'])}")
            try:
                from qlworks.mining import stage_events as _SE

                _SE.record_event(
                    factor_name, "admission", "fail",
                    reason_code=(
                        "corr_fail" if not corr_ok else
                        "marginal_fail" if not marg_ok else
                        "direction_fail" if not dir_ok else "other"
                    ),
                    reason_text="; ".join(str(x) for x in result["reasons"]),
                    metrics={
                        "tier": tier,
                        "corr_passed": corr_ok, "marginal_passed": marg_ok,
                        "direction_passed": dir_ok, "failure_class": failure_class,
                        "gate_mode": gate_mode,
                        "ic_mean": ic_mean, "icir_nw": icir_nw,
                        "max_correlation_existing": (result.get("corr_check") or {}).get(
                            "max_correlation_existing"
                        ),
                    },
                    engine="factor_stats.run_admit_decision",
                )
            except Exception:  # noqa: BLE001
                pass
    # [类别归组排序] 候选池按类别分组，同类别内按因子有效性 |ICIR_NW| 降序，
    # 便于下游（train_tree-doubao.py）按类别读取并施加类别配额约束。
    pool["factors"].sort(
        key=lambda e: (str(e.get("category", "")),
                       -abs(float(e.get("latest_icir", 0) or 0))))
    pool["_meta"]["updated_at"] = pd.Timestamp.now().isoformat()[:19]
    bump_set_version(pool)
    # [口径修正] rejected 按确定性主失败原因互斥分区（corr > marginal > direction > other）：
    # 多关同败只计入首个失败项，skipped/无检查记录归入 other，保证四项之和 == rejected_total。
    from .candidate_pool import rejected_stats_breakdown

    pool["stats"] = {
        "total_candidates": len(pool["factors"]) + len(pool["rejected"]) + len(pool.get("watchlist", [])),
        "admitted": len(pool["factors"]),
        **rejected_stats_breakdown(pool["rejected"]),
        "watchlisted": len(pool.get("watchlist", [])),
    }
    if catalog_run_id:
        save_candidate_pool(pool, pool_path, run_id=catalog_run_id)
    else:
        save_candidate_pool(pool, pool_path)
    return result["admitted"]
