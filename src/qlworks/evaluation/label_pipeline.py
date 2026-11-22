"""标签 DK_L 管线共用模块（粗筛 A / 深评 B / 准入 C / 训练端口径对齐）。

口径（与训练端 ``dataset.py`` 处理器管线逐位对齐）：
    原始收益标签 → 截面中性化(申万一级行业 + 对数流通市值, Ridge α=1e-5)
                 → （可选）截面分位化 rank(pct)

职责边界（机构范式：alpha 在信号里找，beta 在组合里管）：
  - 中性化后的残差标签用于 IC / ICIR / 方向一致性等**相关性与方向**指标，
    衡量因子对"剥离行业/市值 beta 后的纯 alpha 收益"的预测力，与训练端
    ``neutralize_labels=True`` 的目标口径一致；
  - 多空分层收益、夏普、回撤、换手等**金额口径**指标仍使用原始收益标签，
    不拿分位化/残差标签计算真实可交易收益；
  - 分位化仅做截面 rank 单调变换，Spearman IC 对其不变；研究端 IC 一般
    不强制分位化，保留残差量纲便于解读。

稳健性约定：
  - 中性化回归与 ``processors/neutralize.CSNeutralize`` 同一套 Ridge 实现
    （α=1e-5、行业 dummy ``drop_first=False``、市值先取对数、NaN 保留）；
  - 暴露度缺失或截面有效样本不足时，退化为截面去均值，不抛异常，保证评测
    链路不中断；退化情况由调用方按需记录告警。
"""

from __future__ import annotations

import logging
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# 中性化 Ridge 正则强度（与 CSNeutralize / preprocessor.neutralize 保持一致）
_RIDGE_ALPHA = 1e-5
# 截面中性化所需最少有效样本，不足则退化为去均值
_MIN_NEUTRAL_SAMPLES = 20


def _log_market_cap(mc: pd.Series) -> pd.Series:
    """流通市值取自然对数；非正值置 NaN。"""
    return np.log(mc.where(mc > 0))


def _ridge_neutralize_slice(
    y: pd.Series,
    industry: pd.Series | None,
    mc_log: pd.Series | None,
) -> pd.Series:
    """单截面 Ridge 中性化：返回剥离行业 + 对数市值后的残差标签。

    Args:
        y: 单截面标签 Series（索引为本截面股票）。
        industry: 同截面行业分类 Series，可为 None。
        mc_log: 同截面对数市值 Series，可为 None。

    Returns:
        残差标签 Series，索引与 y 一致；原 NaN 位置保持 NaN。
    """
    valid = y.notna()
    if industry is not None:
        valid &= industry.notna()
    if mc_log is not None:
        valid &= mc_log.notna()

    # 有效样本不足：退化为截面去均值（与 CSNeutralize 暴露缺失回退一致）
    if valid.sum() < _MIN_NEUTRAL_SAMPLES:
        return y - y.mean()

    x_parts: list[pd.DataFrame] = []
    if mc_log is not None:
        x_parts.append(mc_log[valid].rename("log_mc").to_frame())
    if industry is not None:
        dummies = pd.get_dummies(
            industry[valid].astype(str), prefix="ind", drop_first=False
        )
        x_parts.append(dummies)
    if not x_parts:
        # 无任何风格暴露可剥离：仅去均值
        return y - y.mean()

    x = pd.concat(x_parts, axis=1).fillna(0).values.astype(float)
    y_valid = y[valid].values.astype(float)

    from sklearn.linear_model import Ridge

    model = Ridge(alpha=_RIDGE_ALPHA, fit_intercept=True)
    y_filled = np.nan_to_num(y_valid, nan=0.0)
    model.fit(x, y_filled)
    resid = y_filled - model.predict(x)
    resid[np.isnan(y_valid)] = np.nan

    out = pd.Series(np.nan, index=y.index, dtype=float)
    out.loc[valid] = resid
    return out


def neutralize_label_cross_sectional(
    df: pd.DataFrame,
    label_col: str,
    industry_col: str = "sw_l1",
    mc_col: str = "circ_mv",
) -> pd.Series:
    """按交易日截面，对标签做行业 + 市值中性化。

    Args:
        df: 扁平 DataFrame，须含 ``datetime`` 列、``label_col``，
            可选 ``industry_col`` / ``mc_col`` 暴露列。
        label_col: 标签列名。
        industry_col: 行业暴露列名。
        mc_col: 流通市值列名（函数内部取对数）。

    Returns:
        中性化残差标签 Series，索引与 df 一致；暴露列缺失时退化为按日去均值。
    """
    label = df[label_col]
    industry = df[industry_col] if industry_col in df.columns else None
    mc = df[mc_col] if mc_col in df.columns else None
    mc_log = _log_market_cap(mc) if mc is not None else None

    out = pd.Series(np.nan, index=df.index, dtype=float)
    if "datetime" not in df.columns:
        # 无时间列：整表作为单个截面处理
        out.loc[:] = _ridge_neutralize_slice(label, industry, mc_log).values
        return out

    for _, grp in df.groupby("datetime", sort=False):
        idx = grp.index
        out.loc[idx] = _ridge_neutralize_slice(
            label.loc[idx],
            industry.loc[idx] if industry is not None else None,
            mc_log.loc[idx] if mc_log is not None else None,
        ).values
    return out


def quantile_rank_label(df: pd.DataFrame, label_col: str) -> pd.Series:
    """按交易日截面分位化：rank(pct=True)，NaN 保留。

    对 Spearman 秩相关为单调不变变换，仅用于需要 (0,1) 量纲的拟合场景。
    """
    label = df[label_col]
    if "datetime" not in df.columns:
        return label.rank(pct=True, method="average", na_option="keep")
    return label.groupby(df["datetime"], sort=False).rank(
        pct=True, method="average", na_option="keep"
    )


def build_dk_label(
    df: pd.DataFrame,
    label_col: str,
    industry_col: str = "sw_l1",
    mc_col: str = "circ_mv",
    quantile_norm: bool = False,
) -> pd.Series:
    """DK_L 标签管线：中性化（+ 可选分位化）。

    Args:
        df: 扁平 DataFrame，含 ``datetime`` 列与标签/暴露列。
        label_col: 原始收益标签列名。
        industry_col / mc_col: 风格暴露列名。
        quantile_norm: 是否在中性化后再做截面分位化；研究端 IC 默认 False，
            训练拟合场景可置 True。

    Returns:
        处理后的标签 Series，索引与 df 一致。
    """
    neu = neutralize_label_cross_sectional(df, label_col, industry_col, mc_col)
    if quantile_norm:
        # 分位化基于中性化残差截面排名
        neu_frame = pd.DataFrame({"_neu": neu}, index=df.index)
        if "datetime" in df.columns:
            neu_frame["datetime"] = df["datetime"].values
        neu = quantile_rank_label(neu_frame, "_neu")
    return neu


# ══════════════════════════════════════════════════════════════════════
# Series 级入口（兼容 (instrument, datetime) MultiIndex，供粗筛 A 端复用）
# ══════════════════════════════════════════════════════════════════════

def _series_datetime_level(series: pd.Series) -> str | None:
    """返回 Series 索引中的 datetime 层名；无时间索引返回 None。"""
    if isinstance(series.index, pd.MultiIndex) and "datetime" in series.index.names:
        return "datetime"
    return None


def neutralize_series(
    label: pd.Series,
    industry: Optional[pd.Series] = None,
    mc: Optional[pd.Series] = None,
) -> pd.Series:
    """Series 截面行业 + 市值中性化（核心实现，扁平 df 版本亦复用此口径）。

    Args:
        label: 标签 Series，可为 MultiIndex (instrument, datetime)。
        industry / mc: 与 label 对齐的行业、流通市值 Series；可为 None。

    Returns:
        中性化残差 Series，索引与输入一致。
    """
    mc_log = _log_market_cap(mc) if mc is not None else None
    out = pd.Series(np.nan, index=label.index, dtype=float)
    dt_level = _series_datetime_level(label)

    if dt_level is None:
        out.loc[:] = _ridge_neutralize_slice(label, industry, mc_log).values
        return out

    for _, grp in label.groupby(level=dt_level, sort=False):
        idx = grp.index
        out.loc[idx] = _ridge_neutralize_slice(
            label.loc[idx],
            industry.loc[idx] if industry is not None else None,
            mc_log.loc[idx] if mc_log is not None else None,
        ).values
    return out


def rank_series(label: pd.Series) -> pd.Series:
    """Series 截面分位化 rank(pct=True)，NaN 保留。"""
    dt_level = _series_datetime_level(label)
    if dt_level is None:
        return label.rank(pct=True, method="average", na_option="keep")
    return label.groupby(level=dt_level, sort=False).rank(
        pct=True, method="average", na_option="keep"
    )


def _fetch_exposures(label: pd.Series) -> tuple[Optional[pd.Series], Optional[pd.Series]]:
    """从 Qlib 拉取行业 + 流通市值暴露并对齐到 label 索引；失败返回 (None, None)。"""
    try:
        from qlworks.processors.neutralize import _fetch_features_direct

        insts = label.index.get_level_values("instrument").unique().tolist()
        dts = label.index.get_level_values("datetime")
        start, end = str(dts.min())[:10], str(dts.max())[:10]
        exp = _fetch_features_direct(insts, ["$sw_l1", "$circ_mv"], start, end, freq="day")
        if exp is None or exp.empty:
            return None, None
        exp.columns = ["sw_l1", "circ_mv"][:len(exp.columns)]
        if label.index.names != exp.index.names:
            exp = exp.swaplevel()
        exp = exp.reindex(label.index)
        return exp.get("sw_l1"), exp.get("circ_mv")
    except Exception as e:
        logger.warning(f"[label_pipeline] 暴露度拉取失败，退化截面去均值: {e}")
        return None, None


def apply_dk_label_series(
    series: pd.Series,
    industry: Optional[pd.Series] = None,
    mc: Optional[pd.Series] = None,
    quantile_norm: bool = True,
    fetch_exposures: bool = False,
) -> pd.Series:
    """DK_L 标签管线（Series 版）：中性化（+ 可选分位化）。

    Args:
        series: MultiIndex (instrument, datetime) 标签 Series。
        industry / mc: 对齐暴露列；为 None 且 ``fetch_exposures=True`` 时从 Qlib 拉取。
        quantile_norm: 是否中性化后再截面分位化（粗筛/训练拟合置 True）。
        fetch_exposures: 暴露列缺失时是否自动从 Qlib 拉取行业/市值。

    Returns:
        处理后的标签 Series，索引与输入一致。
    """
    if fetch_exposures and (industry is None or mc is None):
        exp_ind, exp_mc = _fetch_exposures(series)
        industry = industry if industry is not None else exp_ind
        mc = mc if mc is not None else exp_mc
    neu = neutralize_series(series, industry, mc)
    if quantile_norm:
        neu = rank_series(neu)
    return neu
