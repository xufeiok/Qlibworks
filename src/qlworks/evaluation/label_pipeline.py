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
- 默认兼容模式在暴露度缺失或截面有效样本不足时退化为截面去均值；深评与
  准入链路通过 ``strict_exposures=True`` 禁止退化，缺失时显式失败。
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


def _encode_industry(values) -> tuple[Optional[np.ndarray], int]:
    """把行业标签编码为整数数组；缺失值编码为 -1。"""
    if values is None:
        return None, 0
    arr = np.asarray(values, dtype=object)
    mask = pd.notna(arr)
    codes = np.full(len(arr), -1, dtype=np.int64)
    if not mask.any():
        return codes, 0
    labels = arr[mask].astype(str)
    cats, inverse = np.unique(labels, return_inverse=True)
    codes[mask] = inverse
    return codes, int(len(cats))


def _ridge_residual_valid(
    y: np.ndarray,
    industry_codes: Optional[np.ndarray],
    n_codes: int,
    mc_log: Optional[np.ndarray],
) -> np.ndarray:
    """对单个有效截面做中心化 Ridge 残差计算。"""
    m = len(y)
    parts: list[np.ndarray] = []
    if mc_log is not None:
        parts.append(mc_log.reshape(-1, 1))
    if industry_codes is not None:
        dummies = np.zeros((m, max(int(n_codes), 1)), dtype=float)
        dummies[np.arange(m), industry_codes] = 1.0
        parts.append(dummies)
    if not parts:
        return y - y.mean()
    x = np.hstack(parts).astype(float, copy=False)
    y_mean = float(y.mean())
    x_mean = x.mean(axis=0)
    xc = x - x_mean
    yc = y - y_mean
    gram = xc.T @ xc
    gram.flat[:: gram.shape[0] + 1] += _RIDGE_ALPHA
    rhs = xc.T @ yc
    try:
        coef = np.linalg.solve(gram, rhs)
    except np.linalg.LinAlgError:
        coef = np.linalg.lstsq(gram, rhs, rcond=None)[0]
    return yc - xc @ coef


def _neutralize_arrays(
    y: np.ndarray,
    industry_codes: Optional[np.ndarray],
    n_codes: int,
    mc_log: Optional[np.ndarray],
    group_codes: Optional[np.ndarray],
    strict: bool,
) -> np.ndarray:
    """按截面分组执行 Ridge 中性化，避免逐日构造 Pandas dummy / sklearn 对象。"""
    y = np.asarray(y, dtype=float)
    n = len(y)
    out = np.full(n, np.nan, dtype=float)
    if n == 0:
        return out
    base_valid = ~np.isnan(y)
    if industry_codes is not None:
        base_valid &= industry_codes >= 0
    if mc_log is not None:
        base_valid &= ~np.isnan(mc_log)

    if group_codes is None:
        groups = [np.arange(n, dtype=np.int64)]
    else:
        codes = np.asarray(group_codes)
        order = np.argsort(codes, kind="stable")
        sorted_codes = codes[order]
        bounds = np.r_[
            0,
            np.flatnonzero(sorted_codes[1:] != sorted_codes[:-1]) + 1,
            n,
        ]
        groups = [order[left:right] for left, right in zip(bounds[:-1], bounds[1:])]

    has_exposures = industry_codes is not None or mc_log is not None
    for pos in groups:
        y_g = y[pos]
        valid = base_valid[pos]
        if int(valid.sum()) < _MIN_NEUTRAL_SAMPLES or not has_exposures:
            if not strict:
                finite_y = ~np.isnan(y_g)
                if finite_y.any():
                    out[pos[finite_y]] = y_g[finite_y] - y_g[finite_y].mean()
            continue
        codes_g = industry_codes[pos][valid] if industry_codes is not None else None
        mc_g = mc_log[pos][valid] if mc_log is not None else None
        out[pos[valid]] = _ridge_residual_valid(
            y_g[valid], codes_g, n_codes, mc_g
        )
    return out


def _ridge_neutralize_slice(
    y: pd.Series,
    industry: pd.Series | None,
    mc_log: pd.Series | None,
    strict: bool = False,
) -> pd.Series:
    """单截面 Ridge 中性化：返回剥离行业 + 对数市值后的残差标签。"""
    codes, n_codes = _encode_industry(industry) if industry is not None else (None, 0)
    mc_arr = mc_log.to_numpy(dtype=float) if mc_log is not None else None
    vals = _neutralize_arrays(
        y.to_numpy(dtype=float), codes, n_codes, mc_arr, None, strict
    )
    return pd.Series(vals, index=y.index, dtype=float)


def neutralize_label_cross_sectional(
    df: pd.DataFrame,
    label_col: str,
    industry_col: str = "sw_l1",
    mc_col: str = "circ_mv",
    strict_exposures: bool = False,
) -> pd.Series:
    """按交易日截面，对标签做行业 + 市值中性化。

    Args:
        df: 扁平 DataFrame，须含 ``datetime`` 列、``label_col``，
            可选 ``industry_col`` / ``mc_col`` 暴露列。
        label_col: 标签列名。
        industry_col: 行业暴露列名。
        mc_col: 流通市值列名（函数内部取对数）。
        strict_exposures: True 时要求行业与市值暴露存在，否则抛异常。

    Returns:
        中性化残差标签 Series，索引与 df 一致；暴露列缺失时退化为按日去均值。
    """
    label = df[label_col]
    industry = df[industry_col] if industry_col in df.columns else None
    mc = df[mc_col] if mc_col in df.columns else None
    if strict_exposures:
        if industry is None or not industry.notna().any():
            raise ValueError("行业暴露 sw_l1 缺失")
        if mc is None or not mc.notna().any():
            raise ValueError("市值暴露 circ_mv 缺失")
    mc_log = _log_market_cap(mc) if mc is not None else None

    y_arr = label.to_numpy(dtype=float)
    codes, n_codes = _encode_industry(industry) if industry is not None else (None, 0)
    mc_arr = mc_log.to_numpy(dtype=float) if mc_log is not None else None
    if "datetime" not in df.columns:
        # 无时间列：整表作为单个截面处理
        vals = _neutralize_arrays(
            y_arr, codes, n_codes, mc_arr, None, strict_exposures
        )
    else:
        group_codes, _ = pd.factorize(df["datetime"], sort=False)
        vals = _neutralize_arrays(
            y_arr, codes, n_codes, mc_arr, group_codes, strict_exposures
        )
    return pd.Series(vals, index=df.index, dtype=float)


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
    strict_exposures: bool = False,
) -> pd.Series:
    """DK_L 标签管线：中性化（+ 可选分位化）。

    Args:
        df: 扁平 DataFrame，含 ``datetime`` 列与标签/暴露列。
        label_col: 原始收益标签列名。
        industry_col / mc_col: 风格暴露列名。
        quantile_norm: 是否在中性化后再做截面分位化；研究端 IC 默认 False，
            训练拟合场景可置 True。
        strict_exposures: True 时暴露缺失直接失败，用于深评/准入可信度链路。

    Returns:
        处理后的标签 Series，索引与 df 一致。
    """
    neu = neutralize_label_cross_sectional(
        df, label_col, industry_col, mc_col,
        strict_exposures=strict_exposures,
    )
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
    strict_exposures: bool = False,
) -> pd.Series:
    """Series 截面行业 + 市值中性化（核心实现，扁平 df 版本亦复用此口径）。

    Args:
        label: 标签 Series，可为 MultiIndex (instrument, datetime)。
        industry / mc: 与 label 对齐的行业、流通市值 Series；可为 None。
        strict_exposures: True 时暴露缺失返回空结果。

    Returns:
        中性化残差 Series，索引与输入一致。
    """
    if strict_exposures:
        if industry is None or not industry.notna().any():
            raise ValueError("行业暴露缺失")
        if mc is None or not mc.notna().any():
            raise ValueError("市值暴露缺失")
    ind_aligned = industry.loc[label.index] if industry is not None else None
    mc_aligned = mc.loc[label.index] if mc is not None else None
    mc_log = _log_market_cap(mc_aligned) if mc_aligned is not None else None
    codes, n_codes = (
        _encode_industry(ind_aligned) if ind_aligned is not None else (None, 0)
    )
    mc_arr = mc_log.to_numpy(dtype=float) if mc_log is not None else None
    dt_level = _series_datetime_level(label)

    if dt_level is None:
        vals = _neutralize_arrays(
            label.to_numpy(dtype=float),
            codes,
            n_codes,
            mc_arr,
            None,
            strict_exposures,
        )
        return pd.Series(vals, index=label.index, dtype=float)

    group_codes, _ = pd.factorize(label.index.get_level_values(dt_level), sort=False)
    vals = _neutralize_arrays(
        label.to_numpy(dtype=float),
        codes,
        n_codes,
        mc_arr,
        group_codes,
        strict_exposures,
    )
    return pd.Series(vals, index=label.index, dtype=float)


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
    strict_exposures: bool = False,
) -> pd.Series:
    """DK_L 标签管线（Series 版）：中性化（+ 可选分位化）。

    Args:
        series: MultiIndex (instrument, datetime) 标签 Series。
        industry / mc: 对齐暴露列；为 None 且 ``fetch_exposures=True`` 时从 Qlib 拉取。
        quantile_norm: 是否中性化后再截面分位化（粗筛/训练拟合置 True）。
        fetch_exposures: 暴露列缺失时是否自动从 Qlib 拉取行业/市值。
        strict_exposures: True 时暴露拉取失败或缺失直接抛异常。

    Returns:
        处理后的标签 Series，索引与输入一致。
    """
    if fetch_exposures and (industry is None or mc is None):
        exp_ind, exp_mc = _fetch_exposures(series)
        industry = industry if industry is not None else exp_ind
        mc = mc if mc is not None else exp_mc
    if strict_exposures and (industry is None or mc is None):
        raise RuntimeError("标签中性化暴露拉取失败")
    neu = neutralize_series(
        series, industry, mc, strict_exposures=strict_exposures
    )
    if quantile_norm:
        neu = rank_series(neu)
    return neu
