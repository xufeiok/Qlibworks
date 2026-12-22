"""
分层回测分析：分组收益率、单调性检验、多空组合。
"""

import numpy as np
import pandas as pd
from typing import Optional

from qlworks.pipeline_config import TransactionCostModel

# ── 默认参数（可统一修改） ──
_N_GROUPS: int = 10          # 分层回测组数
_QR_WINDOW: int = 5          # 分层收益计算窗口
_QR_MIN_OBS: int = 20        # 每组最小观测数


def safe_quantile_assign(series, n=5):
    """用 rank 分位数替代 pd.qcut，避免重复边界报错。"""
    ranks = series.rank(method="first")
    result = np.floor((ranks - 1) / len(series) * n).clip(0, n - 1).astype(int)
    return result


# ──────────── Q1 vs Q10 差异显著性检验 ────────────

def calc_q1_q10_significance(q_df: pd.DataFrame, label_col: str = "mean") -> dict:
    """检验 Q1（最低组）与 Q10（最高组）的收益率差异是否显著。

    使用两种方法：
      1. Welch's t-test：两组均值差异的 t 检验（不假设方差齐性）
      2. Mann-Whitney U 检验：非参数秩和检验（不假设正态分布）

    如果两者都显著（p < 0.05），说明因子的分层能力是统计显著的，
    不是随机噪声。

    Args:
        q_df: 分层回测结果（含 datetime, quantile, mean）
        label_col: 收益列名（默认 mean）

    Returns:
        dict: t_stat, t_pvalue, mw_stat, mw_pvalue,
              q1_mean, q10_mean, diff_mean,
              t_significant, mw_significant
    """
    from scipy import stats

    if q_df.empty or "quantile" not in q_df.columns:
        return {"note": "数据为空", "t_significant": False, "mw_significant": False}

    q_min = int(q_df["quantile"].min())
    q_max = int(q_df["quantile"].max())

    q1 = q_df[q_df["quantile"] == q_min][label_col].dropna().values
    q10 = q_df[q_df["quantile"] == q_max][label_col].dropna().values

    if len(q1) < 5 or len(q10) < 5:
        return {"note": "样本不足", "t_significant": False, "mw_significant": False,
                "q1_n": len(q1), "q10_n": len(q10)}

    # Welch's t-test
    t_stat, t_pvalue = stats.ttest_ind(q1, q10, equal_var=False)

    # Mann-Whitney U
    mw_stat, mw_pvalue = stats.mannwhitneyu(q1, q10, alternative="two-sided")

    return {
        "q1_mean": round(float(np.mean(q1)), 6),
        "q10_mean": round(float(np.mean(q10)), 6),
        "diff_mean": round(float(np.mean(q1) - np.mean(q10)), 6),
        "q1_std": round(float(np.std(q1, ddof=1)), 6),
        "q10_std": round(float(np.std(q10, ddof=1)), 6),
        "t_stat": round(float(t_stat), 4),
        "t_pvalue": round(float(t_pvalue), 6),
        "t_significant": bool(t_pvalue < 0.05),
        "mw_stat": round(float(mw_stat), 4),
        "mw_pvalue": round(float(mw_pvalue), 6),
        "mw_significant": bool(mw_pvalue < 0.05),
        "q1_n": int(len(q1)),
        "q10_n": int(len(q10)),
    }


def quantile_returns(
    df: pd.DataFrame,
    factor_col: str,
    label_col: str,
    quantiles: int = _N_GROUPS,
    group_col: Optional[str] = None,
    need_instruments: bool = True,
) -> pd.DataFrame:
    """每日分层收益率（使用 rank 分位数，更稳定）。

    返回 DataFrame with columns: datetime, quantile, mean, count, instruments

    Args:
        need_instruments: 是否收集每层成分股列表（仅主评测换手率需要；场景测试传 False 可显著加速）
    """
    if not group_col or group_col not in df.columns:
        required = {"datetime", factor_col, label_col}
        if not required.issubset(df.columns) or df.empty:
            return pd.DataFrame(columns=["datetime", "quantile", "mean", "count"])

        dates = df["datetime"].to_numpy()
        factors = df[factor_col].to_numpy(dtype=float)
        labels = df[label_col].to_numpy(dtype=float)
        labels = np.where(np.isfinite(labels), labels, np.nan)
        instruments = (
            df["instrument"].to_numpy() if "instrument" in df.columns
            else np.full(len(df), None, dtype=object)
        )
        dt_codes, _ = pd.factorize(df["datetime"], sort=True)
        order = np.argsort(dt_codes, kind="stable")
        sorted_codes = dt_codes[order]
        bounds = np.r_[
            0,
            np.flatnonzero(sorted_codes[1:] != sorted_codes[:-1]) + 1,
            len(sorted_codes),
        ]
        rows = []
        q_count = int(quantiles)
        for left, right in zip(bounds[:-1], bounds[1:]):
            pos = order[left:right]
            f = factors[pos]
            l = labels[pos]
            valid = ~np.isnan(f) & ~np.isnan(l)
            if int(valid.sum()) < q_count * 2:
                continue
            vpos = pos[valid]
            fv = f[valid]
            lv = l[valid]
            rank_order = np.argsort(fv, kind="stable")
            q_sorted = np.floor(
                np.arange(len(fv), dtype=float) * q_count / len(fv)
            ).astype(np.int64)
            q_sorted = np.clip(q_sorted, 0, q_count - 1)
            q_valid = np.empty(len(fv), dtype=np.int64)
            q_valid[rank_order] = q_sorted
            dt_value = dates[pos[0]]
            for q_idx in range(q_count):
                members = np.flatnonzero(q_valid == q_idx)
                if not len(members):
                    continue
                row_pos = vpos[members]
                rows.append({
                    "quantile": q_idx,
                    "mean": float(lv[members].mean()),
                    "count": int(len(members)),
                    "datetime": dt_value,
                    "instruments": (
                        instruments[row_pos].tolist() if need_instruments else None
                    ),
                })
        if not rows:
            return pd.DataFrame(columns=["datetime", "quantile", "mean", "count"])
        return pd.DataFrame(rows)[
            ["quantile", "mean", "count", "datetime", "instruments"]
        ]

    rows = []
    for dt, grp in df.groupby("datetime"):
        f = grp[factor_col]
        l = grp[label_col]
        # 过滤 inf/-inf
        l = l.replace([np.inf, -np.inf], np.nan)
        valid = f.notna() & l.notna()
        if valid.sum() < quantiles * 2:
            continue

        instrument_list = grp.get("instrument", pd.Series(index=grp.index))
        try:
            if group_col and group_col in grp.columns:
                q = grp.groupby(group_col)[factor_col].transform(
                    lambda x: safe_quantile_assign(x, quantiles)
                )
            else:
                q = pd.Series(index=grp.index, dtype="Int64")
                q[valid] = safe_quantile_assign(f[valid], quantiles)

            result = pd.DataFrame({
                "quantile": q,
                "return": l,
                "instrument": instrument_list,
            })
            stats = result.groupby("quantile")["return"].agg(["mean", "count"]).reset_index()
            stats["datetime"] = dt
            # 记录每层的成分股列表用于精确换手率
            if need_instruments:
                stats["instruments"] = result.groupby("quantile")["instrument"].apply(list).values
            else:
                stats["instruments"] = None
            rows.append(stats)
        except Exception:
            continue

    if not rows:
        return pd.DataFrame(columns=["datetime", "quantile", "mean", "count"])
    return pd.concat(rows, ignore_index=True)


def calc_monotonicity_score(q_df: pd.DataFrame) -> float:
    """分层单调性得分 [-1, 1]（符号方向口径）。

    逐日统计分组收益 diff 的正负占比：正序/逆序天数差 ÷ 总天数。
    仅反映方向一致性，不区分收益差值大小，故另由
    ``calc_monotonicity_rank`` 提供 Spearman 秩相关口径。

    q_df 包含 datetime / quantile / mean / count 四列（扁平格式）。
    """
    scores = []
    for dt, grp in q_df.groupby("datetime"):
        # 按 quantile 排序
        means = grp.sort_values("quantile")["mean"].values
        if len(means) < 2:
            continue
        diffs = np.diff(means)
        n_pos = (diffs > 0).sum()
        n_neg = (diffs < 0).sum()
        total = n_pos + n_neg
        if total > 0:
            scores.append((n_pos - n_neg) / total)
    return float(np.mean(scores)) if scores else 0.0


def calc_monotonicity_rank(q_df: pd.DataFrame) -> float:
    """分层单调性 Spearman 秩相关 [-1, 1]（收益量级口径）。

    先按 quantile 聚合全样本平均收益，再计算分组序号与组均收益的
    Spearman 秩相关系数：±1 表示严格单调，0 表示无排序规律。
    相比符号占比口径，该指标对组间收益差值大小敏感，能识别
    "符号大体顺、但中段差值混乱" 的弱分层。

    Returns:
        [-1, 1] 的秩相关系数；样本不足返回 0.0。
    """
    if q_df is None or q_df.empty or "quantile" not in q_df.columns:
        return 0.0
    group_means = q_df.groupby("quantile")["mean"].mean().sort_index()
    if len(group_means) < 3:
        return 0.0
    try:
        from scipy.stats import spearmanr
        rho, _ = spearmanr(group_means.index.values, group_means.values)
        return round(float(rho), 4) if rho is not None and not np.isnan(rho) else 0.0
    except Exception:
        return 0.0


def _instrument_set(value) -> Optional[set]:
    """把分层结果里的成分股列表归一化为集合；缺失时返回 None。"""
    if isinstance(value, (list, tuple, set, np.ndarray)):
        out = {
            str(item).strip().lower()
            for item in value
            if item is not None and not pd.isna(item) and str(item).strip()
        }
        return out or None
    return None


def _one_way_turnover(current: set, previous: set) -> float:
    """计算单腿等权组合的单边换手：新进成分数 / 当前成分数。"""
    if not current:
        return 0.0
    return float(len(current - previous)) / float(len(current))


def _long_short_turnover(
    prev_long: Optional[set],
    prev_short: Optional[set],
    long_set: Optional[set],
    short_set: Optional[set],
) -> float:
    """计算多空两腿平均单边换手；成分缺失时按满换手保守计费。"""
    if (
        prev_long is None or prev_short is None
        or long_set is None or short_set is None
    ):
        return 1.0
    return 0.5 * (
        _one_way_turnover(long_set, prev_long)
        + _one_way_turnover(short_set, prev_short)
    )


def long_short_returns(
    q_df: pd.DataFrame,
    long_quantile: int = _N_GROUPS - 1,
    short_quantile: int = 0,
    cost: float = 0.0,
    cost_model: Optional[TransactionCostModel] = None,
) -> pd.DataFrame:
    """多空组合每期收益。

    入参:
        q_df: 分层收益，含 datetime/quantile/mean，成本模型路径还需 instruments。
        long_quantile/short_quantile: 多头与空头分位组。
        cost: 兼容旧调用方的固定单腿往返成本；未传 cost_model 时按 2*cost 每期扣费。
        cost_model: 统一成本模型；传入时按实际成分变化计算两腿换手。
    出参:
        DataFrame(index=datetime)；旧路径含 ls_return，统一模型路径另含 turnover/cost。
    边界:
        首期建仓与成分缺失按满换手 1.0 保守计费；空输入返回空 DataFrame。
    异常:
        输入缺少必要列时由 pandas 抛出，不静默跳过错误口径。
    注意:
        成本模型路径的扣费公式由 TransactionCostModel.long_short_cost_rate 单源定义。
    """
    records = []
    prev_long: Optional[set] = None
    prev_short: Optional[set] = None
    for dt, grp in q_df.groupby("datetime", sort=True):
        long_row = grp[grp["quantile"] == long_quantile]
        short_row = grp[grp["quantile"] == short_quantile]
        if long_row.empty or short_row.empty:
            continue
        ls_ret = float(long_row["mean"].iloc[0]) - float(short_row["mean"].iloc[0])
        if cost_model is None:
            # 兼容旧调用：cost 视为单腿完整往返成本，两腿合计扣 2*cost。
            records.append({"datetime": dt, "ls_return": ls_ret - 2.0 * cost})
            continue

        long_set = (
            _instrument_set(long_row["instruments"].iloc[0])
            if "instruments" in long_row.columns else None
        )
        short_set = (
            _instrument_set(short_row["instruments"].iloc[0])
            if "instruments" in short_row.columns else None
        )
        turnover = _long_short_turnover(prev_long, prev_short, long_set, short_set)
        if long_set is None or short_set is None:
            prev_long = prev_short = None
        else:
            prev_long, prev_short = long_set, short_set
        cost_rate = cost_model.long_short_cost_rate(turnover)
        records.append({
            "datetime": dt,
            "ls_return": ls_ret - cost_rate,
            "turnover": turnover,
            "cost": cost_rate,
        })

    return pd.DataFrame(records).set_index("datetime") if records else pd.DataFrame()


def calc_ls_stats(ls_df: pd.DataFrame, annual_factor: float = 252.0, label_horizon: int = 5) -> dict:
    """计算多空组合统计量。

    Args:
        ls_df: 多空收益数据，含 ls_return 列
        annual_factor: 年化因子（日度=252）
        label_horizon: 标签收益率对应的持有期（交易日），
                       如 5 日标签 label_horizon=5，则年化时除以 5，累积用日频等效

    Returns:
        含 annual_return, annual_vol, sharpe, max_drawdown, cumulative 的字典
    """
    if ls_df.empty or len(ls_df) < 5:
        return {"annual_return": 0.0, "annual_vol": 0.0, "sharpe": 0.0, "max_drawdown": 0.0, "cumulative": pd.Series()}

    returns = ls_df["ls_return"].dropna()
    if len(returns) < 5:
        return {"annual_return": 0.0, "annual_vol": 0.0, "sharpe": 0.0, "max_drawdown": 0.0, "cumulative": pd.Series()}

    # 将多期标签收益率转为日频等效后再年化
    # 如 5日标签: 日频等效 = 标签值 / 5
    daily_equiv = returns / label_horizon if label_horizon > 1 else returns
    ann_ret = float(daily_equiv.mean()) * annual_factor
    # 波动年化：直接对日频等效收益序列取标准差，不再对原始标签方差除以 horizon。
    # 重叠标签的方差含自相关结构，简单除以 horizon 会系统性低估波动、抬高夏普。
    ann_vol = float(daily_equiv.std()) * np.sqrt(annual_factor)
    sharpe = ann_ret / ann_vol if ann_vol > 1e-12 else 0.0

    # 累积用日频等效收益，避免多期标签的复利爆炸
    cum = (1 + daily_equiv).cumprod()
    running_max = cum.cummax()
    dd = (cum - running_max) / running_max.where(running_max > 0, np.nan)
    mdd = float(np.nanmin(dd)) if not dd.isna().all() else 0.0

    return {
        "annual_return": round(np.nan_to_num(ann_ret * 100, nan=0.0, neginf=0.0, posinf=0.0), 2),
        "annual_vol": round(np.nan_to_num(ann_vol * 100, nan=0.0, neginf=0.0, posinf=0.0), 2),
        "sharpe": round(np.nan_to_num(sharpe, nan=0.0, neginf=0.0, posinf=0.0), 4),
        "max_drawdown": round(np.nan_to_num(mdd * 100, nan=0.0, neginf=0.0, posinf=0.0), 2),
        "cumulative": cum,
    }


def calc_group_avg_returns(q_df: pd.DataFrame) -> pd.Series:
    """各分组的平均收益率序列。

    q_df 包含 datetime / quantile / mean / count 四列（扁平格式）。
    """
    return q_df.groupby("quantile")["mean"].mean()


def calc_holding_period_returns(
    df: pd.DataFrame,
    factor_col: str,
    label_col: str,
    quantiles: int = 5,
    horizons: list = None,
    cost_bps: float = 0.0,
    cost_model: Optional[TransactionCostModel] = None,
) -> pd.DataFrame:
    """多期持有收益分析：在不同调仓频率下因子的分层收益。

    标签已是多日 forward return（如 Ref($close,-5)/Ref($open,-1)-1），
    对 horizon > 1 时将相同标签值重复应用到后续每日截面。
    该分析显示如果按不同周期调仓，因子的分层效果如何。

    Args:
        df: DataFrame, 含 datetime, instrument, factor_col, label_col
        factor_col: 因子列名
        label_col: 标签列名
        quantiles: 分组数
        horizons: 调仓周期列表（单位：交易日）
        cost_model: 统一成本模型；传入时按各调仓期实际换手扣费。

    Returns:
        DataFrame: [horizon, q0_mean, qN_mean, ls_return, monotonicity, n_days]；
        统一模型路径额外含 [turnover, cost_rate]。
    """
    if horizons is None:
        horizons = [1, 5, 10, 20]

    results = []
    for h in horizons:
        if h <= 1:
            # 每日调仓：直接用每日截面
            q_df = quantile_returns(df, factor_col, label_col, quantiles)
        else:
            # 每 h 日调仓：只在调仓日计算截面收益
            df_h = df.sort_values(["datetime", "instrument"]).copy()
            dates = sorted(df_h["datetime"].unique())
            rebalance_dates = set(dates[::h])  # 每 h 天选一个调仓日
            df_h = df_h[df_h["datetime"].isin(rebalance_dates)]
            q_df = quantile_returns(df_h, factor_col, label_col, quantiles) if not df_h.empty else pd.DataFrame()

        if q_df.empty:
            continue
        q_means = calc_group_avg_returns(q_df)
        mono = calc_monotonicity_score(q_df) if not q_df.empty else 0
        if cost_model is not None:
            ls_df = long_short_returns(
                q_df, quantiles - 1, 0, cost_model=cost_model
            )
            ls_ret = (
                float(ls_df["ls_return"].mean())
                if not ls_df.empty and "ls_return" in ls_df.columns else 0.0
            )
            turnover = (
                float(ls_df["turnover"].mean())
                if not ls_df.empty and "turnover" in ls_df.columns else float("nan")
            )
            cost_rate = (
                float(ls_df["cost"].mean())
                if not ls_df.empty and "cost" in ls_df.columns else float("nan")
            )
        else:
            ls_ret = (
                q_means.get(quantiles - 1, 0) - q_means.get(0, 0)
                if len(q_means) >= 2 else 0
            )
            ls_ret -= 2.0 * cost_bps / 10000.0
            turnover = float("nan")
            cost_rate = float("nan")

        row = {
            "horizon": h,
            "q0_mean": q_means.get(0, 0),
            f"q{quantiles - 1}_mean": q_means.get(quantiles - 1, 0),
            "ls_return": ls_ret,
            "monotonicity": mono,
            "n_days": q_df["datetime"].nunique() if not q_df.empty else 0,
        }
        if cost_model is not None:
            row["turnover"] = turnover
            row["cost_rate"] = cost_rate
        results.append(row)

    return pd.DataFrame(results) if results else pd.DataFrame()

def calc_group_cumulative_returns(q_df: pd.DataFrame, label_horizon: int = 5) -> pd.DataFrame:
    """计算每个分位组的累计净值曲线（分层净值曲线）。

    q_df 包含 datetime / quantile / mean 三列（扁平格式）。
    返回 DataFrame: index=datetime, columns=[G1, G2, ..., GN],
    每个单元格为当日为止的累计净值。

    这是「分层净值曲线」的数据基础，用于直观观察：
      - 分层是否长期分化（G10 >> G1）
      - 是否阶段性失效（某时间段所有组混在一起）

    Args:
        label_horizon: 标签收益率对应的持有期（交易日）。mean 列是多期
                       forward return（如 5 日标签），必须转为日频等效
                       （mean / label_horizon）再 cumprod，否则 5 日收益
                       按日复利会把净值虚高到离谱（曾出现 G10 上万倍）。
                       与 calc_ls_stats 的 daily_equiv 处理保持一致。
    """
    if q_df.empty:
        return pd.DataFrame()

    # 透视：每行=日期，每列=分组
    piv = q_df.pivot_table(index="datetime", columns="quantile", values="mean", aggfunc="mean")
    piv = piv.sort_index()

    # 将多期标签收益转为日频等效（与 calc_ls_stats 保持一致），
    # 避免多期标签按日复利导致的净值虚高。
    daily_equiv = piv / label_horizon if label_horizon > 1 else piv
    # 若某天某分组无成分股（mean=NaN），视同当日收益为 0，不中断累计净值。
    # 注：极端 label=-1（-100%）转日频等效后为 -1/label_horizon，
    #     (1+该值)>0，不会再出现 cumprod 归零后永久为 0 的现象。
    daily_equiv = daily_equiv.fillna(0.0)
    cum = (1 + daily_equiv).cumprod()
    cum.columns = [f"G{int(c)+1}" for c in cum.columns]
    return cum


def calc_turnover(q_df: pd.DataFrame) -> dict:
    """计算分层组合的月均换手率（精确追踪成分股ID变化）。

    换手率 = 每月组合内成分股变更比例的平均值。
    直接追踪每层每月的 instrument 集合，计算 Jaccard 距离。
    Virtu 视角：高换手 = 高交易成本吞噬收益。

    Args:
        q_df: 分层回测结果，含 datetime / quantile / mean / count / instruments

    Returns:
        {monthly_turnover_by_q: {q0: 0.3, ...},
         avg_turnover: 0.25,
         max_turnover: 0.45}
    """
    if q_df.empty or "datetime" not in q_df.columns:
        return {"monthly_turnover_by_q": {}, "avg_turnover": 0.0, "max_turnover": 0.0}

    if "instruments" not in q_df.columns:
        return {"monthly_turnover_by_q": {}, "avg_turnover": 0.0, "max_turnover": 0.0}

    df = q_df.copy()
    df["month"] = pd.to_datetime(df["datetime"]).dt.to_period("M")

    turnovers = {}
    for q, grp in df.groupby("quantile"):
        monthly = grp.groupby("month")["instruments"].apply(
            lambda x: set(sum(x, []))  # 合并当月所有成分股
        )
        if len(monthly) < 2:
            continue
        changes = []
        prev_set = monthly.iloc[0]
        for curr_set in monthly.iloc[1:]:
            if not prev_set or not curr_set:
                continue
            union = prev_set | curr_set
            intersect = prev_set & curr_set
            to = 1 - len(intersect) / len(union) if union else 0
            changes.append(to)
            prev_set = curr_set
        if changes:
            turnovers[f"q{q}"] = round(float(np.mean(changes)), 4)

    avg = float(np.mean(list(turnovers.values()))) if turnovers else 0.0
    mx = float(max(turnovers.values())) if turnovers else 0.0

    return {
        "monthly_turnover_by_q": turnovers,
        "avg_turnover": round(avg, 4),
        "max_turnover": round(mx, 4),
    }

# ── A 股交易约束过滤 ──

def _board_limit_pct(instrument: str) -> tuple:
    """按股票代码前缀返回 (涨停阈值, 跌停阈值)，兼容 sh600000 / 600000 两种格式。

    A 股涨跌幅限制：主板 ±10%（阈值取 9.5%）、创业板/科创板 ±20%（阈值 19.5%）、
    北交所 ±30%（阈值 29.5%）。ST 股 ±5% 需股票名称识别，因子面板无 name 列时
    不单独区分（兜底按板块默认值）。
    """
    code = str(instrument or "").lower()
    digits = "".join(ch for ch in code if ch.isdigit())
    head3 = digits[:3]
    # 沪主板 600/601/603/605、深主板 000/001/002/003
    if head3 in ("600", "601", "603", "605", "000", "001", "002", "003"):
        return 0.095, -0.095
    # 创业板 300/301、科创板 688
    if head3 in ("300", "301", "688"):
        return 0.195, -0.195
    # 北交所 8xx/4xx
    if digits.startswith(("8", "4")):
        return 0.295, -0.295
    # 未知前缀兜底主板
    return 0.095, -0.095


def filter_ashare_constraints(df, factor_col=None, limit_up_pct=0.095, limit_down_pct=-0.095,
                              filter_suspended=True, volume_col='volume', board_aware=True):
    import numpy as np
    result = df.copy()
    n_before = len(result)
    reasons = []
    if 'change_pct' in result.columns:
        if board_aware and isinstance(result.index, pd.MultiIndex) and 'instrument' in result.index.names:
            # 分板块：按每行 instrument 的涨跌停阈值逐行判定
            inst = result.index.get_level_values('instrument')
            board_up = inst.map(lambda c: _board_limit_pct(c)[0])
            board_down = inst.map(lambda c: _board_limit_pct(c)[1])
            limit_up_mask = result['change_pct'].values >= board_up.values
            limit_down_mask = result['change_pct'].values <= board_down.values
            limit_mask = limit_up_mask | limit_down_mask
        else:
            limit_mask = (result['change_pct'] >= limit_up_pct) | (result['change_pct'] <= limit_down_pct)
        if volume_col in result.columns:
            vol = pd.to_numeric(result[volume_col], errors='coerce').fillna(0).values
            # 一字板（涨跌停且成交量低于当日中位数）额外剔除
            limit_mask = limit_mask & (vol < np.median(vol[vol > 0]) if (vol > 0).any() else False)
        result = result.loc[~limit_mask]
        reasons.append(f'涨跌停过滤(分板块): {int(limit_mask.sum())} 行')
    if filter_suspended and volume_col in result.columns:
        vol = pd.to_numeric(result[volume_col], errors='coerce').fillna(0)
        suspended = vol == 0
        result = result[~suspended]
        reasons.append(f'停牌过滤: {suspended.sum()} 行')
    n_removed = n_before - len(result)
    if n_removed > 0 and factor_col:
        import logging
        logger = logging.getLogger(__name__)
        logger.info(f'[A 股约束] {factor_col}: 去除 {n_removed} 行（{"; ".join(reasons)}）')
    return result


def calc_capacity_analysis(df, factor_col, label_col, aum_levels=None, turnover_rate=0.5, annual_factor=252.0):
    import numpy as np
    import pandas as pd
    if aum_levels is None:
        aum_levels = [1e8, 5e8, 1e9, 5e9, 1e10]
    q_df = quantile_returns(df, factor_col, label_col)
    ls_df = long_short_returns(q_df, cost=0.0)
    ls_stats = calc_ls_stats(ls_df, annual_factor)
    base_ret = ls_stats.get('annual_return', 0)
    base_sharpe = ls_stats.get('sharpe', 0)
    if 'amount' in df.columns:
        avg_daily_volume = pd.to_numeric(df['amount'], errors='coerce').median()
    else:
        avg_daily_volume = 1e8
    rows = []
    for aum in aum_levels:
        daily_turnover = aum * turnover_rate
        participation_rate = daily_turnover / avg_daily_volume if avg_daily_volume > 0 else 0
        participation_rate = min(participation_rate, 1.0)
        impact_cost = np.sqrt(participation_rate) * 0.001
        annual_impact = impact_cost * annual_factor * turnover_rate
        adj_return = base_ret - annual_impact
        capacity_ratio = adj_return / base_ret if abs(base_ret) > 1e-8 else 0
        rows.append({
            'aum': aum,
            'aum_label': f'{aum/1e8:.0f}亿',
            'annual_return': round(adj_return, 4),
            'sharpe': round(base_sharpe * max(0, capacity_ratio), 4),
            'capacity_ratio': round(capacity_ratio, 4),
            'participation_rate': round(participation_rate, 4),
            'impact_cost_bps': round(impact_cost * 10000, 1),
        })
    return pd.DataFrame(rows)
