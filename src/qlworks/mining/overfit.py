"""过拟合防线：DSR（Deflated Sharpe Ratio）与 PBO（CSCV）。

为什么需要
----------
现在只有 Bonferroni 一个单点防线（t_crit=3.29），它回答"这条因子的 IC 是否显著"，
不回答两个更关键的问题：

1. DSR：在**试了 N 条**的前提下，这条因子的 Sharpe 还有多少概率是真信号？
   Bonferroni 只是把门槛抬高，DSR 给的是概率化结论——"在 1 万次尝试里，
   这个 SR 有 37% 概率纯属运气"。Bailey & López de Prado (2014)。

2. PBO：**选出来的最优策略在样本外还能排第一的概率是多少？**
   CSCV（Combinatorially Symmetric Cross-Validation）把收益序列切成 S 块，
   遍历全部 C(S, S/2) 种训练/测试划分，看"训练集最优"在测试集上的排名分布。
   回答的是"我的选择过程本身有多容易被噪声骗"。

两者互补：DSR 管单条因子的显著性，PBO 管整个筛选流程的可靠性。

口径说明
--------
- DSR 的 sr 用**周频 IC 的 Sharpe**（ic_mean/ic_std），n_obs 是周数。
- SR 的方差（sr_std）来自账本里同类试次的经验分布，而不是假设为 1。
- PBO 的输入是 (T 期 × N 策略) 的周频 IC 矩阵；只用有足够周数的因子。

参考
----
Bailey, D. H., & López de Prado, M. (2014). The Deflated Sharpe Ratio.
Bailey, D. H., Borwein, J., López de Prado, M., & Zhu, Q. J. (2017). The Probability
    of Backtest Overfitting. Journal of Computational Finance.
"""
from __future__ import annotations

import itertools
import math
from typing import Any, Optional, Sequence

import numpy as np
from scipy.stats import kurtosis as _scipy_kurtosis
from scipy.stats import norm
from scipy.stats import skew as _scipy_skew

# Euler–Mascheroni 常数，DSR 的期望最大 Sharpe 公式里用到
EULER_GAMMA = 0.5772156649015329


def expected_max_sharpe(n_trials: int, sr_std: float) -> float:
    """N 次独立试次下 Sharpe 的期望最大值（DSR 的零点）。

    入参:
        n_trials: 有效独立试次数（用账本的 N_eff，不要用原始条数）
        sr_std:   各试次 Sharpe 的横截面标准差
    出参:
        期望最大 Sharpe；n_trials<=1 时返回 0
    """
    if n_trials <= 1 or not np.isfinite(sr_std) or sr_std <= 0:
        return 0.0
    q1 = norm.ppf(1.0 - 1.0 / n_trials)
    q2 = norm.ppf(1.0 - 1.0 / (n_trials * math.e))
    return float(sr_std * ((1.0 - EULER_GAMMA) * q1 + EULER_GAMMA * q2))


def deflated_sharpe(sr: float, n_trials: int, sr_std: float, n_obs: int,
                    skew: float = 0.0, kurt: float = 3.0) -> float:
    """Deflated Sharpe Ratio：扣掉多重检验后的"真 Sharpe>0"概率。

    入参:
        sr:       观测 Sharpe（周频 IC 的 mean/std）
        n_trials: 有效独立试次数
        sr_std:   各试次 Sharpe 的横截面标准差
        n_obs:    观测期数（周数）
        skew:     收益（IC）偏度，默认 0
        kurt:     峰度（非超额），默认 3
    出参:
        [0,1] 的概率；输入不足时返回 NaN
    说明:
        0.5 是"与随机最优无异"的分界线；>0.95 才算在 1 万次尝试里仍显著。
    """
    params = (sr, sr_std, skew, kurt)
    if n_trials < 1 or n_obs < 2 or not all(np.isfinite(float(v)) for v in params):
        return float("nan")
    if float(sr_std) < 0.0 or float(kurt) <= 1.0:
        return float("nan")
    sr0 = expected_max_sharpe(n_trials, sr_std)
    denom = math.sqrt(max(1e-12, 1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr * sr))
    z = (sr - sr0) * math.sqrt(n_obs - 1) / denom
    return float(norm.cdf(z))


def _invalid_dsr_result(
    *,
    reason: str,
    statistics_mode: str,
    n_obs: int = 0,
    approximation_reason: str = "",
) -> dict:
    """构造 fail-closed DSR 结果，保留失败原因供报告审计。"""
    out: dict[str, Any] = {
        "valid": False,
        "dsr": float("nan"),
        "sr_weekly": float("nan"),
        "skew": float("nan"),
        "kurt": float("nan"),
        "n_obs": int(n_obs),
        "statistics_mode": statistics_mode,
        "sharpe_transform": "weekly_raw",
        "annualized": False,
        "reason": reason,
    }
    if approximation_reason:
        out["approximation_reason"] = approximation_reason
    return out


def deflated_sharpe_from_series(
    values: Sequence[float] | Any,
    n_trials: int,
    sr_std: float,
    *,
    min_obs: int = 20,
    direction: int = 1,
    allow_approximation: bool = False,
    approximation_reason: str = "",
) -> dict:
    """从周频 IC/收益序列计算 DSR，并使用实际偏度与峰度。

    入参:
        values: 周频 IC 或收益序列；允许 pandas Series / ndarray / list。
        n_trials: 有效独立试次数。
        sr_std: 试次间 Sharpe 横截面标准差。
        min_obs: 经验矩所需最少有效周数，默认 20。
        direction: 因子使用方向（+1 正向 / -1 反向），反向时同步翻转序列和偏度。
        allow_approximation: 仅显式开启时，短样本才回退高斯近似。
        approximation_reason: 近似口径说明；未传时自动写明触发原因。
    出参:
        含 valid/dsr/skew/kurt/n_obs/statistics_mode/reason 的字典。
    边界:
        默认 fail-closed：样本不足、非有限值、零方差或非法矩均返回 valid=False，
        不静默套用 skew=0/kurt=3。只有明确 allow_approximation=True 才返回近似值。
    异常:
        不抛出；非法输入统一转为 valid=False，供调用方硬门拦截。
    注意:
        statistics_mode 必须随报告落盘，禁止把近似结果伪装成经验统计。
    """
    try:
        arr = np.asarray(values, dtype=float).reshape(-1)
    except (TypeError, ValueError):
        return _invalid_dsr_result(
            reason="invalid_series",
            statistics_mode="approximate_gaussian" if allow_approximation else "empirical",
            approximation_reason=approximation_reason,
        )

    if min_obs < 2:
        min_obs = 2
    finite = arr[np.isfinite(arr)]
    if arr.size < min_obs:
        reason = "insufficient_obs"
    elif finite.size < min_obs:
        reason = "insufficient_valid_obs"
    else:
        reason = ""

    if reason:
        if not allow_approximation:
            return _invalid_dsr_result(
                reason=reason,
                statistics_mode="empirical",
                n_obs=int(finite.size),
            )
        if finite.size < 2 or not np.isfinite(sr_std) or float(sr_std) < 0.0:
            return _invalid_dsr_result(
                reason=reason,
                statistics_mode="approximate_gaussian",
                n_obs=int(finite.size),
                approximation_reason=approximation_reason or reason,
            )
        directional = finite * (-1.0 if int(direction) < 0 else 1.0)
        std = float(np.std(directional, ddof=1))
        sr = float(np.mean(directional) / std) if std > 1e-12 else 0.0
        dsr = deflated_sharpe(
            sr, int(n_trials), float(sr_std), max(int(directional.size), 2),
            skew=0.0, kurt=3.0,
        )
        return {
            "valid": bool(np.isfinite(dsr)),
            "dsr": float(dsr),
            "sr_weekly": sr,
            "skew": 0.0,
            "kurt": 3.0,
            "n_obs": int(directional.size),
            "statistics_mode": "approximate_gaussian",
            "sharpe_transform": "weekly_raw",
            "annualized": False,
            "reason": "approximation_enabled",
            "approximation_reason": approximation_reason or reason,
        }

    directional = finite * (-1.0 if int(direction) < 0 else 1.0)
    std = float(np.std(directional, ddof=1))
    if std <= 1e-12:
        return _invalid_dsr_result(
            reason="zero_variance",
            statistics_mode="empirical",
            n_obs=int(directional.size),
        )
    sr = float(np.mean(directional) / std)
    try:
        sample_skew = float(_scipy_skew(directional, bias=False))
        sample_kurt = float(_scipy_kurtosis(directional, fisher=False, bias=False))
    except Exception:
        return _invalid_dsr_result(
            reason="invalid_moments",
            statistics_mode="empirical",
            n_obs=int(directional.size),
        )
    if (
        not np.isfinite(sample_skew)
        or not np.isfinite(sample_kurt)
        or sample_kurt <= 1.0
    ):
        return _invalid_dsr_result(
            reason="invalid_moments",
            statistics_mode="empirical",
            n_obs=int(directional.size),
        )

    dsr = deflated_sharpe(
        sr, int(n_trials), float(sr_std), int(directional.size),
        skew=sample_skew, kurt=sample_kurt,
    )
    valid = bool(np.isfinite(dsr))
    return {
        "valid": valid,
        "dsr": float(dsr),
        "sr_weekly": sr,
        "skew": sample_skew,
        "kurt": sample_kurt,
        "n_obs": int(directional.size),
        "statistics_mode": "empirical",
        "sharpe_transform": "weekly_raw",
        "annualized": False,
        "reason": "" if valid else "dsr_not_estimable",
    }


# 兼容语义化别名：周频 IC 与周频收益使用同一经验矩口径。
deflated_sharpe_from_weekly_ic = deflated_sharpe_from_series


def pbo(ic_matrix: np.ndarray, n_blocks: int = 16, demean: bool = False) -> dict:
    """Probability of Backtest Overfitting（CSCV）。

    入参:
        ic_matrix: (T, N) 周频 IC 矩阵，行=周，列=因子；NaN 以 0 中性填补
        n_blocks:  等分块数，必须是偶数，默认 16
        demean:    是否先按列去均值（默认 False，保持旧口径）
    出参:
        dict: pbo / n_splits / n_factors / n_obs / median_logit /
              n_blocks / avg_pair_corr / degenerate（可选 note）
    说明:
        块级聚合后组合，避免复制大矩阵：每块的 sum/sumsq/count 预先算好，
        训练集统计量 = 选中块的聚合相加，复杂度 O(C(S,S/2)×N) 而非 O(×T)。
        n_blocks 会按 T 自动下调（T < 4×n_blocks 时块太薄，统计量不稳）。
        边界:
          - T<8 或 N<2、有效列不足、块数不足时 pbo 返回 NaN 并附 note。
          - demean=True 时衡量的是"相对强弱是否在样本外延续"；不去均值时，
            因子间 IC 均值差异远大于抽样误差，排名几乎不反转，PBO 会系统性
            趋近 0（恒等饱和），只能说明强弱分明，不能作为过拟合证据。
        异常:
          内部 NaN 以 0 填充并单独记有限值掩码，不抛异常。
    """
    mat = np.asarray(ic_matrix, dtype=float)
    if mat.ndim != 2 or mat.shape[0] < 8 or mat.shape[1] < 2:
        return {"pbo": float("nan"), "n_splits": 0, "n_factors": 0, "n_obs": 0,
                "median_logit": float("nan"), "note": "样本不足（需 T>=8 且 N>=2）"}
    T, N = mat.shape
    finite = np.isfinite(mat)
    min_finite = min(T, max(8, int(np.ceil(T * 0.5))))
    valid_cols = np.zeros(N, dtype=bool)
    for j in range(N):
        if int(finite[:, j].sum()) < min_finite:
            continue
        col_vals = mat[finite[:, j], j]
        if float(np.std(col_vals)) > 1e-12:
            valid_cols[j] = True
    mat = mat[:, valid_cols]
    if mat.shape[1] < 2:
        return {
            "pbo": float("nan"),
            "n_splits": 0,
            "n_factors": int(mat.shape[1]),
            "n_obs": int(T),
            "median_logit": float("nan"),
            "note": "有效非退化列不足（需至少 2 条有限且非常数序列）",
        }
    # 记录有限值掩码后再对局部缺失按中性 0 填充，避免缺失周被计入块分母压低均值/方差估计。
    finite_mask = np.isfinite(mat).astype(float)
    mat = np.where(np.isfinite(mat), mat, 0.0)
    if demean:
        # 按列去均值：剔除"因子间 IC 均值高低"这一几乎恒定的成分，
        # 只留时序波动，CSCV 的样本内外排序才有被噪声反转的余地。
        col_cnt = finite_mask.sum(axis=0)
        col_mean = mat.sum(axis=0) / np.maximum(col_cnt, 1.0)
        mat = mat - col_mean

    # 块数自适应：保证每块至少 2 期
    s = int(min(n_blocks, T // 2))
    if s % 2:
        s -= 1
    if s < 4:
        return {"pbo": float("nan"), "n_splits": 0, "n_factors": int(mat.shape[1]), "n_obs": T,
                "median_logit": float("nan"), "note": f"期数过少（T={T}）"}
    edges = np.linspace(0, T, s + 1).astype(int)
    n_valid = int(mat.shape[1])
    bsum = np.zeros((s, n_valid))
    bsq = np.zeros((s, n_valid))
    bcnt = np.zeros((s, n_valid))
    for i in range(s):
        blk = mat[edges[i]:edges[i + 1]]
        msk = finite_mask[edges[i]:edges[i + 1]]
        bsum[i] = blk.sum(axis=0)
        bsq[i] = (blk ** 2).sum(axis=0)
        bcnt[i] = msk.sum(axis=0)

    half = s // 2
    logits = []
    for train_idx in itertools.combinations(range(s), half):
        test_idx = [i for i in range(s) if i not in train_idx]
        tr_sum, tr_sq, tr_cnt = bsum[list(train_idx)].sum(0), bsq[list(train_idx)].sum(0), bcnt[list(train_idx)].sum(0)
        te_sum, te_sq, te_cnt = bsum[test_idx].sum(0), bsq[test_idx].sum(0), bcnt[test_idx].sum(0)

        def _sr(s_, sq_, c_):
            safe_c = np.maximum(c_, 1.0)
            mu = s_ / safe_c
            var = np.maximum(sq_ / safe_c - mu ** 2, 1e-12)
            sr = mu / np.sqrt(var)
            return np.where(c_ >= 2.0, sr, -np.inf)

        sr_tr = _sr(tr_sum, tr_sq, tr_cnt)
        if not np.isfinite(sr_tr).any():
            continue
        best = int(np.argmax(sr_tr))
        sr_te = _sr(te_sum, te_sq, te_cnt)
        if not np.isfinite(sr_te[best]):
            continue
        # 测试集排名（平均秩处理并列，避免并列值偏向高排名）：1=最差，N=最好
        valid_te = np.isfinite(sr_te)
        n_te = int(valid_te.sum())
        lt_cnt = int((sr_te[valid_te] < sr_te[best]).sum())
        eq_cnt = int((sr_te[valid_te] == sr_te[best]).sum())
        rank = lt_cnt + 0.5 * (eq_cnt + 1.0)
        omega = rank / (n_te + 1.0)
        omega = min(max(omega, 1e-6), 1 - 1e-6)
        logits.append(math.log(omega / (1 - omega)))

    logits = np.array(logits)
    # 共线性诊断：IC 序列若高度同步，CSCV 的排序几乎不反转，PBO 会退化到 0。
    # 这类 0 不是"没有过拟合"，而是"不可辨识"，必须单独标记，避免被当成稳健性证据。
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = np.corrcoef(mat.T)
    off_diag = corr[~np.eye(corr.shape[0], dtype=bool)]
    avg_pair_corr = float(np.nanmean(np.abs(off_diag))) if off_diag.size else 0.0
    degenerate = bool(avg_pair_corr >= 0.9)
    pbo_value = float((logits <= 0).mean())
    saturated = bool(pbo_value <= 1e-12 or pbo_value >= 1.0 - 1e-12)
    out = {
        "pbo": pbo_value,
        "n_splits": int(len(logits)),
        "n_factors": int(mat.shape[1]),
        "n_obs": int(T),
        "median_logit": float(np.median(logits)) if len(logits) else float("nan"),
        "n_blocks": int(s),
        "avg_pair_corr": avg_pair_corr,
        "degenerate": degenerate,
        "saturated": saturated,
        "demeaned": bool(demean),
    }
    if degenerate:
        out["note"] = "IC 序列平均 |相关| ≥ 0.9，CSCV 排名几乎不反转，PBO 退化，不可作为过拟合证据"
    elif saturated:
        out["note"] = (
            "PBO 触边（0 或 1）：半样本期数过多，IC 均值差异远超抽样误差，"
            "排名几乎必然延续或必然反转，该设定下 PBO 无区分力"
        )
    return out
