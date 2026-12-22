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
from typing import Optional

import numpy as np
from scipy.stats import norm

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
    if n_obs < 2 or not np.isfinite(sr):
        return float("nan")
    sr0 = expected_max_sharpe(n_trials, sr_std)
    denom = math.sqrt(max(1e-12, 1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr * sr))
    z = (sr - sr0) * math.sqrt(n_obs - 1) / denom
    return float(norm.cdf(z))


def pbo(ic_matrix: np.ndarray, n_blocks: int = 16) -> dict:
    """Probability of Backtest Overfitting（CSCV）。

    入参:
        ic_matrix: (T, N) 周频 IC 矩阵，行=周，列=因子；NaN 以 0 中性填补
        n_blocks:  等分块数，必须是偶数，默认 16
    出参:
        dict: pbo / n_splits / n_factors / n_obs / median_logit
    说明:
        块级聚合后组合，避免复制大矩阵：每块的 sum/sumsq/count 预先算好，
        训练集统计量 = 选中块的聚合相加，复杂度 O(C(S,S/2)×N) 而非 O(×T)。
        n_blocks 会按 T 自动下调（T < 4×n_blocks 时块太薄，统计量不稳）。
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
    # 保留足够有限的列后，再对局部缺失按中性 0 填充。
    mat = np.where(np.isfinite(mat), mat, 0.0)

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
        bsum[i] = blk.sum(axis=0)
        bsq[i] = (blk ** 2).sum(axis=0)
        bcnt[i] = blk.shape[0]

    half = s // 2
    logits = []
    for train_idx in itertools.combinations(range(s), half):
        test_idx = [i for i in range(s) if i not in train_idx]
        tr_sum, tr_sq, tr_cnt = bsum[list(train_idx)].sum(0), bsq[list(train_idx)].sum(0), bcnt[list(train_idx)].sum(0)
        te_sum, te_sq, te_cnt = bsum[test_idx].sum(0), bsq[test_idx].sum(0), bcnt[test_idx].sum(0)

        def _sr(s_, sq_, c_):
            mu = s_ / c_
            var = np.maximum(sq_ / c_ - mu ** 2, 1e-12)
            return mu / np.sqrt(var)

        sr_tr = _sr(tr_sum, tr_sq, tr_cnt)
        best = int(np.argmax(sr_tr))
        sr_te = _sr(te_sum, te_sq, te_cnt)
        # 测试集排名：1=最差，N=最好
        rank = int((sr_te <= sr_te[best]).sum())
        omega = rank / (n_valid + 1.0)
        omega = min(max(omega, 1e-6), 1 - 1e-6)
        logits.append(math.log(omega / (1 - omega)))

    logits = np.array(logits)
    return {
        "pbo": float((logits <= 0).mean()),
        "n_splits": int(len(logits)),
        "n_factors": int(mat.shape[1]),
        "n_obs": int(T),
        "median_logit": float(np.median(logits)) if len(logits) else float("nan"),
        "n_blocks": int(s),
    }
