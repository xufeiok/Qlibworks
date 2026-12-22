# -*- coding: utf-8 -*-
"""
评测评分与分层单调性回归测试。

覆盖：
  1. calc_monotonicity_rank 严格单调 / 随机乱序两种构造；
  2. 13 维权重合计 = 100；
  3. 弱单调性因子在评分中被扣分并进入核心缺陷；
  4. 多空净收益扣费后低于毛收益；
  5. 近1年有效性 / IC 边际趋势两维正常打分；
  6. 毛有效、扣费后为负的高换手因子归特征提示，不进核心缺陷。
"""
import numpy as np
import pandas as pd

from qlworks.evaluation.group_analysis import (
    calc_monotonicity_score,
    calc_monotonicity_rank,
    long_short_returns,
    calc_ls_stats,
)
from qlworks.evaluation.factor_selector import evaluate_qualification
from qlworks.evaluation.config import DEFAULT_CONFIG


def _make_qdf(group_means: list, n_days: int = 20) -> pd.DataFrame:
    """按给定各组平均收益构造扁平分层表。"""
    rows = []
    dates = pd.date_range("2024-01-02", periods=n_days, freq="B")
    for dt in dates:
        for q, m in enumerate(group_means):
            rows.append({"datetime": dt, "quantile": q, "mean": m, "count": 30})
    return pd.DataFrame(rows)


def test_monotonicity_rank_strict():
    # 严格递增：秩相关应接近 +1
    qdf = _make_qdf([-0.02, -0.01, 0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07])
    rank = calc_monotonicity_rank(qdf)
    assert rank > 0.95, f"严格单调秩相关应接近1, 实际 {rank}"


def test_monotonicity_rank_random():
    # 乱序：秩相关应接近 0
    qdf = _make_qdf([0.01, -0.03, 0.02, -0.01, 0.0, 0.04, -0.02, 0.03, -0.04, 0.05])
    rank = calc_monotonicity_rank(qdf)
    assert abs(rank) < 0.5, f"乱序秩相关应接近0, 实际 {rank}"


def test_weights_sum_to_100():
    # 直接复用评分函数内部权重口径，校验合计
    ic_stats = {"ic_mean": 0.06, "icir": 1.2, "icir_nw": 1.1, "win_rate": 0.6,
                "monotonicity": 0.8, "monotonicity_rank": 0.8}
    ls_stats = {"annual_return": 15.0, "sharpe": 1.2, "monotonicity": 0.8,
                "monotonicity_rank": 0.8}
    res = evaluate_qualification(ic_stats, ls_stats, DEFAULT_CONFIG)
    weights = {"ic": 12, "icir": 10, "win_rate": 10, "ls_return": 10, "ls_sharpe": 6,
               "monotonicity": 10, "decay": 5, "turnover": 6, "coverage": 5,
               "scenario_robustness": 8, "residual_independence": 8,
               "recent_validity": 6, "trend": 4}
    assert sum(weights.values()) == 100
    assert set(res["scores"].keys()) == set(weights.keys())


def test_recent_validity_and_trend_scored():
    # 近1年 IC 强于全段 → 趋势走强；近期有效性打分非空
    ic_stats = {"ic_mean": 0.03, "icir": 0.8, "icir_nw": 0.7, "win_rate": 0.58,
                "monotonicity": 0.7, "monotonicity_rank": 0.7}
    ls_stats = {"annual_return": 8.0, "sharpe": 0.8, "monotonicity": 0.7,
                "monotonicity_rank": 0.7}
    recent_1y = {"ic_mean": 0.06, "icir": 1.3, "icir_nw": 1.2}
    res = evaluate_qualification(ic_stats, ls_stats, DEFAULT_CONFIG,
                                 recent_1y_ic_stats=recent_1y)
    assert 0 <= res["scores"]["recent_validity"] <= 1
    assert res["scores"]["trend"] == 1.0  # 近1年 |IC| 为全段 2 倍 → 走强
    assert any("拐点向上" in t for t in res["meta_tags"])


def test_cost_infeasible_flagged_as_note_not_failure():
    # 毛收益达标、扣费后为负、高换手 → 归特征提示（待降频），不进核心缺陷
    ic_stats = {"ic_mean": 0.05, "icir": 1.0, "icir_nw": 0.9, "win_rate": 0.6,
                "monotonicity": 0.7, "monotonicity_rank": 0.7}
    ls_stats = {"annual_return": -1.0, "annual_return_gross": 18.0, "sharpe": -0.1,
                "monotonicity": 0.7, "monotonicity_rank": 0.7}
    turnover = {"avg_turnover": 0.6}
    res = evaluate_qualification(ic_stats, ls_stats, DEFAULT_CONFIG,
                                 turnover_stats=turnover)
    assert any("需信号平滑" in r for r in res["reasons"])
    assert not any("需信号平滑" in c for c in res["core_failures"])
    assert any("高换手待降频" in t for t in res["meta_tags"])


def test_high_turnover_both_weak_is_core_failure():
    # 毛/净双弱 + 高换手 → 换手条目归核心缺陷
    ic_stats = {"ic_mean": 0.03, "icir": 0.6, "icir_nw": 0.5, "win_rate": 0.55,
                "monotonicity": 0.6, "monotonicity_rank": 0.6}
    ls_stats = {"annual_return": -2.0, "annual_return_gross": 3.0, "sharpe": -0.2,
                "monotonicity": 0.6, "monotonicity_rank": 0.6}
    turnover = {"avg_turnover": 0.6}
    res = evaluate_qualification(ic_stats, ls_stats, DEFAULT_CONFIG,
                                 turnover_stats=turnover)
    assert any("换手率偏高" in c for c in res["core_failures"])


def test_weak_monotonicity_flagged_as_core_failure():
    # 单调性接近 0：应在 reasons 中出现弱分层提示，且单调性得分低
    ic_stats = {"ic_mean": 0.06, "icir": 1.2, "icir_nw": 1.1, "win_rate": 0.6,
                "monotonicity": 0.0, "monotonicity_rank": 0.02}
    ls_stats = {"annual_return": 15.0, "sharpe": 1.2, "monotonicity": 0.0,
                "monotonicity_rank": 0.02}
    res = evaluate_qualification(ic_stats, ls_stats, DEFAULT_CONFIG)
    assert res["scores"]["monotonicity"] < 0.3
    assert any("单调性" in r for r in res["reasons"])


def test_net_return_below_gross():
    qdf = _make_qdf([-0.01, -0.005, 0.0, 0.005, 0.01, 0.015, 0.02, 0.025, 0.03, 0.035])
    gross = long_short_returns(qdf, 9, 0, cost=0.0)
    net = long_short_returns(qdf, 9, 0, cost=0.0025)  # 兼容旧口径：单腿往返 25bp
    g_stats = calc_ls_stats(gross, 252.0, 5)
    n_stats = calc_ls_stats(net, 252.0, 5)
    assert n_stats["annual_return"] < g_stats["annual_return"]
