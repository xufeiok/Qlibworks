"""Walk-Forward 折数自适应护栏测试（2026-12-26）。

背景:
    隔离窗口 2020-01-01~2022-12-31（约 735 个交易日）在标准配置
    （train 18 月 / valid 12 月 / step 12 月，且保留 purge=5、embargo=10）下只能切出 1 折，
    而准入门槛要求 ≥2 折，导致 Walk-Forward 必然 fail-closed。

做法:
    plan_walk_forward_windows 在标准配置折不达标时，按 21 交易日步长收缩验证段
    （训练段按固定比例同步收缩，步长取验证段长度使验证段不重叠），
    取"能满足折数前提下验证段最长"的方案，并保留 purge/embargo。

覆盖:
    1. 长样本走默认配置，不被收缩；
    2. 3 年隔离窗口收缩后能切出 ≥2 折，且每折训练段/验证段都有效、无越界；
    3. 样本过短时 mode=insufficient 且不伪造折数（供门槛 fail-closed）；
    4. 门槛失败信息带出折数方案，便于审计定位是"样本太短"还是"因子不稳"。
"""

from __future__ import annotations

import pytest

from qlworks.evaluation.factor_stats import check_walk_forward_gate
from qlworks.evaluation.runner import plan_walk_forward_windows

# 标准配置：train 18 月 / valid 12 月 / step 12 月；purge=5、embargo=10
STD = dict(train_days=378, valid_days=252, step_days=252, purge_days=5, embargo_days=10,
           min_folds=2, min_train_days=252, min_valid_days=63)


def _plan(total_days: int, **kw):
    params = {**STD, **kw}
    return plan_walk_forward_windows(total_days=total_days, **params)


def test_long_sample_keeps_default_config() -> None:
    """5 年样本能切 3 折，不应触发收缩。"""
    windows, plan = _plan(1250)
    assert plan["mode"] == "default"
    assert plan["n_folds"] >= 2
    assert plan["valid_days"] == STD["valid_days"]
    assert len(windows) == plan["n_folds"]


def test_three_year_isolation_window_gets_two_folds() -> None:
    """735 天（2020-2022）必须能凑够 2 折，且段长不越界。"""
    windows, plan = _plan(735)
    assert plan["mode"] == "adaptive"
    assert plan["n_folds"] >= 2
    assert plan["valid_days"] >= STD["min_valid_days"]
    assert plan["train_days"] >= STD["min_train_days"]
    for start, train_end, valid_start, valid_end in windows:
        assert 0 <= start <= train_end < valid_start <= valid_end <= 734
        # purge/embargo 仍被保留
        assert valid_start - train_end == STD["embargo_days"] + STD["purge_days"] + 1


def test_short_sample_reports_insufficient() -> None:
    """单年样本切不出 2 折时不得伪造折数。"""
    windows, plan = _plan(250)
    assert plan["mode"] == "insufficient"
    assert plan["n_folds"] == len(windows) < STD["min_folds"]


def test_non_adaptive_keeps_original_behaviour() -> None:
    """关闭自适应时保持原行为（不足即不足）。"""
    windows, plan = _plan(735, adaptive=False)
    assert plan["mode"] == "insufficient"
    assert plan["n_folds"] == len(windows) == 1


def test_gate_detail_mentions_fold_plan() -> None:
    """折数不足时门槛说明要带出方案，避免把"样本太短"误读成"因子不稳"。"""
    wf = {"n_evaluated": 0, "wf_icir": 0.0, "direction_match_ratio": 0.0,
          "fold_plan": {"mode": "insufficient", "train_days": 252,
                        "valid_days": 63, "step_days": 63}}
    passed, detail = check_walk_forward_gate(wf)
    assert passed is False
    assert "方案 insufficient" in detail
    assert "train=252" in detail


def test_gate_passes_with_two_adaptive_folds() -> None:
    """自适应 2 折 + 指标达标时应通过。"""
    wf = {"n_evaluated": 2, "wf_icir": 0.8, "direction_match_ratio": 0.6,
          "fold_plan": {"mode": "adaptive"}}
    passed, detail = check_walk_forward_gate(wf)
    assert passed is True
    assert "窗口=2" in detail


@pytest.mark.parametrize("total_days", [420, 500, 600, 735, 750, 900])
def test_adaptive_never_breaks_window_invariants(total_days: int) -> None:
    """任意样本长度下窗口都必须有效、验证段不重叠、保留 embargo（训练段允许跨折重叠）。"""
    windows, plan = _plan(total_days)
    prev_valid_end = -1
    for start, train_end, valid_start, valid_end in windows:
        assert start >= 0
        assert train_end - start + 1 == plan["train_days"] - STD["purge_days"]
        assert valid_start - train_end == STD["embargo_days"] + STD["purge_days"] + 1
        assert valid_start > prev_valid_end  # 验证段不重叠
        assert valid_end <= total_days - 1
        prev_valid_end = valid_end
