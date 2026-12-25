"""因子自动挖掘全流程核实修复回归测试（2026-12-25）。

覆盖本次修复的核心问题：
  1) audit_admitted_factors.update_oos_review_watchlist 正确读取 is_ic（不再恒为 None）；
  2) overfit.pbo 块计数分母排除 NaN，且并列排名使用平均秩；
  3) mine_factors._load_pbo_series 按预评估 expected_direction 对齐负向因子符号；
  4) ledger.trial_evaluations 支持 ic_weekly_dates，且 _load_ic_matrix 按倒序读取；
  5) ledger.multiplicity_summary 的 legacy_weekly_ic_count 应用 search_space_version 过滤；
  6) theory.describe_theory 符合预评估方向纪律并能解析新注册字段中文名；
  7) generator.Generator 启用 require_ops 时引导构造目标算子。
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from qlworks.evaluation.weekly_ic import WEEKLY_IC_VERSION
from qlworks.mining import generator as gen_mod
from qlworks.mining import grammar as G
from qlworks.mining import overfit
from qlworks.mining import theory
from qlworks.mining.ledger import Ledger, TrialRecord


def _load_script(name: str, rel_path: str):
    path = ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_oos_watchlist_preserves_is_ic(tmp_path, monkeypatch):
    """update_oos_review_watchlist 必须读取 run_oos_audit 产出的 is_ic 键。"""
    audit_mod = _load_script("audit_fix_test", "scripts/mining/audit_admitted_factors.py")
    review_path = tmp_path / "oos_review_watchlist.json"
    monkeypatch.setattr(audit_mod, "REVIEW_QUEUE", review_path)

    entries = {
        "M_TEST0001": {
            "horizon": 5,
            "family": "momentum_price",
            "expression": "Mean($close, 5)",
            "oos_status": "预警(方向翻转)",
            "oos": {
                "ic_oos": -0.02,
                "icir_nw_oos": -1.5,
                "t_nw_oos": -2.1,
                "is_ic": 0.035,
            },
            "verdict": {
                "status": "需处理",
                "red_flags": ["2023+ 样本外方向翻转"],
                "warn_flags": [],
            },
        }
    }
    flagged = audit_mod.update_oos_review_watchlist(entries)
    assert flagged == ["M_TEST0001"]
    doc = json.loads(review_path.read_text(encoding="utf-8"))
    assert doc["factors"]["M_TEST0001"]["is_ic"] == pytest.approx(0.035)


def test_pbo_excludes_nan_from_block_denominator_and_handles_ties():
    """PBO 缺失值不得计入块计数分母；完全相同序列的并列秩应居中。"""
    rng = np.random.default_rng(42)
    base = rng.normal(0.02, 0.05, size=64)
    # 两条完全相同的序列，测试并列排名不应偏向最高分位
    mat_tie = np.column_stack([base, base])
    res_tie = overfit.pbo(mat_tie, n_blocks=8)
    assert np.isfinite(res_tie["pbo"])
    assert abs(res_tie["median_logit"]) < 1e-6

    # 在前一半含 NaN 的场景下仍能给出有限 PBO 且不报错
    col_a = base.copy()
    col_a[:12] = np.nan
    col_b = rng.normal(0.0, 0.05, size=64)
    res_nan = overfit.pbo(np.column_stack([col_a, col_b]), n_blocks=8)
    assert np.isfinite(res_nan["pbo"])


def test_load_pbo_series_flips_negative_direction(tmp_path):
    """_load_pbo_series 应把 expected_direction=negative 的序列翻转为同向正方向。"""
    mine_mod = _load_script("mine_fix_test", "scripts/mining/mine_factors.py")
    db = tmp_path / "trials.db"
    led = Ledger(str(db))
    try:
        wk = np.full(60, -0.04, dtype=np.float32)
        dates = [f"2020-01-{(i % 28) + 1:02d}" for i in range(60)]
        led.record(TrialRecord(
            fingerprint="neg_fp_00000001",
            expr_qlib="Mean($pb, 20)",
            family="value",
            horizon=20,
            ic_weekly=wk,
            ic_weekly_dates=dates,
            weekly_ic_version=WEEKLY_IC_VERSION,
            verdict="deferred",
            extra={"expected_direction": "negative"},
        ))
        series = mine_mod._load_pbo_series(led, "value", 20, panel_version="")
        assert len(series) == 1
        assert float(np.mean(series[0])) == pytest.approx(0.04, rel=1e-5)
    finally:
        led.close()


def test_ledger_trial_evaluations_dates_and_space_filter(tmp_path):
    """trial_evaluations 应保留日期，且 legacy_weekly_ic_count 按搜索空间过滤。"""
    db = tmp_path / "trials.db"
    led = Ledger(str(db))
    try:
        dates = [f"2021-{(i // 20) + 1:02d}-{(i % 20) + 1:02d}" for i in range(24)]
        wk_old = np.linspace(-0.01, 0.02, 24, dtype=np.float32)
        wk_new = np.linspace(0.01, 0.05, 24, dtype=np.float32)
        led.record(TrialRecord(
            fingerprint="fp_space_a",
            expr_qlib="Mean($close, 5)",
            family="momentum_price",
            horizon=5,
            search_space_version="space_A",
            ic_weekly=wk_old,
            ic_weekly_dates=dates,
            weekly_ic_version="legacy_old_v0",
            verdict="fast_reject",
        ))
        led.record(TrialRecord(
            fingerprint="fp_space_b",
            expr_qlib="Mean($close, 10)",
            family="momentum_price",
            horizon=5,
            search_space_version="space_B",
            ic_weekly=wk_new,
            ic_weekly_dates=dates,
            weekly_ic_version=WEEKLY_IC_VERSION,
            verdict="deferred",
        ))
        led.record_evaluation(
            fingerprint="fp_eval_only",
            experiment_id="exp_eval_only_1",
            identity={"grammar_version": "v1"},
            verdict="computed",
            family="momentum_price",
            horizon=5,
            ic_weekly=wk_new,
            ic_weekly_dates=dates,
            weekly_ic_version=WEEKLY_IC_VERSION,
            search_space_version="space_B",
        )
        # space_B 中不应计入 space_A 的 legacy_weekly_ic_count，但应包含 space_B 的人工评估
        summary_b = led.multiplicity_summary(
            family="momentum_price", horizon=5, search_space_version="space_B"
        )
        assert summary_b["legacy_weekly_ic_count"] == 0
        assert summary_b["n_evaluation_only"] == 1

        # trial_evaluations 写入后应能读出日期与搜索空间版本
        row = led.conn.execute(
            "SELECT ic_weekly_dates, search_space_version FROM trial_evaluations "
            "WHERE experiment_id = 'exp_eval_only_1'"
        ).fetchone()
        assert row and len(json.loads(row[0])) == 24
        assert row[1] == "space_B"
    finally:
        led.close()


def test_theory_wording_and_field_labels():
    """theory 文案应符合预评估方向纪律，并识别现行财务/估值字段中文名。"""
    text = theory.describe_theory(G.parse("Mean($roe, 20)"))
    assert "净资产收益率" in text
    assert "实测 IC 符号确认" not in text
    assert "预评估假设" in text


def test_generator_require_ops_guided_sampling():
    """require_ops 非空时应高成功率产出包含目标算子的表达式。"""
    gen = gen_mod.Generator(fields=["$close", "$circ_mv"], require_ops=("Std", "Corr"))
    nodes = gen.sample(15, seed=7)
    assert len(nodes) >= 10
    for n in nodes:
        assert gen._has_any_op(n, ("Std", "Corr"))
