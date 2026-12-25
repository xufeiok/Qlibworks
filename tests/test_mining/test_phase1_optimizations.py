"""第 1 阶段优化回归测试：run_fair_ab --lite-panel 与 calibrate_multiplicity_gate。"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from qlworks.evaluation.weekly_ic import WEEKLY_IC_VERSION
from qlworks.mining.ledger import Ledger, TrialRecord


def _load_script(name: str, rel_path: str):
    path = ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_calibrate_multiplicity_gate_readonly(tmp_path):
    """校准脚本应准确汇总各 (family, horizon) 分组的 Bonferroni 与 BHY 通过率。"""
    calib_mod = _load_script("calib_mult_test", "scripts/mining/calibrate_multiplicity_gate.py")
    db = tmp_path / "trials.db"
    led = Ledger(str(db))
    try:
        wk_sig = np.full(60, 0.08, dtype=np.float32)
        wk_noise = np.linspace(-0.02, 0.02, 60, dtype=np.float32)
        dates = [f"2021-{(i // 20) + 1:02d}-{(i % 20) + 1:02d}" for i in range(60)]
        led.record(TrialRecord(
            fingerprint="calib_sig_1",
            expr_qlib="Mean($close, 5)",
            family="momentum_price",
            horizon=5,
            icir=0.80,
            n_weeks=60,
            ic_weekly=wk_sig,
            ic_weekly_dates=dates,
            weekly_ic_version=WEEKLY_IC_VERSION,
            verdict="deferred",
        ))
        led.record(TrialRecord(
            fingerprint="calib_noise_1",
            expr_qlib="Mean($close, 10)",
            family="momentum_price",
            horizon=5,
            icir=0.05,
            n_weeks=60,
            ic_weekly=wk_noise,
            ic_weekly_dates=dates,
            weekly_ic_version=WEEKLY_IC_VERSION,
            verdict="fast_reject",
        ))
        report = calib_mod.calibrate_ledger(led, alpha=0.05)
        assert report["total_trials"] == 2
        g = report["groups"]["momentum_price_5d"]
        assert g["bonferroni_pass"] == 1
        assert g["bhy_pass"] == 1
        assert report["recommendation"] == "bhy"
    finally:
        led.close()


def test_run_fair_ab_requires_explicit_mode(tmp_path):
    """run_fair_ab 未传 --demo 或 --lite-panel 时应 fail-closed 返回 2。"""
    ab_mod = _load_script("fair_ab_test", "scripts/mining/run_fair_ab.py")
    out = tmp_path / "ab.json"
    rc = ab_mod.main(["--output", str(out)])
    assert rc == 2
    assert not out.exists()


def test_run_fair_ab_lite_panel_missing_cache_fails_closed(tmp_path):
    """--lite-panel 在本地缓存缺失时应返回 2 而不是回退合成数据。"""
    ab_mod = _load_script("fair_ab_test_2", "scripts/mining/run_fair_ab.py")
    out = tmp_path / "ab.json"
    rc = ab_mod.main([
        "--lite-panel",
        "--n-instruments", "17",
        "--panel-seed", "99999",
        "--output", str(out),
    ])
    assert rc == 2
    assert not out.exists()
