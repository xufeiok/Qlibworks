"""risk_deferred 语义隔离与 --revive-family 定向复活回归测试（2026-12-25）。

覆盖三项改动：
  1) ledger.VERDICTS 新增 risk_deferred，且 record/mark_verdict 接受该状态；
  2) run_daily._queue_depths 把 risk_deferred 合并计入 deferred（行为与拆分前一致）；
  3) audit_deferred.collect 把 risk_deferred 与 deferred 同池统计并给出拆分计数；
  4) mine_factors 提供 --revive-family 过滤，且复活查询覆盖两种 deferred 状态。
"""

from __future__ import annotations

import importlib.util
import sqlite3
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from qlworks.mining.ledger import VERDICTS, Ledger, TrialRecord


def _load_script(name: str, rel_path: str):
    """按文件路径加载 scripts 下的脚本模块（避免 scripts 非包导致的导入问题）。"""
    path = ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_verdicts_contains_risk_deferred(tmp_path):
    """VERDICTS 必须声明 risk_deferred，且账本能写入并回读该状态。"""
    assert "risk_deferred" in VERDICTS
    db = tmp_path / "trials.db"
    led = Ledger(str(db))
    try:
        led.record(TrialRecord(
            fingerprint="risk_fp_00000001",
            expr_qlib="Std($close, 20)",
            family="risk",
            horizon=5,
            verdict="risk_deferred",
        ))
        led.mark_verdict("risk_fp_00000001", "risk_deferred", commit=True)
        row = led.conn.execute(
            "SELECT verdict FROM trials WHERE fingerprint = ?",
            ("risk_fp_00000001",),
        ).fetchone()
        assert row[0] == "risk_deferred"
    finally:
        led.close()


def test_unknown_verdict_still_rejected(tmp_path):
    """mark_verdict 的 VERDICTS 校验不得被放宽成任意字符串。"""
    db = tmp_path / "trials.db"
    led = Ledger(str(db))
    try:
        led.record(TrialRecord(
            fingerprint="bad_fp_000000001",
            expr_qlib="Mean($close, 5)",
            family="momentum_price",
            verdict="deferred",
        ))
        with pytest.raises(ValueError):
            led.mark_verdict("bad_fp_000000001", "not_a_verdict", commit=False)
    finally:
        led.close()


def _make_trials_db(path: Path, rows) -> None:
    """构造最小 trials 表，仅含各被测模块实际读取的列。"""
    con = sqlite3.connect(str(path))
    try:
        con.execute(
            "CREATE TABLE trials ("
            " trial_id INTEGER PRIMARY KEY AUTOINCREMENT, fingerprint TEXT,"
            " family TEXT, horizon INTEGER, verdict TEXT, coverage REAL,"
            " ic_mean REAL, icir REAL, n_weeks INTEGER, max_corr_inlib REAL,"
            " gate_json TEXT, created_at TEXT)"
        )
        con.executemany(
            "INSERT INTO trials (fingerprint, family, horizon, verdict, coverage,"
            " ic_mean, icir, n_weeks, max_corr_inlib, gate_json, created_at)"
            " VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            rows,
        )
        con.commit()
    finally:
        con.close()


def test_run_daily_queue_depths_merges_risk_deferred(tmp_path, monkeypatch):
    """risk_deferred 必须计入 deferred 积压，否则自适应放大判据会被静默降低。"""
    daily = _load_script("run_daily_risk_deferred_test", "scripts/mining/run_daily.py")
    db = tmp_path / "trials.db"
    _make_trials_db(db, [
        ("fp_a", "momentum_price", 5, "deferred", 0.99, 0.03, 0.3, 400, -0.1, "", "2026-12-25 10:00:00"),
        ("fp_b", "risk", 5, "risk_deferred", 0.99, 0.007, 0.12, 400, -0.2, "", "2026-12-25 10:00:00"),
        ("fp_c", "quality", 20, "computed", 0.99, 0.04, 0.4, 400, -0.2, "", "2026-12-25 10:00:00"),
    ])
    monkeypatch.setattr(daily, "LEDGER_DB", db)
    depths = daily._queue_depths()
    assert depths["deferred"] == 2
    assert depths["computed"] == 1


def test_audit_deferred_counts_both_verdicts(tmp_path):
    """审计脚本应把 risk_deferred 与 deferred 同池统计，并给出拆分计数。"""
    audit = _load_script("audit_deferred_risk_test", "scripts/mining/audit_deferred.py")
    db = tmp_path / "trials.db"
    _make_trials_db(db, [
        ("fp_a", "momentum_price", 5, "deferred", 0.99, 0.03, 0.3, 400, -0.1, "{}", "2026-12-25 10:00:00"),
        ("fp_b", "risk", 5, "risk_deferred", 0.99, 0.007, 0.12, 400, -0.2, "", "2026-12-25 10:00:00"),
        ("fp_c", "quality", 20, "computed", 0.99, 0.04, 0.4, 400, -0.2, "", "2026-12-25 10:00:00"),
    ])
    res = audit.collect(db)
    assert res["deferred"]["stats"]["n_rows"] == 2
    assert res["deferred"]["verdict_split"] == {"deferred": 1, "risk_deferred": 1}
    text = audit.render(res)
    assert "risk_deferred 1" in text
    assert res["batches"][0]["risk_deferred"] == 1


def test_mine_factors_revive_family_wiring():
    """mine_factors 需提供 --revive-family，且复活查询覆盖两种 deferred 状态。"""
    src = (ROOT / "scripts" / "mining" / "mine_factors.py").read_text(encoding="utf-8")
    assert '"--revive-family"' in src
    assert "verdict IN ('deferred', 'risk_deferred')" in src
    assert 'verdict = "risk_deferred" if fam_i == "risk" else "deferred"' in src
