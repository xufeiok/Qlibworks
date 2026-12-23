"""审计门隔离逻辑回归测试（由 scratch 验证脚本转正）。

覆盖：
  1) quarantine_failed_factors 只隔离 pre_cutoff_gate_pass=False 的入池因子；
  2) 隔离动作 = 移出 factors + 写入 retired（保留定义）+ 账本 reject(audit_gate_fail)；
  3) 候选池先备份，干净清单随候选池刷新且只保留通过审计的因子。
"""

from __future__ import annotations

import importlib.util
import json
import sqlite3
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))


@pytest.fixture(scope="module")
def audit_mod():
    """加载 audit_admitted_factors.py（scripts 目录不是包）。"""
    path = ROOT / "scripts" / "mining" / "audit_admitted_factors.py"
    spec = importlib.util.spec_from_file_location("audit_admitted_p1", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _build_root(tmp_path: Path, audit_mod) -> tuple[Path, str, str]:
    """构造含 2 个 admitted 因子的最小项目根，返回 (root, 待隔离因子, 保留因子)。"""
    from qlworks.asset_catalog import FactorAssetCatalog

    root = tmp_path
    (root / "factor_data" / "registry").mkdir(parents=True)
    (root / "factor_data" / "reports" / "admitted_audit").mkdir(parents=True)

    pool = {
        "_meta": {"version": "2.0", "set_version": "v1"},
        "factors": [
            {"name": "M_BAD00001", "category": "momentum_price", "status": "admitted",
             "direction": "negative", "tier": "satellite", "label_horizon": 20,
             "expected_direction": "negative",
             "direction_source": "pre_evaluation_metadata",
             "latest_icir": -3.0,
             "_metrics": {"ic_mean": -0.04, "icir_nw": -3.0}},
            {"name": "M_GOOD0001", "category": "value", "status": "admitted",
             "direction": "positive", "tier": "satellite", "label_horizon": 20,
             "expected_direction": "positive",
             "direction_source": "pre_evaluation_metadata",
             "latest_icir": 2.0,
             "_metrics": {"ic_mean": 0.03, "icir_nw": 2.0}},
        ],
        "watchlist": [], "rejected": [], "retired": [],
    }
    archive = {
        "strategy_name": "mining_admitted",
        "factors": [
            {"name": "M_BAD00001", "expression": {"qlib": "Mean($close, 5)"},
             "logic": {"expected_direction": "negative"},
             "expected_direction": "negative",
             "direction_source": "pre_evaluation_metadata",
             "mining_meta": {"fingerprint": "bad00001bad00001", "label_horizon": 20},
             "status": "admitted"},
            {"name": "M_GOOD0001", "expression": {"qlib": "Std($close, 20)"},
             "logic": {"expected_direction": "positive"},
             "expected_direction": "positive",
             "direction_source": "pre_evaluation_metadata",
             "mining_meta": {"fingerprint": "good0001good0001", "label_horizon": 20},
             "status": "admitted"},
        ],
    }
    with FactorAssetCatalog(root=root) as catalog:
        catalog.sync_candidate_pool(pool)
        catalog.sync_admitted_archive(archive)

    # sync_candidate_pool 只写目录，候选池投影文件由 save/export 落盘；
    # 这里显式写一份，模拟生产环境已有的 candidate_pool.json
    (root / "factor_data" / "registry" / "candidate_pool.json").write_text(
        json.dumps(pool, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # 账本里补两条 admit 记录，供 mark_verdict 回写（trials 表由 Ledger 建表）
    from qlworks.mining.ledger import Ledger, TrialRecord

    db = root / "factor_data" / "mining" / "trials.db"
    led = Ledger(str(db))
    try:
        led.record(TrialRecord(
            fingerprint="bad00001bad00001",
            expr_qlib="Mean($close, 5)",
            family="momentum_price",
            horizon=20,
            verdict="admit",
        ))
    finally:
        led.close()

    # 审计登记档：一个未过门、一个通过
    audit_path = root / "factor_data" / "reports" / "admitted_audit" / "factor_audit_registry.json"
    audit_path.write_text(json.dumps({
        "_meta": {"updated_at": "2026-12-21T00:00:00", "oos_end": "2026-12-11"},
        "factors": {
            "M_BAD00001": {"pre_cutoff_gate_pass": False,
                           "exposure": {"price_fail": True, "price_r2": 0.31,
                                        "price_note": "价格暴露门未过: price_r2=0.31>=0.30"}},
            "M_GOOD0001": {"pre_cutoff_gate_pass": True, "exposure": {"price_fail": False}},
        },
    }, ensure_ascii=False), encoding="utf-8")
    return root, "M_BAD00001", "M_GOOD0001"


def test_quarantine_failed_factors_moves_to_retired(tmp_path, audit_mod, monkeypatch):
    """未过 2023 前审计的因子移出 factors → retired，并回写账本 reject。"""
    root, bad, good = _build_root(tmp_path, audit_mod)
    monkeypatch.setattr(audit_mod, "ROOT", root)

    entry = {
        "pre_cutoff_gate_pass": False,
        "family": "momentum_price",
        "expression": "Mean($close, 5)",
        "exposure": {"price_fail": True, "price_r2": 0.31,
                     "price_note": "价格暴露门未过: price_r2=0.31>=0.30"},
        "homogeneity": {"level": "ok", "max_abs_corr": 0.1},
    }
    todo = audit_mod.quarantine_failed_factors({bad: entry})
    assert todo == [bad]

    pool = json.loads(
        (root / "factor_data" / "registry" / "candidate_pool.json").read_text(encoding="utf-8")
    )
    assert bad not in {f["name"] for f in pool["factors"]}
    assert good in {f["name"] for f in pool["factors"]}
    retired = [r for r in pool["retired"] if r["name"] == bad]
    assert retired and "自动审计未通过" in retired[0]["retired_reason"]
    # 定义保留在 retired 中（不删除）
    assert retired[0].get("expression")

    sets = json.loads(
        (root / "factor_data" / "factor_sets" / "mining_admitted_h20.json").read_text(encoding="utf-8")
    )
    assert [f["name"] for f in sets["factors"]] == [good]
    assert sets["_meta"]["count"] == 1

    conn = sqlite3.connect(root / "factor_data" / "mining" / "trials.db")
    row = conn.execute(
        "SELECT verdict, gate_json FROM trials WHERE fingerprint = 'bad00001bad00001'"
    ).fetchone()
    conn.close()
    assert row and row[0] == "reject"
    assert "audit_gate_fail" in row[1]

    # 写操作前必须备份候选池
    assert list((root / "factor_data" / "registry").glob("candidate_pool.json.bak_*"))


def test_quarantine_skips_factors_not_in_pool(tmp_path, audit_mod, monkeypatch):
    """待隔离因子不在候选池 factors 时不做任何写操作。"""
    root, bad, good = _build_root(tmp_path, audit_mod)
    monkeypatch.setattr(audit_mod, "ROOT", root)

    todo = audit_mod.quarantine_failed_factors({
        "M_NOT_IN_POOL": {"pre_cutoff_gate_pass": False, "family": "value"},
    })
    assert todo == []
    pool = json.loads(
        (root / "factor_data" / "registry" / "candidate_pool.json").read_text(encoding="utf-8")
    )
    assert {f["name"] for f in pool["factors"]} == {bad, good}
    assert not list((root / "factor_data" / "registry").glob("candidate_pool.json.bak_*"))


def test_harden_stdout_encoding_sets_replace(audit_mod, monkeypatch):
    """Windows GBK 控制台打印审计报告中的特殊符号时不得因编码错误中断。"""
    class _FakeStdout:
        errors = "strict"

        def reconfigure(self, **kwargs):
            self.errors = kwargs.get("errors", self.errors)

    fake = _FakeStdout()
    monkeypatch.setattr(audit_mod.sys, "stdout", fake)

    audit_mod._harden_stdout_encoding()

    assert fake.errors == "replace"
