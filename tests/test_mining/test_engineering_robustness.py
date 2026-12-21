"""因子挖掘工程稳健性回归测试。

覆盖原子写入、运行锁 PID 校验、SQLite busy_timeout 和旧缓存清理。
"""

from __future__ import annotations

import importlib.util
import json
import os
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd
import pytest


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))


def _load_script(module_name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(module_name, ROOT / rel_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def run_daily_mod():
    return _load_script("test_engineering_run_daily", "scripts/mining/run_daily.py")


def test_run_daily_lock_refuses_alive_pid_and_recovers_dead_pid(
    run_daily_mod, tmp_path, monkeypatch
):
    lock = tmp_path / "run.lock"
    monkeypatch.setattr(run_daily_mod, "RUNS_DIR", tmp_path)
    monkeypatch.setattr(run_daily_mod, "LOCK_FILE", lock)
    monkeypatch.setattr(run_daily_mod, "_LOCK_TOKEN", None)

    lock.write_text(
        json.dumps({"pid": os.getpid(), "token": "alive"}), encoding="utf-8"
    )
    assert run_daily_mod._lock_ok(False) is False
    lock.unlink()

    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    proc.wait()
    lock.write_text(
        json.dumps({"pid": proc.pid, "token": "dead"}), encoding="utf-8"
    )
    assert run_daily_mod._lock_ok(False) is True
    assert lock.exists()
    run_daily_mod._release_lock()
    assert not lock.exists()


def test_run_daily_main_writes_report_atomically_and_releases_lock(
    run_daily_mod, tmp_path, monkeypatch
):
    monkeypatch.setattr(run_daily_mod, "MINING_DIR", tmp_path)
    monkeypatch.setattr(run_daily_mod, "RUNS_DIR", tmp_path / "_runs")
    monkeypatch.setattr(run_daily_mod, "LOCK_FILE", tmp_path / "_runs" / "run.lock")
    monkeypatch.setattr(run_daily_mod, "LEDGER_DB", tmp_path / "trials.db")
    monkeypatch.setattr(run_daily_mod, "_LOCK_TOKEN", None)
    rc = run_daily_mod.main(["--skip-mine", "--skip-promote", "--skip-audit"])
    assert rc == 0
    reports = list((tmp_path / "_runs").glob("*/run_report.json"))
    assert len(reports) == 1
    data = json.loads(reports[0].read_text(encoding="utf-8"))
    assert data["rc"] == 0
    assert "cache_cleanup" in data
    assert not run_daily_mod.LOCK_FILE.exists()
    assert not list(reports[0].parent.glob("*.tmp"))


def test_ledger_sets_sqlite_busy_timeout(tmp_path):
    from qlworks.mining.ledger import Ledger

    led = Ledger(str(tmp_path / "trials.db"))
    try:
        assert led.conn.execute("PRAGMA busy_timeout").fetchone()[0] == 30000
    finally:
        led.close()


def test_run_daily_ledger_counts_readonly(run_daily_mod, tmp_path, monkeypatch):
    db = tmp_path / "trials.db"
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE trials (verdict TEXT)")
    conn.executemany("INSERT INTO trials VALUES (?)", [("admit",), ("admit",), ("reject",)])
    conn.commit()
    conn.close()
    monkeypatch.setattr(run_daily_mod, "LEDGER_DB", db)
    assert run_daily_mod._ledger_counts() == {"admit": 2, "reject": 1}


def test_cleanup_stale_cache_dry_run_and_apply(tmp_path):
    from qlworks.mining.lite_eval import LiteEval, cleanup_stale_cache

    cache = tmp_path / "cache"
    cache.mkdir()
    probe = LiteEval(n_instruments=800, cache_dir=str(cache), seed=7)
    fsig = probe._fields_sig()
    ssig = probe._sample_sig()

    keep_panel = cache / f"panel_800_2010-01-01_2022-12-31_s7_{fsig}_{ssig}.parquet"
    keep_wide = cache / f"panel_800_2010-01-01_2022-12-31_s7_{fsig}_{ssig}.wide.npz"
    keep_label = cache / f"label_800_2010-01-01_2022-12-31_s7_{ssig}.parquet"
    keep_ref = cache / f"ref_v2_h5_800_2010-01-01_2022-12-31_s7_{ssig}_{fsig}.parquet"
    old_panel = cache / "panel_800_2010-01-01_2022-12-31_s7.parquet"
    old_label = cache / "label_800_2010-01-01_2022-12-31_s7.parquet"
    old_ref = cache / "ref_weekly_h5_800_2010-01-01_2022-12-31_s7.parquet"
    orphan_tmp = cache / "panel_orphan.tmp"
    unrelated = cache / "notes.txt"
    for path in (
        keep_panel, keep_wide, keep_label, keep_ref,
        old_panel, old_label, old_ref, unrelated,
    ):
        path.write_bytes(b"x")
    orphan_tmp.write_bytes(b"x")
    stale_time = time.time() - 7200
    os.utime(orphan_tmp, (stale_time, stale_time))

    dry = cleanup_stale_cache(cache, dry_run=True)
    assert dry["stale"] == 4
    assert set(dry["files"]) == {
        old_panel.name, old_label.name, old_ref.name, orphan_tmp.name
    }
    assert old_panel.exists() and orphan_tmp.exists()

    applied = cleanup_stale_cache(cache, dry_run=False)
    assert applied["deleted"] == 4
    assert applied["errors"] == []
    assert keep_panel.exists() and keep_wide.exists()
    assert keep_label.exists() and keep_ref.exists()
    assert unrelated.exists()
    assert not old_panel.exists() and not old_label.exists()
    assert not old_ref.exists() and not orphan_tmp.exists()


def test_factor_store_atomic_cache_and_warehouse_write(tmp_path):
    from qlworks.evaluation.factor_store import FactorStore

    store = FactorStore.__new__(FactorStore)
    store.cache_dir = tmp_path / "cache"
    store.warehouse_dir = tmp_path / "warehouse"
    idx = pd.MultiIndex.from_tuples(
        [("000001.SZ", pd.Timestamp("2020-01-02"))],
        names=["instrument", "datetime"],
    )
    df = pd.DataFrame({"value": [0.5]}, index=idx)
    store._save_cache("f1", df)
    assert pd.read_parquet(store.cache_dir / "f1.parquet")["value"].iloc[0] == 0.5
    store._write_warehouse_data("f1", df)
    wh_file = store.warehouse_dir / "f1" / "data.parquet"
    assert pd.read_parquet(wh_file)["value"].iloc[0] == 0.5
    assert not list(tmp_path.rglob("*.tmp"))
