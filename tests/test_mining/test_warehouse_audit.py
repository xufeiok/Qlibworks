"""仓库状态口径审计脚本护栏测试（2026-12-26）。

背景:
    warehouse 目录 / meta.verdict / 账本 status / 候选池分桶 是四套独立状态，
    任何一处单独看都会误判"某因子是否已入库"。审计脚本必须能把四者的不一致
    显式报出来，并且对孤儿（无账本+无数据）按"指纹能否追到试次"分流。

覆盖:
    干净状态无报警、池 admitted 缺目录、verdict=admit 不在池、
    meta 与账本语义冲突、孤儿可追溯/不可追溯分流、仓库目录缺失不抛异常。
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _load_script():
    """加载 scripts/mining/warehouse_audit.py（脚本非包内模块）。"""
    path = ROOT / "scripts" / "mining" / "warehouse_audit.py"
    spec = importlib.util.spec_from_file_location("warehouse_audit_mod", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _mk_factor(wh: Path, name: str, *, verdict: str, fingerprint: str = "", data: bool = False) -> None:
    """在临时仓库里造一个因子目录（meta.json + 可选数据文件）。"""
    d = wh / name
    d.mkdir(parents=True)
    (d / "meta.json").write_text(
        json.dumps(
            {
                "factor_name": name,
                "verdict": verdict,
                "fingerprint": fingerprint,
                "storage_state": "warehouse" if data else "metadata_only",
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    if data:
        (d / "data.parquet").write_bytes(b"x" * 10)


def _audit(wh: Path, ledger, pool, fps, archive=None):
    mod = _load_script()
    return mod.audit(
        wh,
        ledger_status=ledger,
        pool=pool,
        trial_fingerprints=fps,
        archive_dir=archive,
    )


def test_clean_state_has_no_mismatch(tmp_path):
    """三处状态一致时四项一致性检查全空，孤儿为 0。"""
    wh = tmp_path / "warehouse"
    _mk_factor(wh, "M_AAAA", verdict="admit", fingerprint="fp1", data=True)
    r = _audit(
        wh,
        ledger={"M_AAAA": "admitted"},
        pool={"factors": [{"name": "M_AAAA"}]},
        fps={"fp1"},
    )
    c = r["consistency"]
    assert c["pool_admitted_not_in_warehouse"] == []
    assert c["verdict_admit_not_in_pool"] == []
    assert c["ledger_admitted_not_in_pool"] == []
    assert c["meta_verdict_vs_ledger"] == []
    assert r["orphans"]["count"] == 0
    assert r["warehouse"]["with_data"] == 1


def test_pool_admitted_missing_dir_is_reported(tmp_path):
    """池里 admitted 但仓库没有目录 -> 必须报出来。"""
    wh = tmp_path / "warehouse"
    _mk_factor(wh, "M_BBBB", verdict="admit", fingerprint="fp2", data=True)
    r = _audit(
        wh,
        ledger={"M_BBBB": "admitted"},
        pool={"factors": [{"name": "M_BBBB"}, {"name": "M_GHOST"}]},
        fps={"fp2"},
    )
    assert r["consistency"]["pool_admitted_not_in_warehouse"] == ["M_GHOST"]


def test_verdict_admit_not_in_pool_is_reported(tmp_path):
    """meta.verdict=admit 却不在候选池 -> 必须报出来（退休未同步 verdict 的典型形态）。"""
    wh = tmp_path / "warehouse"
    _mk_factor(wh, "M_CCCC", verdict="admit", fingerprint="fp3", data=True)
    r = _audit(wh, ledger={"M_CCCC": "risk_staged"}, pool={"factors": []}, fps={"fp3"})
    assert r["consistency"]["verdict_admit_not_in_pool"] == ["M_CCCC"]
    # 同时账本 risk_staged 与 meta admit 语义冲突
    assert r["consistency"]["meta_verdict_vs_ledger"] == [
        {"name": "M_CCCC", "meta_verdict": "admit", "ledger_status": "risk_staged"}
    ]


def test_orphans_split_by_trial_fingerprint(tmp_path):
    """孤儿按指纹是否在 trials 分流：可追溯 / 定义壳。"""
    wh = tmp_path / "warehouse"
    _mk_factor(wh, "M_TRACE", verdict="computed", fingerprint="fp_in_trials")
    _mk_factor(wh, "M_SHELL", verdict="computed", fingerprint="fp_unknown")
    _mk_factor(wh, "M_KEEP", verdict="computed", fingerprint="fp_keep", data=True)
    r = _audit(wh, ledger={}, pool={"factors": []}, fps={"fp_in_trials"})
    assert r["orphans"]["count"] == 2
    assert r["orphans"]["traceable"] == ["M_TRACE"]
    assert r["orphans"]["untraceable"] == ["M_SHELL"]
    # 有数据的不算孤儿
    assert "M_KEEP" not in r["orphans"]["traceable"] + r["orphans"]["untraceable"]


def test_missing_warehouse_dir_does_not_raise(tmp_path):
    """仓库目录不存在时返回空统计，不抛异常。"""
    r = _audit(tmp_path / "nope", ledger={}, pool={}, fps=set())
    assert r["warehouse"]["dirs"] == 0
    assert r["warehouse"]["with_data"] == 0
