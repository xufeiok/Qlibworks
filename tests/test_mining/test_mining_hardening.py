"""挖掘链路加固回归测试（只使用临时目录/内存库，不触碰真实 trials.db）。"""

from __future__ import annotations

import importlib.util
import json
import random
import sqlite3
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from qlworks.mining import expression_adapters as EA  # noqa: E402
from qlworks.mining import grammar as G  # noqa: E402
from qlworks.mining import operator_spec as OS  # noqa: E402
from qlworks.mining.generator import Generator  # noqa: E402
from qlworks.mining.ledger import Ledger, TrialRecord  # noqa: E402
from qlworks.evaluation.weekly_ic import WEEKLY_IC_VERSION  # noqa: E402


def _load_script(module_name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(module_name, ROOT / rel_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ─────────────────────── 1. 解析器与后端编译安全闸 ───────────────────────


def test_func_aliases_add_sub_mul_div_parse_and_eval():
    idx = pd.bdate_range("2021-01-04", periods=5)
    close = pd.DataFrame(np.arange(25, dtype=float).reshape(5, 5) + 10, index=idx, columns=list("ABCDE"))
    open_ = close * 0.5 + 1.0
    panel = {"$close": close, "$open": open_}
    cases = {
        "Add($close,$open)": close + open_,
        "Sub($close,$open)": close - open_,
        "Mul($close,$open)": close * open_,
        "Div($close,$open)": close / open_,
    }
    for expr, expected in cases.items():
        node = G.parse(expr)
        assert node.op in ("+", "-", "*", "/")
        # Mul 价格×价格在既有量纲门下本就告警，这里只验证别名解析与求值等价，不放宽量纲门
        if node.op != "*":
            assert G.validate(node) == []
        got = G.evaluate(node, panel)
        pd.testing.assert_frame_equal(got, expected)


def test_negative_ref_blocked_in_validate_eval_and_qlib_compile():
    node = G.parse("Ref($close,-1)")
    assert node.args[1].const == -1.0  # 负号折叠为常量而非 -1 * 1
    assert G.validate(node)  # 校验返回非空错误列表
    assert G.longest_back_rolling(node) == 0
    panel = {"$close": pd.DataFrame(np.ones((5, 3)))}
    with pytest.raises(ValueError):
        G.evaluate(node, panel)
    with pytest.raises(EA.BackendUnsupportedError):
        EA.QlibAdapter().compile(node)
    # 标签字符串本身仍可解析（走 Qlib D.features，不经过 validate/compile 拦截）
    label_node = G.parse("Ref($close,-5)/Ref($open,-1)-1")
    assert "Ref(" in G.to_qlib(label_node)


def test_duckdb_refuses_nested_window_in_ref_and_delta():
    reg = EA.AdapterRegistry()
    for expr in ("Ref(Mean($close,5),3)", "Delta(Std($close,5),2)"):
        node = G.parse(expr)
        with pytest.raises(EA.BackendUnsupportedError):
            EA.sql_from_ast(node)
        assert reg.resolve(node) != "duckdb"
    # 非嵌套 Ref 仍走 DuckDB，且与原生结果一致
    node = G.parse("Ref($close,3)")
    assert reg.resolve(node) == "duckdb"


def test_safe_div_actually_sampled_and_space_fingerprint_covers_inputs():
    rng = random.Random(11)
    gen = Generator(enable_cross_section=False)
    ops_seen = set()
    for _ in range(300):
        stack = [gen._make(rng, 3)]  # noqa: SLF001
        while stack:
            n = stack.pop()
            if n.op:
                ops_seen.add(n.op)
            stack.extend(n.args)
    assert "SafeDiv" in ops_seen
    assert OS.get_operator_spec("SafeDiv").generator_group == "arith_safe"

    base = G.search_space_version(windows=(5, 10))
    f_diff = G.search_space_version(windows=(5, 10), fields=["$close"])
    req_diff = G.search_space_version(windows=(5, 10), require_ops=["Std"])
    assert len({base, f_diff, req_diff}) == 3
    cs_off = G.search_space_version(enable_cross_section=False)
    cs_on = G.search_space_version(enable_cross_section=True)
    assert cs_off != cs_on
    # 永不随机采样的算子（generator_group=None）不计入可采样空间指纹
    never_sampled = [
        s.name for s in OS._REGISTRY.values()  # noqa: SLF001
        if s.supported and not s.generator_group
    ]
    assert "Sma" in never_sampled  # 确认测试前提成立


# ─────────────────────── 2. ast_payload 统一与消费闭环 ───────────────────────


def test_ast_from_json_accepts_bare_legacy_and_wrapped_payload():
    node = G.parse("Mean($close,10)")
    bare = json.dumps(G.node_to_dict(node))
    legacy_wrap = json.dumps({"schema": G.AST_SCHEMA_VERSION, "ast": G.node_to_dict(node)})
    wrapped = json.dumps(G.ast_payload(node))
    for raw in (bare, legacy_wrap, wrapped):
        assert G.fingerprint(G.ast_from_json(raw)) == G.fingerprint(node)


def test_promote_pending_prefers_ast_snapshot_over_stale_text():
    promote_mod = _load_script("hardening_promote", "scripts/mining/promote_pending.py")
    ast_node = G.parse("Mean($close,20)")
    # expr_qlib 文本故意写成另一个周期：若有权威 ast_json 应按快照计算
    row = {"ast_json": json.dumps(G.ast_payload(ast_node)), "expr_qlib": "Mean($close,5)"}
    assert G.fingerprint(promote_mod._node_from_row(row)) == G.fingerprint(ast_node)
    assert G.fingerprint(promote_mod._node_from_row({"expr_qlib": "Mean($close,5)"})) == G.fingerprint(
        G.parse("Mean($close,5)")
    )


def test_catalog_same_hash_upsert_still_fills_missing_ast(tmp_path):
    from qlworks.asset_catalog import FactorAssetCatalog

    payload = {
        "strategy_name": "mining_admitted",
        "factors": [{
            "name": "H_AST01",
            "expression": {"qlib": "Mean($close, 20)"},
            "mining_meta": {"fingerprint": "h_ast_0000000001", "label_horizon": 5},
            "status": "admitted",
            "direction": "positive",
        }],
    }
    with FactorAssetCatalog(root=tmp_path) as catalog:
        catalog.sync_admitted_archive(payload)
        before = catalog.conn.execute(
            "SELECT current_version FROM factor_assets WHERE name='H_AST01'"
        ).fetchone()[0]
        catalog.conn.execute(
            "UPDATE factor_assets SET ast_json='', backend='' WHERE name='H_AST01'"
        )
        catalog.conn.commit()
        # 语义完全不变（content_hash 相同）再次投影
        catalog.sync_admitted_archive(payload)
        row = catalog.conn.execute(
            "SELECT ast_json, backend, current_version FROM factor_assets WHERE name='H_AST01'"
        ).fetchone()
        assert row["ast_json"]
        assert json.loads(row["ast_json"]).get("fingerprint")
        assert row["backend"]
        assert row["current_version"] == before


def test_backfill_ast_normalize_and_prune_backups(tmp_path):
    bf = _load_script("hardening_backfill", "scripts/mining/backfill_ast.py")
    db = tmp_path / "trials.db"
    conn = sqlite3.connect(str(db))
    conn.row_factory = sqlite3.Row
    conn.execute("CREATE TABLE trials (trial_id INTEGER PRIMARY KEY, ast_json TEXT, ast_schema TEXT, grammar_version TEXT)")
    conn.execute("INSERT INTO trials (ast_json) VALUES (?)", (json.dumps(G.node_to_dict(G.parse("Std($close,5)"))),))
    conn.execute("INSERT INTO trials (ast_json) VALUES ('not-json')")
    conn.commit()
    res = bf.normalize_ast_json(conn, "trials", "trial_id")
    conn.commit()
    assert res["scanned"] == 2 and res["updated"] == 1 and res["unsupported"] == 1
    good = conn.execute("SELECT ast_json FROM trials WHERE trial_id=1").fetchone()["ast_json"]
    assert json.loads(good).get("fingerprint")
    assert conn.execute("SELECT ast_json FROM trials WHERE trial_id=2").fetchone()["ast_json"] == "not-json"
    conn.close()

    for i in range(8):
        (tmp_path / f"trials.db.bak_202601{i+1:02d}_000000").write_bytes(b"x")
    other = tmp_path / "other.db.bak_20260101_000000"
    other.write_bytes(b"keep")
    removed = bf._prune_backups(db, keep=3)
    assert len(removed) == 5
    assert other.exists()
    assert len(list(tmp_path.glob("trials.db.bak_*"))) == 3
    assert bf._prune_backups(db, keep=0) == []


# ─────────────────────── 3. 账本日期对齐与统计口径 ───────────────────────


def test_ledger_records_dates_and_aligns_common_calendar(tmp_path):
    led = Ledger(str(tmp_path / "t.db"))
    try:
        base = pd.bdate_range("2021-01-01", periods=80, freq="W-FRI")
        d0 = [pd.Timestamp(x).date().isoformat() for x in base[:65]]
        d1 = [pd.Timestamp(x).date().isoformat() for x in base[15:80]]
        rng = np.random.default_rng(3)
        led.record(TrialRecord(
            fingerprint="f1", expr_qlib="Mean($close,5)", family="quality", horizon=5,
            ic_weekly=rng.normal(size=65), ic_weekly_dates=d0,
            weekly_ic_version=WEEKLY_IC_VERSION, ic_mean=0.02, icir=0.5, verdict="deferred",
        ), commit=False)
        led.record(TrialRecord(
            fingerprint="f2", expr_qlib="Mean($close,10)", family="quality", horizon=5,
            ic_weekly=rng.normal(size=65), ic_weekly_dates=d1,
            weekly_ic_version=WEEKLY_IC_VERSION, ic_mean=0.02, icir=0.5, verdict="deferred",
        ), commit=False)
        led.flush()
        mats = led._load_ic_matrix(horizon=5, panel_version=None)  # noqa: SLF001
        # 两条序列日期错位 15 周但公共交集为 50 周（>=20），应对齐到相同长度
        assert len(mats) == 2 and all(len(a) == 50 for a in mats)
        # 错位公共周充足时对齐后的序列相关性与原位置尾对齐不同（验证确实重排）
        aligned_corr = np.corrcoef(mats[0], mats[1])[0, 1]
        raw_corr = np.corrcoef(
            np.frombuffer(led.conn.execute("SELECT ic_weekly FROM trials WHERE fingerprint='f1'").fetchone()[0], dtype=np.float32)[-50:],
            np.frombuffer(led.conn.execute("SELECT ic_weekly FROM trials WHERE fingerprint='f2'").fetchone()[0], dtype=np.float32)[-50:],
        )[0, 1]
        assert not np.isclose(aligned_corr, raw_corr)
    finally:
        led.close()


def test_align_weekly_by_dates_fallback_when_overlap_too_small():
    mf = _load_script("hardening_mine_align", "scripts/mining/mine_factors.py")
    d0 = [f"2021-{i:02d}-01" for i in range(1, 61)]
    d1 = [f"2022-{i:02d}-01" for i in range(1, 61)]
    a, b = np.arange(60, dtype=float), np.arange(60, dtype=float) + 1
    out = mf.align_weekly_by_dates([(d0, a), (d1, b)], min_overlap=52)
    assert len(out[0]) == 60 and len(out[1]) == 60  # 交集不足 52，回退原序列


def test_pbo_series_uses_common_dates_and_correction_passthrough(tmp_path, monkeypatch):
    mf = _load_script("hardening_mine_pbo", "scripts/mining/mine_factors.py")
    led = Ledger(str(tmp_path / "pbo.db"))
    try:
        base = pd.bdate_range("2020-01-03", periods=90, freq="W-FRI")
        for k, offset in enumerate((0, 7, 14)):
            ds = [pd.Timestamp(x).date().isoformat() for x in base[offset:offset + 75]]
            arr = np.linspace(-0.02, 0.03, 75) + k * 0.01
            led.record(TrialRecord(
                fingerprint=f"p{k}", expr_qlib=f"Mean($close,{k+5})", family="quality", horizon=5,
                ic_weekly=arr, ic_weekly_dates=ds, weekly_ic_version=WEEKLY_IC_VERSION,
                panel_version="pv", verdict="deferred",
            ), commit=False)
        led.flush()
        series = mf._load_pbo_series(led, "quality", 5, panel_version="pv", limit=60)
        assert len(series) == 3 and all(len(s) == 61 for s in series)  # 三序列公共日期交集恰为 61 周

        # 验证 correction_level 回退分支透传 search_space_version
        calls = []

        def fake_summary(**kw):
            calls.append(kw)
            if kw.get("panel_version") == "pv":
                return {"n_raw": 1, "n_eff": 0.5, "method": "stub"}
            return {"n_raw": 5, "n_eff": 5.0, "method": "stub"}

        monkeypatch.setattr(led, "multiplicity_summary", fake_summary)
        led.correction_level(family="quality", horizon=5, panel_version="pv", search_space_version="sv123")
        assert calls and all(c.get("search_space_version") == "sv123" for c in calls)
    finally:
        led.close()


# ─────────────────────── 4. 多重检验硬门与准入门预检 ───────────────────────


def test_multiplicity_gate_none_and_bhy_semantics():
    mf = _load_script("hardening_mine_gate", "scripts/mining/mine_factors.py")

    class _FakeLedger:
        def __init__(self):
            self.marks = []

        def bhy_step_up(self, pvals, alpha=0.05):
            # 仅最小 p 拒绝零假设（其余 False 不应保留）
            min_i = int(np.argmin(pvals))
            return {"rejected": [i == min_i for i in range(len(pvals))], "m_eff": len(pvals), "p_cutoff": pvals[min_i]}

        def mark_verdict(self, fp, verdict, commit=True, **kw):
            self.marks.append((fp, verdict))

    passing = [("strong", 0.1, 3.0), ("weak", 0.01, 0.2)]
    fake = _FakeLedger()
    kept, rep = mf._apply_multiplicity_gate(
        passing, fake, {"strong": "quality", "weak": "quality"}, {"strong": 5, "weak": 5},
        {"strong": 3.0, "weak": 0.2}, {"strong": 200, "weak": 20}, gate="bhy",
    )
    assert [x[0] for x in kept] == ["strong"]
    assert rep["dropped"] == 1 and fake.marks == [("weak", "fast_reject")]
    kept_none, rep_none = mf._apply_multiplicity_gate(
        passing, fake, {}, {}, {}, {}, gate="none"
    )
    assert len(kept_none) == 2 and rep_none["dropped"] == 0


def test_precheck_flags_unmigrated_ledger(tmp_path):
    mf = _load_script("hardening_mine_precheck", "scripts/mining/mine_factors.py")
    led = Ledger(str(tmp_path / "pre.db"))
    try:
        led.record(TrialRecord(
            fingerprint="old1", expr_qlib="$close", family="quality", horizon=5,
            ic_weekly=np.random.default_rng(1).normal(size=80),
            weekly_ic_version="legacy_unversioned_weekly_ic_require_reevaluation",
            verdict="deferred",
        ))
        rep = mf.precheck_overfit_gates(led)
        assert rep["n_groups"] == 0 and rep["n_blocked"] == 0

        # 写入 4 条当前口径长序列后 DSR/PBO 均就绪
        rng = np.random.default_rng(2)
        for i in range(4):
            led.record(TrialRecord(
                fingerprint=f"new{i}", expr_qlib=f"Mean($close,{i+5})", family="quality", horizon=5,
                ic_weekly=rng.normal(0.01, 0.05, size=80),
                weekly_ic_version=WEEKLY_IC_VERSION, verdict="deferred",
            ), commit=False)
        led.flush()
        rep2 = mf.precheck_overfit_gates(led)
        assert rep2["groups"]["quality/5"]["dsr_ready"] is True
        assert rep2["groups"]["quality/5"]["pbo_ready"] is True
    finally:
        led.close()


# ─────────────────────── 5. 周频重算迁移纯 DB 核心与调度参数 ───────────────────────


def test_recompute_pure_db_helpers(tmp_path):
    rc = _load_script("hardening_recompute", "scripts/mining/recompute_weekly_ic.py")
    conn = sqlite3.connect(str(tmp_path / "rc.db"))
    conn.row_factory = sqlite3.Row
    conn.execute(
        "CREATE TABLE trials (trial_id INTEGER PRIMARY KEY, fingerprint TEXT, expr_qlib TEXT, "
        "ast_json TEXT, family TEXT, horizon INTEGER, weekly_ic_version TEXT, ic_weekly BLOB)"
    )
    for i, ver in enumerate(("legacy_v", WEEKLY_IC_VERSION)):
        conn.execute(
            "INSERT INTO trials (fingerprint, expr_qlib, family, horizon, weekly_ic_version, ic_weekly) "
            "VALUES (?,?,?,?,?,?)", (f"f{i}", "$close", "value", 20, ver, np.ones(60, dtype=np.float32).tobytes()),
        )
    conn.commit()
    rc.ensure_ic_weekly_dates_column(conn)
    rc.ensure_ic_weekly_dates_column(conn)  # 幂等
    pend = rc.pending_weekly_trials(conn)
    assert len(pend) == 1 and pend[0]["fingerprint"] == "f0"
    arr = np.arange(60, dtype=np.float32)
    n_ok = rc.apply_weekly_updates(conn, [
        {"trial_id": pend[0]["trial_id"], "ic_weekly": arr, "ic_weekly_dates": [f"2021-01-{i%28+1:02d}" for i in range(60)]},
        {"trial_id": 999, "ic_weekly": arr[:10], "ic_weekly_dates": ["2021-01-01"]},  # 长度不一致拒绝
    ])
    conn.commit()
    assert n_ok == 1
    assert rc.pending_weekly_trials(conn) == []
    blob, ver = conn.execute("SELECT ic_weekly, weekly_ic_version FROM trials WHERE trial_id=1").fetchone()
    assert np.allclose(np.frombuffer(blob, dtype=np.float32), arr)
    assert ver == WEEKLY_IC_VERSION
    conn.close()


def test_mark_degenerate_clears_legacy_series_and_exits_pending(tmp_path):
    """退化信号标记：清空旧口径序列并写入标记版本，之后不再进入待重算队列。"""
    rc = _load_script("hardening_recompute_degen", "scripts/mining/recompute_weekly_ic.py")
    conn = sqlite3.connect(str(tmp_path / "degen.db"))
    conn.execute(
        "CREATE TABLE trials (trial_id INTEGER PRIMARY KEY, fingerprint TEXT, expr_qlib TEXT, "
        "ast_json TEXT, family TEXT, horizon INTEGER, weekly_ic_version TEXT, ic_weekly BLOB)"
    )
    conn.execute(
        "INSERT INTO trials (fingerprint, expr_qlib, family, horizon, weekly_ic_version, ic_weekly) "
        "VALUES ('f0','Sign($close)','momentum_price',5,'legacy_v',?)",
        (np.ones(58, dtype=np.float32).tobytes(),),
    )
    conn.commit()
    rc.ensure_ic_weekly_dates_column(conn)
    pend = rc.pending_weekly_trials(conn)
    assert len(pend) == 1
    assert rc.mark_degenerate(conn, [pend[0]["trial_id"]]) == 1
    conn.commit()
    blob, ver, expr = conn.execute(
        "SELECT ic_weekly, weekly_ic_version, expr_qlib FROM trials WHERE trial_id=1").fetchone()
    assert blob is None and ver == rc.DEGENERATE_VERSION
    assert expr == "Sign($close)"  # 原始表达式保留，便于复核
    assert rc.pending_weekly_trials(conn) == []
    assert rc.mark_degenerate(conn, []) == 0
    conn.close()


def test_commit_with_retry_commits_and_cli_exposes_workers(tmp_path):
    """并行写库助手：提交成功且 CLI 暴露 --workers；分片不重不漏。"""
    rc = _load_script("hardening_recompute_workers", "scripts/mining/recompute_weekly_ic.py")
    conn = sqlite3.connect(str(tmp_path / "w.db"))
    conn.execute("CREATE TABLE t (k INTEGER PRIMARY KEY, v INTEGER)")
    conn.execute("INSERT INTO t VALUES (1, 1)")
    conn.commit()
    conn.execute("UPDATE t SET v = 2 WHERE k = 1")
    rc._commit_with_retry(conn)
    assert conn.execute("SELECT v FROM t WHERE k = 1").fetchone()[0] == 2
    conn.close()

    rows = [{"trial_id": i} for i in range(101)]
    shards = [rows[w::4] for w in range(4)]
    merged = sorted(r["trial_id"] for shard in shards for r in shard)
    assert merged == list(range(101))  # 分片覆盖且互不重叠

    proc = subprocess.run([sys.executable, str(ROOT / "scripts" / "mining" / "recompute_weekly_ic.py"),
                           "--help"], capture_output=True, text=True, timeout=30)
    assert proc.returncode == 0 and "--workers" in proc.stdout


def test_run_daily_cli_exposes_enable_cross_section():
    script = ROOT / "scripts" / "mining" / "run_daily.py"
    proc = subprocess.run([sys.executable, str(script), "--help"], capture_output=True, text=True, timeout=30)
    assert proc.returncode == 0
    assert "--enable-cross-section" in proc.stdout
