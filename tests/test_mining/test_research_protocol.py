"""测试基建、资产表列级迁移与多重检验口径的回归用例。

[覆盖]
    1) dev 依赖里必须能装到 pytest（否则 tests/ 没有稳定入口）；
    2) factor_assets 的 AST/版本/后端列：旧库自动补列、写入自动落值、可回填；
    3) search_space_version：写入自动标注、按空间分组统计、
       而准入门槛必须保持跨空间累计（换空间不得降低门槛）。

[为什么必须存在]
    第 3 条是统计口径的正确性红线：一旦有人给 correction_level 传了空间过滤，
    Bonferroni 门槛会被"新开一个空间"稀释，等于无限放行。这里把默认行为钉死。
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import numpy as np

try:  # Python 3.11+ 自带 tomllib；3.10 走 tomli（缺失时跳过该用例）
    import tomllib
except ModuleNotFoundError:  # pragma: no cover
    tomllib = None

ROOT = Path(__file__).resolve().parents[2]


# ─────────────────────── 1. dev 依赖与 pytest 配置 ───────────────────────


def test_dev_extras_declare_pytest():
    """dev 可选依赖必须包含 pytest，且 pytest 配置指向 tests/ 与 src/。"""
    if tomllib is None:  # pragma: no cover
        import pytest

        pytest.skip("当前 Python 无 tomllib")
    with open(ROOT / "pyproject.toml", "rb") as fh:
        config = tomllib.load(fh)

    dev = config["project"]["optional-dependencies"]["dev"]
    names = [dep.split(">")[0].split("=")[0].strip().lower() for dep in dev]
    assert "pytest" in names

    pytest_cfg = config["tool"]["pytest"]["ini_options"]
    assert pytest_cfg["testpaths"] == ["tests"]
    assert "src" in pytest_cfg["pythonpath"]


# ─────────────────────── 2. 资产表列级迁移 ───────────────────────


def _legacy_catalog_db(path: Path) -> None:
    """构造"加列之前"的最小 factor_assets 表（模拟历史库）。"""
    conn = sqlite3.connect(str(path))
    conn.executescript(
        """
        CREATE TABLE factor_assets (
            factor_id    INTEGER PRIMARY KEY AUTOINCREMENT,
            name         TEXT NOT NULL UNIQUE,
            fingerprint  TEXT,
            expr_qlib    TEXT DEFAULT '',
            expr_duckdb  TEXT DEFAULT '',
            family       TEXT DEFAULT 'other',
            status       TEXT NOT NULL DEFAULT 'computed',
            definition_json TEXT NOT NULL DEFAULT '{}',
            created_at   TEXT NOT NULL,
            updated_at   TEXT NOT NULL
        );
        """
    )
    conn.execute(
        "INSERT INTO factor_assets(name, fingerprint, expr_qlib, definition_json, "
        "created_at, updated_at) VALUES (?,?,?,?,?,?)",
        ("legacy_a", "fp_legacy", "Mean($close,20)", "{}", "2024-01-01", "2024-01-01"),
    )
    conn.commit()
    conn.close()


def test_catalog_migrates_missing_ast_columns(tmp_path):
    """旧库打开后必须自动补出 5 个新列，且不破坏已有行。"""
    from qlworks.asset_catalog import FactorAssetCatalog

    db = tmp_path / "trials.db"
    _legacy_catalog_db(db)
    with FactorAssetCatalog(db_path=str(db)) as catalog:
        cols = {
            r["name"] for r in catalog.conn.execute("PRAGMA table_info(factor_assets)").fetchall()
        }
        for column in ("ast_json", "ast_schema", "grammar_version", "backend",
                       "search_space_version"):
            assert column in cols, f"缺少列 {column}"
        row = catalog.conn.execute(
            "SELECT COUNT(*) AS c FROM factor_assets WHERE name = 'legacy_a'"
        ).fetchone()
        assert row["c"] == 1
    # 二次打开应幂等（不重复报错、不重复加列）
    with FactorAssetCatalog(db_path=str(db)) as catalog:
        assert catalog.conn.execute("SELECT COUNT(*) AS c FROM factor_assets").fetchone()["c"] == 1


def test_catalog_upsert_fills_ast_and_backend(tmp_path):
    """写入资产时 AST/版本/后端必须自动落列，且与定义快照一致。"""
    from qlworks.asset_catalog import FactorAssetCatalog
    from qlworks.mining import grammar as G

    node = G.parse("CSRank($close)")
    with FactorAssetCatalog(root=tmp_path) as catalog:
        catalog.sync_admitted_archive({
            "strategy_name": "mining_admitted",
            "factors": [{
                "name": "M_CSRANK01",
                "expression": {"qlib": G.to_qlib(node)},
                "ast": G.node_to_dict(node),
                "ast_schema": G.AST_SCHEMA_VERSION,
                "grammar_version": G.GRAMMAR_VERSION,
                "mining_meta": {"fingerprint": G.fingerprint(node), "label_horizon": 5},
                "status": "admitted",
                "direction": "positive",
            }],
        })
        row = catalog.conn.execute(
            "SELECT ast_json, ast_schema, grammar_version, backend FROM factor_assets "
            "WHERE name = 'M_CSRANK01'"
        ).fetchone()
        assert row["ast_schema"] == G.AST_SCHEMA_VERSION
        assert row["grammar_version"] == G.GRAMMAR_VERSION
        assert row["backend"] == "native"
        assert G.fingerprint(G.ast_from_json(row["ast_json"])) == G.fingerprint(node)


def test_catalog_upsert_derives_ast_when_definition_lacks_it(tmp_path):
    """定义里没有 AST 时按 expr_qlib 反解析补列，不能留空。"""
    from qlworks.asset_catalog import FactorAssetCatalog

    with FactorAssetCatalog(root=tmp_path) as catalog:
        catalog.sync_admitted_archive({
            "strategy_name": "mining_admitted",
            "factors": [{
                "name": "M_PLAIN01",
                "expression": {"qlib": "Mean($close, 20)"},
                "mining_meta": {"fingerprint": "plain00000000001", "label_horizon": 5},
                "status": "admitted",
                "direction": "positive",
            }],
        })
        row = catalog.conn.execute(
            "SELECT ast_json, backend FROM factor_assets WHERE name = 'M_PLAIN01'"
        ).fetchone()
        assert row["ast_json"]
        assert row["backend"] == "duckdb"


# ─────────────────────── 3. 搜索空间版本与多重检验口径 ───────────────────────


def _space_ledger(tmp_path, spaces):
    """按 (空间, 序列数) 造账本，返回 (ledger, 默认空间)。

    每个空间用不同字段造表达式，保证指纹互不相同（否则第二批会命中唯一约束）。
    """
    from qlworks.mining import grammar as G
    from qlworks.mining.ledger import Ledger, TrialRecord

    ledger = Ledger(str(tmp_path / "trials.db"))
    rng = np.random.default_rng(7)
    fields = ["$close", "$volume", "$amount", "$circ_mv"]
    for idx, (space, n) in enumerate(spaces):
        field = fields[idx % len(fields)]
        for i in range(n):
            node = G.parse(f"Mean({field},{10 * (i + 1)})")
            ledger.record(TrialRecord(
                fingerprint=G.fingerprint(node),
                expr_qlib=G.to_qlib(node),
                family="momentum_price",
                horizon=5,
                verdict="computed",
                ic_weekly=rng.normal(0.02, 0.05, 60),
                n_weeks=60,
                search_space_version=space,
            ))
    return ledger, G.search_space_version()


def test_search_space_version_is_stable_and_space_sensitive():
    """同一配置稳定复现；扩大空间（开启截面算子）必须换标识。"""
    from qlworks.mining import grammar as G

    assert G.search_space_version() == G.search_space_version()
    assert G.search_space_version() != G.search_space_version(enable_cross_section=True)
    assert G.search_space_version(windows=(5, 20)) != G.search_space_version()
    assert len(G.search_space_version()) == 12


def test_record_auto_fills_search_space_version(tmp_path):
    """未显式标注的试次落到当前默认空间；显式标注的原样保留。"""
    from qlworks.mining import grammar as G
    from qlworks.mining.ledger import Ledger, TrialRecord

    ledger = Ledger(str(tmp_path / "trials.db"))
    node = G.parse("Mean($close,5)")
    ledger.record(TrialRecord(fingerprint=G.fingerprint(node), expr_qlib=G.to_qlib(node)))
    other = G.parse("Std($close,5)")
    ledger.record(TrialRecord(
        fingerprint=G.fingerprint(other), expr_qlib=G.to_qlib(other),
        search_space_version="cs_batch_v1",
    ))
    rows = {
        r["fingerprint"]: r["search_space_version"]
        for r in ledger.conn.execute("SELECT fingerprint, search_space_version FROM trials")
    }
    assert rows[G.fingerprint(node)] == G.search_space_version()
    assert rows[G.fingerprint(other)] == "cs_batch_v1"
    ledger.conn.close()


def test_multiplicity_groups_by_space_but_gate_stays_cumulative(tmp_path):
    """分组报表按空间切分；准入门槛默认跨空间累计，不因换空间而下降。"""
    ledger, _ = _space_ledger(tmp_path, [("space_a", 4), ("space_b", 3)])
    try:
        cumulative = ledger.multiplicity_summary()
        assert cumulative["n_raw"] == 7
        assert ledger.multiplicity_summary(search_space_version="space_a")["n_raw"] == 4
        assert ledger.multiplicity_summary(search_space_version="space_b")["n_raw"] == 3

        groups = {item["search_space_version"]: item["n_raw"]
                  for item in ledger.multiplicity_by_search_space()}
        assert groups == {"space_a": 4, "space_b": 3}

        # 红线：默认门槛按累计 7 条算，必须严于任何单个空间
        gate_all = ledger.correction_level()
        gate_a = ledger.correction_level(search_space_version="space_a")
        assert gate_all["n_raw"] == 7
        assert gate_a["n_raw"] == 4
        assert gate_all["t_crit"] > gate_a["t_crit"]
        assert gate_all["search_space_version"] == ""
    finally:
        ledger.conn.close()


def test_space_filter_keeps_legacy_rows_in_cumulative_base(tmp_path):
    """未标注空间的历史行不会被排除出累计基数（保守方向的硬要求）。"""
    from qlworks.mining import grammar as G
    from qlworks.mining.ledger import Ledger, TrialRecord

    ledger = Ledger(str(tmp_path / "trials.db"))
    node = G.parse("Mean($close,5)")
    ledger.record(TrialRecord(fingerprint=G.fingerprint(node), expr_qlib=G.to_qlib(node)))
    # 模拟历史行：直接清空空间标记
    ledger.conn.execute("UPDATE trials SET search_space_version = ''")
    ledger.conn.commit()

    assert ledger.multiplicity_summary()["n_raw"] == 1                    # 累计仍然统计
    assert ledger.multiplicity_summary(search_space_version="")["n_raw"] == 1
    assert ledger.multiplicity_summary(search_space_version="space_x")["n_raw"] == 0
    groups = ledger.multiplicity_by_search_space()
    assert groups[0]["search_space_version"] == "legacy_pre_search_space"
    ledger.conn.close()


# ─────────────────────── 4. 迁移审计、空间溯源与 BHY / 回填 ───────────────────────


def test_schema_migrations_recorded_and_idempotent(tmp_path):
    """迁移历史落表：版本可查、重复打开不重复插入也不改首迁时间。"""
    from qlworks.asset_catalog import CATALOG_SCHEMA_VERSION, FactorAssetCatalog

    db = tmp_path / "cat.db"
    with FactorAssetCatalog(db_path=str(db)) as c1:
        first = c1.schema_migrations()
        c2 = FactorAssetCatalog(db_path=str(db))
        try:
            second = c2.schema_migrations()
        finally:
            c2.close()
    assert len(first) == 1 and first[0]["version"] == CATALOG_SCHEMA_VERSION
    assert second == first


def test_asset_upsert_and_manifest_carry_default_space(tmp_path):
    """新资产与运行清单都能直接回答"属于哪个假设检验族"。"""
    from qlworks.asset_catalog import FactorAssetCatalog
    from qlworks.mining import grammar as G
    from qlworks.runtime_manifest import collect_runtime_manifest

    with FactorAssetCatalog(db_path=str(tmp_path / "cat.db")) as catalog:
        catalog.sync_admitted_archive({
            "strategy_name": "mining_admitted",
            "factors": [{
                "name": "M_SPACECHK",
                "expression": {"qlib": "Mean($close, 20)"},
                "mining_meta": {"fingerprint": "spacechk000000001", "label_horizon": 5},
                "status": "admitted",
                "direction": "positive",
            }],
        })
        row = catalog.conn.execute(
            "SELECT search_space_version FROM factor_assets WHERE name='M_SPACECHK'"
        ).fetchone()
        assert row["search_space_version"] == G.search_space_version()

    manifest = collect_runtime_manifest("2025-12-31")
    assert manifest["search_space_version"] == G.search_space_version()


def test_optional_rank_window_lookback_and_backend():
    """Qlib 单参 Rank(x) 不得触发 IndexError，且含 Rank 的表达式应落到 qlib 后端。"""
    from qlworks.asset_catalog import _ast_columns
    from qlworks.mining import grammar as G

    node = G.parse("Rank(Std($high,10))")
    assert G.longest_back_rolling(node) == 9  # Std 9 天 + Rank 无额外窗口
    ast_json, _, _, backend = _ast_columns(
        {}, "((-1*Rank(Std($high,10)))*Corr($high,$volume,10))"
    )
    assert ast_json and backend == "qlib"


def test_bhy_step_up_cutoff_and_validation(tmp_path):
    """BHY 按整批排序 p 值判定，且显式 m_eff 不被批量大小稀释。"""
    from qlworks.mining.ledger import Ledger

    ledger = Ledger(str(tmp_path / "t.db"))
    try:
        # m=5, alpha=0.05, c(5)=2.28333 → 各秩阈值约 [0.00438,0.00875,0.01312,0.0175,0.02188]
        res = ledger.bhy_step_up([0.001, 0.007, 0.02, 0.4, 0.8], alpha=0.05, m_eff=5)
        assert res["k_rejected"] == 2
        assert res["rejected"] == [True, True, False, False, False]
        assert abs(res["p_cutoff"] - 0.007) < 1e-12
        assert ledger.bhy_step_up([], m_eff=5)["k_rejected"] == 0
        for bad in ([-0.01], [1.2], [float("nan")]):
            try:
                ledger.bhy_step_up(bad, m_eff=5)
                raise AssertionError(f"应拒绝非法 p 值: {bad}")
            except ValueError:
                pass
        # m_eff=None 时默认取账本累计 n_eff（此处空账本 → m_eff 回落到候选数）
        assert ledger.bhy_step_up([0.001], alpha=0.05)["m_eff"] == 1.0
    finally:
        ledger.conn.close()


def test_backfill_recovers_library_assets_without_faking_unknown(tmp_path):
    """能从因子库 YAML 找回表达式的补 AST；查无定义的保持空 AST，不写入伪造定义。"""
    import importlib.util

    from qlworks.asset_catalog import FactorAssetCatalog

    db = tmp_path / "bf.db"
    with FactorAssetCatalog(db_path=str(db)) as catalog:
        catalog.conn.execute(
            "INSERT INTO factor_assets(name, expr_qlib, definition_json, metadata_json, "
            "created_at, updated_at) "
            "VALUES ('LIBTEST1', '', '{}', '{}', '2026-01-01', '2026-01-01'), "
            "('UNK_NEVER1', '', '{}', '{}', '2026-01-01', '2026-01-01')"
        )
        catalog.conn.commit()

    script = ROOT / "scripts" / "mining" / "backfill_ast.py"
    spec = importlib.util.spec_from_file_location("backfill_ast_mod", script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod._backfill_assets(
        db, dry_run=False, library_exprs={"LIBTEST1": "Mean($close,20)"}
    ) == 0

    with FactorAssetCatalog(db_path=str(db)) as catalog:
        r1 = catalog.conn.execute(
            "SELECT ast_json, backend, expr_qlib, search_space_version "
            "FROM factor_assets WHERE name='LIBTEST1'"
        ).fetchone()
        r2 = catalog.conn.execute(
            "SELECT ast_json, search_space_version "
            "FROM factor_assets WHERE name='UNK_NEVER1'"
        ).fetchone()
    assert r1["ast_json"] and r1["backend"] == "duckdb"
    assert r1["expr_qlib"] == "Mean($close,20)" and r1["search_space_version"]
    assert r2["ast_json"] == "" and r2["search_space_version"]


def test_sma_recursion_and_comparison_operator_parser():
    """Sma(X,N,M) 递推公式、缺失沿用与 > 比较优先级解析的数值锁定。"""
    import pandas as pd

    from qlworks.mining import grammar as G

    idx = pd.date_range("2024-01-01", periods=6)
    x = pd.DataFrame({"A": [np.nan, 4.0, 10.0, np.nan, 20.0, 5.0]}, index=idx)
    out = G.evaluate(G.parse("Sma($x, 4, 1)"), {"$x": x})
    expected = [4.0, 5.5, 5.5, 9.125, 8.09375]
    assert np.allclose(out["A"].iloc[1:].to_numpy(), expected, atol=1e-12)
    # 比较优先级低于加减：$close > $close + 1 → Gt($close, $close + 1)
    cmp_node = G.parse("$close > $close + 1")
    assert cmp_node.op == "Gt" and cmp_node.args[1].op == "+"
    # 比较算子与 Sma 组合可无损转回 qlib 文本并复现指纹
    node = G.parse("Sma(If($close>Ref($close,1), Std($close,20), 0),20,1)")
    assert G.fingerprint(G.parse(G.to_qlib(node))) == G.fingerprint(node)


def test_alpha174_and_ep_ind_neutral_rewrites_executable():
    """两条剩余资产均拿到可执行 AST、正确后端与空间归属。"""
    from qlworks.asset_catalog import _ast_columns, _library_qlib_fallbacks

    lib = _library_qlib_fallbacks(ROOT)
    a174 = lib["Alpha174"]
    assert a174.startswith("Sma(If(")
    aj, _, _, b174 = _ast_columns({}, a174)
    assert aj and b174 == "native"  # Sma 仅原生后端

    ep = lib["ep_ind_neutral"]
    assert ep == "CSGroupDemean(SafeDiv(1, $pe_ttm), $sw_l1)"
    aj_ep, _, _, bep = _ast_columns({}, ep)
    assert aj_ep and bep == "native"

    from qlworks.mining import grammar as G

    node = G.parse(ep)
    assert G.validate(node) == []  # 行业去均值 EP 满足字段/类型/量纲全部校验
    # 组内去均值性质：两组内部各自的均值之和为 0
    import pandas as pd

    grp = pd.DataFrame([[1.0, 1.0, 2.0, 2.0]])
    pe = pd.DataFrame([[10.0, 20.0, 5.0, 10.0]])
    vals = G.evaluate(node, {"$pe_ttm": pe, "$sw_l1": grp}).iloc[0].to_numpy()
    assert abs(vals[:2].sum()) < 1e-12 and abs(vals[2:].sum()) < 1e-12