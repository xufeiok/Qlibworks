"""统一因子资产目录（Factor Asset Catalog）。

本模块把试次账本、候选池、风控备选池、入池存档、运行清单和当前阶段监控
统一到同一个 SQLite 数据库。数据库默认复用 ``factor_data/mining/trials.db``：

- ``trials`` 保留为不可变试次历史，回答“试过什么、结果如何”；
- ``factor_assets`` 是因子当前状态唯一事实源；
- ``factor_versions`` 保存每次语义变更快照；
- ``factor_lineage`` 记录试次、父表达式、运行与数据版本血缘；
- ``catalog_runs`` 保存可复现清单；
- ``monitor_snapshots`` 保存当前阶段监控历史，不修改准入状态。

历史 JSON/YAML 文件保留为兼容投影，可由本模块重建。所有 JSON 字段以稳定排序
序列化后计算摘要，重复投影不会制造无意义版本。
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import sqlite3
import tempfile
import uuid
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import yaml


CATALOG_SCHEMA_VERSION = "2"
CATALOG_STATUSES = (
    "computed",      # 已完成深评，尚未进入任何池
    "selected",      # 训练因子集合成员，尚未通过 Alpha 候选池准入
    "admitted",      # Alpha 候选池正式入池
    "watch",         # Alpha 观察池
    "rejected",      # 明确未通过准入
    "risk_staged",   # 风控备选池，不参与 Alpha 配权
    "retired",       # 已退役，保留定义和证据
)
_STATUS_ALIASES = {
    "admit": "admitted",
    "admitted": "admitted",
    "factors": "admitted",
    "watch": "watch",
    "watchlist": "watch",
    "rejected": "rejected",
    "reject": "rejected",
    "risk": "risk_staged",
    "risk_stash": "risk_staged",
    "risk_staged": "risk_staged",
    "retired": "retired",
    "computed": "computed",
    "selected": "selected",
    "factor_set": "selected",
}
_ADMITTED_DESCRIPTION = (
    "【归档兼容投影】由统一因子资产目录 factor_data/mining/trials.db 生成，"
    "含 admitted 与 retired（status 标记）全部定义，用于定义/血缘追溯，"
    "不是训练输入清单。"
)
_ADMITTED_NOTE = (
    "训练与下游一律读干净清单 factor_data/factor_sets/mining_admitted_h<horizon>.json"
    "（仅 admitted 且通过 2023 前审计）；本 YAML 可由 "
    "scripts/mining/sync_asset_catalog.py --sync-projections 重建，"
    "需要仅含 admitted 的投影时用 scripts/mining/export_admitted_factor_set.py --active-archive。"
)

_ASSET_COLUMN_ADDITIONS = {
    "ast_json": "TEXT DEFAULT ''",
    "ast_schema": "TEXT DEFAULT ''",
    "grammar_version": "TEXT DEFAULT ''",
    "backend": "TEXT DEFAULT ''",
    "search_space_version": "TEXT DEFAULT ''",
}


def _ast_columns(definition: dict, expr_qlib: str) -> tuple[str, str, str, str]:
    """派生资产表的 AST / 版本 / 执行引擎四列。

    入参:
        definition: 合并后的定义字典（可能已含 ast/ast_schema/grammar_version）。
        expr_qlib: 定义里的 qlib 表达式文本（ast 缺失时用于反解析）。
    出参:
        (ast_json, ast_schema, grammar_version, backend)；无法解析时返回四个空串。
    边界:
        只读解析，不改动 definition；解析失败不抛异常，避免策略层因单条脏数据中断，
        未填值由审计脚本按空值统计，不允许写入占位符冒充已知。
    注意:
        backend 由 AdapterRegistry 依据 OperatorSpec 判定，与 ledger 写入路径同源。
    """
    ast = (definition or {}).get("ast")
    schema = str((definition or {}).get("ast_schema") or "")
    grammar_version = str((definition or {}).get("grammar_version") or "")
    backend = ""
    logger = logging.getLogger(__name__)
    try:
        from qlworks.mining import expression_adapters as EA
        from qlworks.mining import grammar as G

        if ast:
            node = G.node_from_dict(ast)
        else:
            node = G.parse(expr_qlib)
        # 与 trials.ast_json 统一使用 ast_payload 包装格式（含 fingerprint/canonical 校验信息）
        payload = G.ast_payload(node)
        ast_json = json.dumps(payload, ensure_ascii=False, sort_keys=True)
        schema = schema or str(payload["schema"])
        grammar_version = grammar_version or str(payload["grammar_version"])
        try:
            backend = EA.AdapterRegistry().resolve(node)
        except Exception as exc:  # noqa: BLE001 后端判定失败不影响资产落库，但必须留痕
            logger.warning("资产后端判定异常，backend 暂留空: %s (%s)", node and G.to_qlib(node), exc)
            backend = ""
        return ast_json, schema, grammar_version, backend
    except Exception:  # noqa: BLE001 旧表达式不在当前 grammar 内（如 metadata_only 哈希资产）
        return "", "", "", ""


_SCHEMA = """
CREATE TABLE IF NOT EXISTS catalog_meta (
    key        TEXT PRIMARY KEY,
    value      TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS factor_assets (
    factor_id               INTEGER PRIMARY KEY AUTOINCREMENT,
    name                    TEXT NOT NULL UNIQUE,
    fingerprint             TEXT,
    expr_qlib               TEXT DEFAULT '',
    expr_duckdb             TEXT DEFAULT '',
    -- AST 是权威定义；表达式列只是可读派生/兼容投影，查询与审计以 ast_json 为准
    ast_json                TEXT DEFAULT '',
    ast_schema              TEXT DEFAULT '',
    grammar_version         TEXT DEFAULT '',
    backend                 TEXT DEFAULT '',
    search_space_version    TEXT DEFAULT '',
    family                  TEXT DEFAULT 'other',
    sub_category            TEXT DEFAULT '',
    meaning                 TEXT DEFAULT '',
    source                  TEXT DEFAULT 'unknown',
    status                  TEXT NOT NULL DEFAULT 'computed',
    tier                    TEXT DEFAULT '',
    direction               TEXT DEFAULT '',
    label_horizon           INTEGER,
    suggested_rebalance_days INTEGER,
    current_version         INTEGER NOT NULL DEFAULT 1,
    content_hash            TEXT NOT NULL DEFAULT '',
    source_trial_id         INTEGER,
    panel_version           TEXT DEFAULT '',
    label_version           TEXT DEFAULT '',
    source_run_id           TEXT DEFAULT '',
    git_rev                 TEXT DEFAULT '',
    data_cutoff             TEXT DEFAULT '',
    metrics_json            TEXT NOT NULL DEFAULT '{}',
    evidence_json           TEXT NOT NULL DEFAULT '{}',
    definition_json         TEXT NOT NULL DEFAULT '{}',
    metadata_json           TEXT NOT NULL DEFAULT '{}',
    monitor_status          TEXT DEFAULT '',
    monitor_ic_mean         REAL,
    monitor_icir_nw         REAL,
    monitor_updated_at      TEXT DEFAULT '',
    admitted_at             TEXT DEFAULT '',
    retired_at              TEXT DEFAULT '',
    created_at              TEXT NOT NULL,
    updated_at              TEXT NOT NULL
);
CREATE UNIQUE INDEX IF NOT EXISTS idx_assets_fp_unique
    ON factor_assets(fingerprint)
    WHERE fingerprint IS NOT NULL AND fingerprint != '';
CREATE INDEX IF NOT EXISTS idx_assets_status ON factor_assets(status);
CREATE INDEX IF NOT EXISTS idx_assets_family ON factor_assets(family);

CREATE TABLE IF NOT EXISTS factor_versions (
    version_id          INTEGER PRIMARY KEY AUTOINCREMENT,
    factor_id           INTEGER NOT NULL,
    version             INTEGER NOT NULL,
    content_hash        TEXT NOT NULL,
    status              TEXT NOT NULL,
    tier                TEXT DEFAULT '',
    direction           TEXT DEFAULT '',
    snapshot_json       TEXT NOT NULL,
    change_reason       TEXT DEFAULT '',
    run_id              TEXT DEFAULT '',
    git_rev             TEXT DEFAULT '',
    data_cutoff         TEXT DEFAULT '',
    panel_version       TEXT DEFAULT '',
    label_version       TEXT DEFAULT '',
    source_fingerprint  TEXT DEFAULT '',
    trial_id            INTEGER,
    created_at          TEXT NOT NULL,
    UNIQUE(factor_id, version)
);
CREATE INDEX IF NOT EXISTS idx_versions_factor ON factor_versions(factor_id, version);

CREATE TABLE IF NOT EXISTS factor_lineage (
    lineage_id          INTEGER PRIMARY KEY AUTOINCREMENT,
    child_factor_id     INTEGER NOT NULL,
    parent_factor_id    INTEGER,
    relation_type       TEXT NOT NULL,
    parent_name         TEXT DEFAULT '',
    parent_fingerprint  TEXT DEFAULT '',
    source_fingerprint  TEXT DEFAULT '',
    trial_id            INTEGER,
    run_id              TEXT DEFAULT '',
    panel_version       TEXT DEFAULT '',
    label_version       TEXT DEFAULT '',
    git_rev             TEXT DEFAULT '',
    data_cutoff         TEXT DEFAULT '',
    evidence_json       TEXT NOT NULL DEFAULT '{}',
    created_at          TEXT NOT NULL,
    UNIQUE(
        child_factor_id, relation_type, parent_factor_id,
        parent_name, parent_fingerprint, source_fingerprint, trial_id, run_id
    )
);
CREATE INDEX IF NOT EXISTS idx_lineage_child ON factor_lineage(child_factor_id);

CREATE TABLE IF NOT EXISTS catalog_runs (
    run_id                  TEXT PRIMARY KEY,
    command                 TEXT NOT NULL,
    status                  TEXT NOT NULL DEFAULT 'completed',
    manifest_json           TEXT NOT NULL DEFAULT '{}',
    inputs_json             TEXT NOT NULL DEFAULT '{}',
    outputs_json            TEXT NOT NULL DEFAULT '{}',
    git_rev                 TEXT DEFAULT '',
    python_version          TEXT DEFAULT '',
    sample_algo_version     TEXT DEFAULT '',
    field_registry_sha1     TEXT DEFAULT '',
    qlib_calendar_last_date TEXT DEFAULT '',
    data_snapshot_id        TEXT DEFAULT '',
    data_cutoff             TEXT DEFAULT '',
    panel_version           TEXT DEFAULT '',
    label_version           TEXT DEFAULT '',
    started_at              TEXT NOT NULL,
    finished_at             TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS catalog_run_trials (
    run_id      TEXT NOT NULL,
    fingerprint TEXT NOT NULL,
    role        TEXT NOT NULL DEFAULT 'evaluated',
    created_at  TEXT NOT NULL,
    PRIMARY KEY(run_id, fingerprint, role)
);
CREATE INDEX IF NOT EXISTS idx_run_trials_fp ON catalog_run_trials(fingerprint);

CREATE TABLE IF NOT EXISTS monitor_reports (
    report_id       TEXT PRIMARY KEY,
    run_id          TEXT DEFAULT '',
    window_start    TEXT DEFAULT '',
    window_end      TEXT DEFAULT '',
    total           INTEGER DEFAULT 0,
    counts_json     TEXT NOT NULL DEFAULT '{}',
    report_json     TEXT NOT NULL DEFAULT '{}',
    created_at      TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS monitor_snapshots (
    snapshot_id    INTEGER PRIMARY KEY AUTOINCREMENT,
    factor_id      INTEGER NOT NULL,
    name           TEXT NOT NULL,
    run_id         TEXT DEFAULT '',
    window_start   TEXT DEFAULT '',
    window_end     TEXT DEFAULT '',
    status         TEXT NOT NULL,
    ic_mean        REAL,
    icir_nw        REAL,
    n_obs          INTEGER,
    direction_ok   INTEGER,
    threshold_ok   INTEGER,
    row_json       TEXT NOT NULL DEFAULT '{}',
    created_at     TEXT NOT NULL,
    UNIQUE(factor_id, run_id, window_start, window_end)
);
CREATE INDEX IF NOT EXISTS idx_monitor_name ON monitor_snapshots(name, created_at);

CREATE TABLE IF NOT EXISTS projection_state (
    kind           TEXT PRIMARY KEY,
    path           TEXT NOT NULL,
    content_sha1   TEXT NOT NULL,
    source_version TEXT DEFAULT '',
    synced_at      TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS schema_migrations (
    version        TEXT PRIMARY KEY,
    applied_at     TEXT NOT NULL,
    note           TEXT NOT NULL DEFAULT ''
);
"""

# 因子阶段事件流水（只增不改）：记录"每个因子在每一关被怎么判、用什么阈值、证据在哪"。
# 单独定义为常量，供 asset_catalog 建表与 qlworks.mining.stage_events 复用，避免 DDL 漂移。
_STAGE_EVENTS_DDL = """
CREATE TABLE IF NOT EXISTS factor_stage_events (
    event_id       INTEGER PRIMARY KEY AUTOINCREMENT,
    name           TEXT NOT NULL,
    stage          TEXT NOT NULL,
    verdict        TEXT NOT NULL DEFAULT '',
    reason_code    TEXT NOT NULL DEFAULT '',
    reason_text    TEXT NOT NULL DEFAULT '',
    metrics_json   TEXT NOT NULL DEFAULT '{}',
    thresholds_json TEXT NOT NULL DEFAULT '{}',
    engine         TEXT NOT NULL DEFAULT '',
    run_id         TEXT NOT NULL DEFAULT '',
    artifact_path  TEXT NOT NULL DEFAULT '',
    created_at     TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_stage_events_name ON factor_stage_events(name, created_at);
CREATE INDEX IF NOT EXISTS idx_stage_events_stage ON factor_stage_events(stage, verdict);
"""


# 人工核准的伪公式改写：原库中存的是自然语言/伪代码文本，用现有 DSL 语义等价重写。
_CURATED_EXPR_REWRITES = {
    # 原定义 "CH: (1/pe_ttm) - group_mean(1/pe_ttm, sw_l1)"（<=0 的 PE 在字段层已置 NaN）
    "ep_ind_neutral": "CSGroupDemean(SafeDiv(1, $pe_ttm), $sw_l1)",
}


def _library_qlib_fallbacks(root: Path) -> dict[str, str]:
    """从本地因子库 YAML 字典建立 name → qlib 表达式索引（用于找回历史资产定义）。

    入参:
        root: 项目根目录（读取其下 factor_data/factor_library/**/*.yaml）。
    出参:
        {因子名: qlib 表达式字符串}；同名取第一份非空定义。
    边界:
        只索引含 ``$`` 或 ``(`` 的表达式文本，自然语言说明（如 "CH: ..."）不索引；
        单个 YAML 损坏只跳过该文件，不抛异常。
    """
    result: dict[str, str] = {}
    base = Path(root) / "factor_data" / "factor_library"
    for path in sorted(base.rglob("*.yaml")):
        try:
            doc = yaml.safe_load(path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001 单个坏文件不影响其余字典
            continue

        def walk(obj):
            if isinstance(obj, dict):
                name = str(obj.get("name") or obj.get("factor_name") or "").strip()
                if name and name not in result:
                    for key in ("qlib", "expression", "expr", "qlib_expr"):
                        val = obj.get(key)
                        if isinstance(val, dict) and isinstance(val.get("qlib"), str):
                            val = val["qlib"]
                        if isinstance(val, str):
                            text = val.strip()
                            if "$" in text or "(" in text:
                                result[name] = text
                                break
                for val in obj.values():
                    walk(val)
            elif isinstance(obj, list):
                for val in obj:
                    walk(val)

        walk(doc)
    # 人工核准的等价改写优先级高于库内伪公式文本（如 "CH: ... group_mean(...)"）
    result.update(_CURATED_EXPR_REWRITES)
    return result


def _now() -> str:
    """返回本地秒级 ISO 时间。"""
    return datetime.now().isoformat(timespec="seconds")


def _json_text(value) -> str:
    """稳定序列化 JSON，保证同一语义内容得到相同文本。"""
    return json.dumps(
        value if value is not None else {},
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )


def _json_load(text, default=None):
    """容错解析数据库中的 JSON 字段。"""
    if not text:
        return {} if default is None else default
    try:
        return json.loads(text)
    except Exception:
        return {} if default is None else default


def _sha1_text(text: str) -> str:
    """返回 16 位内容摘要。"""
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]


def _atomic_write_text(path: Path, text: str) -> None:
    """原子写入投影文件，避免中断留下截断 JSON/YAML。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name, suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _normalize_status(value: Optional[str]) -> str:
    """把历史状态别名归一到目录状态机。"""
    key = str(value or "computed").strip().lower()
    return _STATUS_ALIASES.get(key, key if key in CATALOG_STATUSES else "computed")


def _extract_expression(raw: dict) -> tuple[str, str]:
    """兼容 expr / expression.qlib / expression.duckdb 提取表达式。"""
    qlib_expr = str(raw.get("expr") or raw.get("expr_qlib") or "").strip()
    duckdb_expr = str(raw.get("duckdb_expr") or "").strip()
    expression = raw.get("expression")
    if isinstance(expression, dict):
        qlib_expr = qlib_expr or str(expression.get("qlib") or "").strip()
        duckdb_expr = duckdb_expr or str(expression.get("duckdb") or "").strip()
    elif isinstance(expression, str) and expression.strip():
        qlib_expr = qlib_expr or expression.strip()
    return qlib_expr, duckdb_expr


def _normalize_family(raw: dict, fallback: str = "") -> str:
    """尽量复用项目统一家族归一化，避免目录与筛选端口径漂移。"""
    value = raw.get("family") or raw.get("category") or fallback or "other"
    try:
        from .evaluation.factor_stats import normalize_factor_family

        return normalize_factor_family(value)
    except Exception:
        return str(value or "other").strip().lower() or "other"


def _fingerprint_from_raw(raw: dict, qlib_expr: str = "") -> str:
    """从条目元数据或表达式解析指纹。"""
    fp = str(raw.get("fingerprint") or "").strip()
    if not fp:
        fp = str((raw.get("mining_meta") or {}).get("fingerprint") or "").strip()
    if fp or not qlib_expr:
        return fp
    try:
        from .mining import grammar as G

        return G.fingerprint(G.parse(qlib_expr))
    except Exception:
        return ""


def _trial_lookup(conn: sqlite3.Connection, fingerprint: str) -> Optional[dict]:
    """在当前统一库中查找试次行；没有 trials 表时返回 None。"""
    if not fingerprint:
        return None
    try:
        row = conn.execute(
            "SELECT * FROM trials WHERE fingerprint = ?", (fingerprint,)
        ).fetchone()
        return dict(row) if row else None
    except sqlite3.OperationalError:
        return None


def _metrics_from(raw: dict, existing: Optional[dict] = None) -> dict:
    """从候选池、风控池或存档证据中提取统一指标字典。"""
    metrics = dict(existing or {})
    keys = (
        "ic_mean", "ic_std", "icir", "icir_nw", "latest_icir", "coverage",
        "win_rate", "sharpe", "t_stat", "bonferroni_t_crit",
    )

    def merge(src):
        if not isinstance(src, dict):
            return
        for k in keys:
            if k in src and src[k] is not None:
                metrics[k] = src[k]

    merge(raw.get("_metrics"))
    merge(raw)
    mm = raw.get("mining_meta") or {}
    merge(mm.get("deep_evidence"))
    merge(raw.get("evidence"))
    return metrics


def _evidence_from(raw: dict, existing: Optional[dict] = None) -> dict:
    """合并结构化证据字段，供版本快照与血缘边引用。"""
    evidence = dict(existing or {})
    for src in (
        raw.get("evidence"),
        (raw.get("mining_meta") or {}).get("deep_evidence"),
    ):
        if isinstance(src, dict):
            evidence.update(src)
    for key in (
        "reasons", "tier", "direction", "retired_reason", "retired_at",
        "stashed_at", "note", "corr_check", "marginal_check",
        "direction_check", "strength_check", "watch_reason",
    ):
        if key in raw and raw[key] is not None:
            evidence[key] = raw[key]
    mining_meta = raw.get("mining_meta") or {}
    for key in (
        "experiment_id", "experiment_identity", "panel_version",
        "label_version", "cost_model_version",
    ):
        value = raw.get(key) if key in raw else mining_meta.get(key)
        if value is not None and value != "":
            evidence[key] = value
    return evidence


def _has_direction_metadata(raw: dict) -> bool:
    """判断原始资产条目是否携带任何方向元数据字段。"""
    if not isinstance(raw, dict):
        return False
    logic = raw.get("logic") if isinstance(raw.get("logic"), dict) else {}
    meta = (
        raw.get("mining_meta")
        if isinstance(raw.get("mining_meta"), dict) else {}
    )
    values = (
        raw.get("direction"),
        raw.get("expected_direction"),
        logic.get("expected_direction"),
        logic.get("direction"),
        meta.get("direction"),
        meta.get("expected_direction"),
    )
    return any(value is not None and str(value).strip() != "" for value in values)


def _merge_definition(existing: dict, raw: dict, section: str) -> dict:
    """把来源条目中的定义信息合并进规范定义字典。"""
    definition = dict(existing or {})
    if section == "admitted":
        definition.update(raw)
        return definition
    for key in (
        "expression", "logic", "parameters", "data_source", "meaning", "ref",
        "mining_meta", "category", "sub_category", "version", "horizon_profile",
        "suggested_rebalance_days", "label_horizon",
        # AST 是权威定义，必须随定义一起落到 definition_json；
        # 版本字段用于判断快照能否直接反序列化。
        "ast", "ast_schema", "grammar_version",
    ):
        if key in raw and raw[key] is not None:
            definition[key] = raw[key]
    return definition


def _atomic_json_file(path: Path, payload: dict) -> str:
    """原子写 JSON 并返回内容摘要。"""
    text = json.dumps(payload, ensure_ascii=False, indent=2)
    _atomic_write_text(path, text)
    return _sha1_text(text)


class FactorAssetCatalog:
    """统一因子资产目录与兼容投影管理器。"""

    def __init__(self, db_path: Optional[str | Path] = None,
                 root: Optional[str | Path] = None):
        """打开目录数据库并初始化表结构。

        入参:
            db_path: 显式 SQLite 路径；None 时落到 root/factor_data/mining/trials.db。
            root: 项目根目录；None 时按当前模块路径推导。
        """
        self.root = Path(root).resolve() if root is not None else Path(__file__).resolve().parents[2]
        self.db_path = Path(db_path) if db_path is not None else (
            self.root / "factor_data" / "mining" / "trials.db"
        )
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA busy_timeout=30000")
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA foreign_keys=ON")
        self.conn.executescript(_SCHEMA)
        # 事件流水表（只增不改）单独建，旧库无需 ALTER 即可用
        self.conn.executescript(_STAGE_EVENTS_DDL)
        # ── 列级迁移：只加列不改语义，可重复执行 ──
        # 资产表此前把 AST/后端只塞在 definition_json 里，无法索引也无法核对
        # "这条资产到底由哪个引擎执行"。这里把 4 个可审计字段提升为一等列，
        # 旧库按需 ALTER，存量值由 backfill_ast.py 回填。
        asset_cols = {
            r["name"] for r in self.conn.execute("PRAGMA table_info(factor_assets)").fetchall()
        }
        for column, ddl in _ASSET_COLUMN_ADDITIONS.items():
            if column not in asset_cols:
                self.conn.execute(f"ALTER TABLE factor_assets ADD COLUMN {column} {ddl}")
        # 索引必须在补列之后建：旧库缺 backend 列时，_SCHEMA 里的索引会直接报错
        self.conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_assets_backend ON factor_assets(backend)"
        )
        run_cols = {
            r["name"] for r in self.conn.execute("PRAGMA table_info(catalog_runs)").fetchall()
        }
        if "data_snapshot_id" not in run_cols:
            self.conn.execute(
                "ALTER TABLE catalog_runs ADD COLUMN data_snapshot_id TEXT DEFAULT ''"
            )        # 旧 SQLite 唯一约束对 NULL 不去重；仅在发现旧哨兵值时迁移一次。
        needs_lineage_migration = self.conn.execute(
            """SELECT 1 FROM factor_lineage
               WHERE parent_factor_id IS NULL OR trial_id IS NULL LIMIT 1"""
        ).fetchone()
        if needs_lineage_migration:
            self.conn.execute(
                """DELETE FROM factor_lineage WHERE lineage_id NOT IN (
                       SELECT MIN(lineage_id) FROM factor_lineage
                       GROUP BY child_factor_id, relation_type,
                                COALESCE(parent_factor_id, 0),
                                parent_name, parent_fingerprint, source_fingerprint,
                                COALESCE(trial_id, 0), run_id
                   )"""
            )
            self.conn.execute(
                "UPDATE factor_lineage SET parent_factor_id = 0 "
                "WHERE parent_factor_id IS NULL"
            )
            self.conn.execute(
                "UPDATE factor_lineage SET trial_id = 0 WHERE trial_id IS NULL"
            )
        self._meta_set("schema_version", CATALOG_SCHEMA_VERSION, commit=False)
        # 迁移审计：每个目标版本只记录一次首迁时间，重复打开幂等不刷写时间戳
        self.conn.execute(
            "INSERT OR IGNORE INTO schema_migrations(version, applied_at, note) "
            "VALUES (?, ?, ?)",
            (
                CATALOG_SCHEMA_VERSION,
                _now(),
                "factor_assets 列级迁移（ast_json/ast_schema/grammar_version/"
                "backend/search_space_version）及 catalog_runs.data_snapshot_id",
            ),
        )
        self.conn.commit()

    def schema_migrations(self) -> list[dict]:
        """返回已执行的 schema 迁移记录（按版本升序），供审计脚本核对实际迁移版本。"""
        return [
            dict(row)
            for row in self.conn.execute(
                "SELECT version, applied_at, note FROM schema_migrations ORDER BY version"
            ).fetchall()
        ]

    def close(self) -> None:
        """关闭数据库连接。"""
        try:
            self.conn.close()
        except Exception:
            pass

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False

    # ── 元数据 ──

    def _meta_get(self, key: str, default=None):
        row = self.conn.execute(
            "SELECT value FROM catalog_meta WHERE key = ?", (key,)
        ).fetchone()
        if row is None:
            return default
        try:
            return json.loads(row["value"])
        except Exception:
            return row["value"]

    def _meta_set(self, key: str, value, commit: bool = True) -> None:
        self.conn.execute(
            """INSERT INTO catalog_meta(key, value, updated_at) VALUES (?, ?, ?)
               ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at""",
            (key, _json_text(value), _now()),
        )
        if commit:
            self.conn.commit()

    # ── 查询 ──

    @staticmethod
    def _row_to_asset(row: sqlite3.Row) -> dict:
        evidence = _json_load(row["evidence_json"])
        experiment_id = (
            str(evidence.get("experiment_id") or "")
            if isinstance(evidence, dict) else ""
        )
        return {
            "factor_id": row["factor_id"],
            "name": row["name"],
            "fingerprint": row["fingerprint"] or "",
            "expression_qlib": row["expr_qlib"] or "",
            "expression_duckdb": row["expr_duckdb"] or "",
            "family": row["family"] or "other",
            "sub_category": row["sub_category"] or "",
            "meaning": row["meaning"] or "",
            "source": row["source"] or "",
            "status": row["status"],
            "tier": row["tier"] or "",
            "direction": row["direction"] or "",
            "label_horizon": row["label_horizon"],
            "suggested_rebalance_days": row["suggested_rebalance_days"],
            "current_version": int(row["current_version"] or 0),
            "metrics": _json_load(row["metrics_json"]),
            "evidence": evidence,
            "experiment_id": experiment_id,
            "definition": _json_load(row["definition_json"]),
            "metadata": _json_load(row["metadata_json"]),
            "monitor": {
                "status": row["monitor_status"] or "",
                "ic_mean": row["monitor_ic_mean"],
                "icir_nw": row["monitor_icir_nw"],
                "updated_at": row["monitor_updated_at"] or "",
            },
            "source_trial_id": row["source_trial_id"],
            "panel_version": row["panel_version"] or "",
            "label_version": row["label_version"] or "",
            "source_run_id": row["source_run_id"] or "",
            "git_rev": row["git_rev"] or "",
            "data_cutoff": row["data_cutoff"] or "",
            "admitted_at": row["admitted_at"] or "",
            "retired_at": row["retired_at"] or "",
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    def get_asset(self, name: Optional[str] = None,
                  fingerprint: Optional[str] = None) -> Optional[dict]:
        """按名称或指纹读取资产。"""
        if fingerprint:
            row = self.conn.execute(
                "SELECT * FROM factor_assets WHERE fingerprint = ?", (fingerprint,)
            ).fetchone()
            if row:
                return self._row_to_asset(row)
        if name:
            row = self.conn.execute(
                "SELECT * FROM factor_assets WHERE name = ?", (name,)
            ).fetchone()
            if row:
                return self._row_to_asset(row)
        return None

    def list_assets(self, statuses: Optional[Iterable[str]] = None,
                    family: Optional[str] = None) -> List[dict]:
        """列出资产，可按状态集合和家族过滤。"""
        sql = "SELECT * FROM factor_assets WHERE 1=1"
        args: List = []
        if statuses:
            vals = [_normalize_status(s) for s in statuses]
            sql += " AND status IN (" + ",".join("?" for _ in vals) + ")"
            args.extend(vals)
        if family:
            sql += " AND family = ?"
            args.append(str(family))
        sql += " ORDER BY factor_id"
        return [self._row_to_asset(r) for r in self.conn.execute(sql, args).fetchall()]

    def _latest_run_for_fingerprint(self, fingerprint: str) -> str:
        if not fingerprint:
            return ""
        row = self.conn.execute(
            """SELECT run_id FROM catalog_run_trials
               WHERE fingerprint = ? ORDER BY created_at DESC LIMIT 1""",
            (fingerprint,),
        ).fetchone()
        return str(row["run_id"]) if row else ""

    # ── 资产写入与版本 ──

    def _insert_lineage(
        self,
        child_factor_id: int,
        *,
        relation_type: str,
        parent_factor_id: Optional[int] = None,
        parent_name: str = "",
        parent_fingerprint: str = "",
        source_fingerprint: str = "",
        trial_id: Optional[int] = None,
        run_id: str = "",
        panel_version: str = "",
        label_version: str = "",
        git_rev: str = "",
        data_cutoff: str = "",
        evidence: Optional[dict] = None,
    ) -> None:
        parent_id_value = int(parent_factor_id) if parent_factor_id is not None else 0
        trial_id_value = int(trial_id) if trial_id is not None else 0
        self.conn.execute(
            """INSERT OR IGNORE INTO factor_lineage(
                child_factor_id, parent_factor_id, relation_type, parent_name,
                parent_fingerprint, source_fingerprint, trial_id, run_id,
                panel_version, label_version, git_rev, data_cutoff,
                evidence_json, created_at
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                int(child_factor_id), parent_id_value, relation_type, parent_name or "",
                parent_fingerprint or "", source_fingerprint or "", trial_id_value, run_id or "",
                panel_version or "", label_version or "", git_rev or "", data_cutoff or "",
                _json_text(evidence or {}), _now(),
            ),
        )

    def _upsert_asset(
        self,
        raw: dict,
        *,
        status: str,
        section: str,
        change_reason: str,
        run_id: str = "",
        manifest: Optional[dict] = None,
        protect_risk: bool = True,
        authoritative_status: bool = True,
        commit: bool = True,
    ) -> Optional[dict]:
        """写入单个资产；语义未变化时不产生新版本。"""
        if not isinstance(raw, dict):
            return None
        qlib_expr, duckdb_expr = _extract_expression(raw)
        fp = _fingerprint_from_raw(raw, qlib_expr)
        name = str(raw.get("name") or "").strip()
        if not name and fp:
            name = "M_" + fp[:8].upper()
        if not name:
            return None

        existing = self.get_asset(name=name, fingerprint=fp or None)
        if existing and fp and not existing.get("fingerprint"):
            fp = existing.get("fingerprint") or fp
        status_norm = _normalize_status(status)
        metadata = dict(existing.get("metadata") or {}) if existing else {}
        entries = dict(metadata.get("entries") or {})
        entries[section] = raw
        metadata["entries"] = entries

        if existing:
            if protect_risk and existing["status"] == "risk_staged" and status_norm != "risk_staged":
                status_norm = "risk_staged"
                if section in ("retired", "rejected", "watchlist"):
                    metadata["alpha_pool_state"] = "retired" if section == "retired" else section
            elif not authoritative_status:
                status_norm = existing["status"]

        definition = _merge_definition(
            existing.get("definition") if existing else {}, raw, section
        )
        metrics = _metrics_from(raw, existing.get("metrics") if existing else None)
        evidence = _evidence_from(raw, existing.get("evidence") if existing else None)
        definition_expr, definition_duckdb = _extract_expression(definition)
        qlib_expr = qlib_expr or definition_expr
        duckdb_expr = duckdb_expr or definition_duckdb
        if not fp:
            fp = _fingerprint_from_raw(definition, qlib_expr)

        family = _normalize_family(raw, existing.get("family", "") if existing else "")
        if family == "other" and existing:
            family = existing.get("family") or family
        sub_category = str(
            raw.get("sub_category")
            or (existing or {}).get("sub_category")
            or (definition or {}).get("sub_category")
            or metadata.get("sub_category")
            or ""
        )
        meaning = str(
            raw.get("meaning")
            or (definition or {}).get("meaning")
            or (existing or {}).get("meaning")
            or ""
        )
        tier = str(
            raw.get("tier")
            or (existing or {}).get("tier")
            or evidence.get("tier")
            or ""
        )
        from qlworks.evaluation.factor_stats import _factor_direction_metadata

        resolved_direction = _factor_direction_metadata(raw)
        if resolved_direction is None:
            if _has_direction_metadata(raw):
                resolved_direction = ""
            elif existing:
                resolved_direction = _factor_direction_metadata(
                    {"direction": existing.get("direction")}
                ) or ""
            else:
                resolved_direction = ""
        direction = str(resolved_direction or "")
        if status_norm == "admitted" and direction not in ("positive", "negative"):
            raise ValueError(
                f"admitted 资产缺少合法预评估方向: {name or fp or '<unknown>'}"
            )
        horizon = raw.get("label_horizon")
        if horizon is None:
            horizon = (raw.get("mining_meta") or {}).get("label_horizon")
        if horizon is None and existing:
            horizon = existing.get("label_horizon")
        try:
            horizon = int(horizon) if horizon is not None else None
        except (TypeError, ValueError):
            horizon = None
        suggested = raw.get("suggested_rebalance_days")
        if suggested is None:
            suggested = ((raw.get("horizon_profile") or {}).get("suggested_rebalance_days"))
        if suggested is None and existing:
            suggested = existing.get("suggested_rebalance_days")
        try:
            suggested = int(suggested) if suggested is not None else None
        except (TypeError, ValueError):
            suggested = None

        trial = _trial_lookup(self.conn, fp)
        trial_id = int(trial["trial_id"]) if trial and trial.get("trial_id") is not None else None
        panel_version = (
            str((trial or {}).get("panel_version") or "")
            or str((manifest or {}).get("panel_version") or "")
            or str((existing or {}).get("panel_version") or "")
        )
        label_version = (
            str((trial or {}).get("label_version") or "")
            or str((existing or {}).get("label_version") or "")
        )
        effective_run_id = str(run_id or "") or self._latest_run_for_fingerprint(fp)
        if not effective_run_id and existing:
            effective_run_id = str(existing.get("source_run_id") or "")
        git_rev = str((manifest or {}).get("git_rev") or (existing or {}).get("git_rev") or "")
        data_cutoff = str(
            (manifest or {}).get("data_cutoff") or (existing or {}).get("data_cutoff") or ""
        )
        if effective_run_id:
            run_row = self.conn.execute(
                "SELECT * FROM catalog_runs WHERE run_id = ?", (effective_run_id,)
            ).fetchone()
            if run_row is not None:
                run_manifest = _json_load(run_row["manifest_json"])
                git_rev = git_rev or str(
                    run_row["git_rev"] or run_manifest.get("git_rev") or ""
                )
                data_cutoff = data_cutoff or str(
                    run_row["data_cutoff"] or run_manifest.get("data_cutoff") or ""
                )
                panel_version = panel_version or str(run_row["panel_version"] or "")
                label_version = label_version or str(run_row["label_version"] or "")
        admitted_at = str(
            raw.get("admitted_at")
            or (existing or {}).get("admitted_at")
            or evidence.get("admitted_at")
            or ""
        )
        retired_at = str(
            raw.get("retired_at")
            or (existing or {}).get("retired_at")
            or evidence.get("retired_at")
            or ""
        )
        if status_norm == "admitted" and not admitted_at:
            admitted_at = _now()
        if status_norm == "retired" and not retired_at:
            retired_at = _now()
        source = str(raw.get("ref") or raw.get("data_source") or (existing or {}).get("source") or "unknown")
        if section.startswith("risk") or status_norm == "risk_staged":
            source = "mining_risk"
        elif raw.get("mining_meta") or str(name).startswith("M_"):
            source = "mining"

        experiment_id = str(
            raw.get("experiment_id")
            or (raw.get("mining_meta") or {}).get("experiment_id")
            or evidence.get("experiment_id")
            or ""
        )
        semantic = {
            "name": name,
            "fingerprint": fp or "",
            "expression_qlib": qlib_expr,
            "expression_duckdb": duckdb_expr,
            "family": family,
            "sub_category": sub_category,
            "meaning": meaning,
            "source": source,
            "status": status_norm,
            "tier": tier,
            "direction": direction,
            "label_horizon": horizon,
            "suggested_rebalance_days": suggested,
            "metrics": metrics,
            "evidence": evidence,
            "definition": definition,
            "metadata": metadata,
            "panel_version": panel_version,
            "label_version": label_version,
            "experiment_id": experiment_id,
        }
        # 四列 AST 元数据提前派生：即便 content_hash 未变（语义未变），也要借本次 upsert 补齐
        # 新加的 AST/backend 列，避免旧资产永远补不上 AST 快照。
        asset_ast_json, asset_ast_schema, asset_grammar_version, asset_backend = (
            _ast_columns(definition, qlib_expr)
        )
        asset_space = str(
            (trial or {}).get("search_space_version")
            or (definition or {}).get("search_space_version")
            or (existing or {}).get("search_space_version")
            or ""
        )
        if not asset_space:
            try:
                from qlworks.mining import grammar as G

                asset_space = G.search_space_version()
            except Exception:  # noqa: BLE001 计算失败留空由账本回填
                asset_space = ""

        content_hash = _sha1_text(_json_text(semantic))
        if existing and existing.get("current_version", 0) > 0:
            row = self.conn.execute(
                "SELECT content_hash FROM factor_assets WHERE factor_id = ?",
                (existing["factor_id"],),
            ).fetchone()
            if row and row["content_hash"] == content_hash:
                self.conn.execute(
                    """UPDATE factor_assets SET
                        ast_json=CASE WHEN COALESCE(ast_json,'')='' THEN ? ELSE ast_json END,
                        ast_schema=CASE WHEN COALESCE(ast_schema,'')='' THEN ? ELSE ast_schema END,
                        grammar_version=CASE WHEN COALESCE(grammar_version,'')=''
                            THEN ? ELSE grammar_version END,
                        backend=CASE WHEN COALESCE(backend,'')='' THEN ? ELSE backend END,
                        search_space_version=COALESCE(NULLIF(search_space_version,''), ?)
                       WHERE factor_id=?""",
                    (
                        asset_ast_json, asset_ast_schema, asset_grammar_version,
                        asset_backend, asset_space, int(existing["factor_id"]),
                    ),
                )
                if commit:
                    self.conn.commit()
                return self.get_asset(name=name) or existing

        now = _now()
        version = int((existing or {}).get("current_version", 0)) + 1 if existing else 1
        snapshot = {
            **semantic,
            "version": version,
            "change_reason": change_reason,
            "run_id": effective_run_id,
            "git_rev": git_rev,
            "data_cutoff": data_cutoff,
            "moment": now,
        }
        if existing:
            factor_id = int(existing["factor_id"])
            self.conn.execute(
                """UPDATE factor_assets SET
                    fingerprint=?, expr_qlib=?, expr_duckdb=?, family=?, sub_category=?,
                    meaning=?, source=?, status=?, tier=?, direction=?, label_horizon=?,
                    suggested_rebalance_days=?, current_version=?, content_hash=?,
                    source_trial_id=?, panel_version=?, label_version=?, source_run_id=?,
                    git_rev=?, data_cutoff=?, metrics_json=?, evidence_json=?,
                    definition_json=?, metadata_json=?, admitted_at=?, retired_at=?,
                    ast_json=?, ast_schema=?, grammar_version=?, backend=?,
                    search_space_version=?, updated_at=?
                   WHERE factor_id=?""",
                (
                    fp or None, qlib_expr, duckdb_expr, family, sub_category,
                    meaning, source, status_norm, tier, direction, horizon,
                    suggested, version, content_hash, trial_id, panel_version,
                    label_version, effective_run_id, git_rev, data_cutoff,
                    _json_text(metrics), _json_text(evidence), _json_text(definition),
                    _json_text(metadata), admitted_at, retired_at,
                    asset_ast_json, asset_ast_schema, asset_grammar_version,
                    asset_backend, asset_space, now, factor_id,
                ),
            )
        else:
            cur = self.conn.execute(
                """INSERT INTO factor_assets(
                    name, fingerprint, expr_qlib, expr_duckdb, family, sub_category,
                    meaning, source, status, tier, direction, label_horizon,
                    suggested_rebalance_days, current_version, content_hash,
                    source_trial_id, panel_version, label_version, source_run_id,
                    git_rev, data_cutoff, metrics_json, evidence_json,
                    definition_json, metadata_json, admitted_at, retired_at,
                    ast_json, ast_schema, grammar_version, backend,
                    search_space_version, created_at, updated_at
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    name, fp or None, qlib_expr, duckdb_expr, family, sub_category,
                    meaning, source, status_norm, tier, direction, horizon,
                    suggested, version, content_hash, trial_id, panel_version,
                    label_version, effective_run_id, git_rev, data_cutoff,
                    _json_text(metrics), _json_text(evidence), _json_text(definition),
                    _json_text(metadata), admitted_at, retired_at,
                    asset_ast_json, asset_ast_schema, asset_grammar_version,
                    asset_backend, asset_space, now, now,
                ),
            )
            factor_id = int(cur.lastrowid)

        self.conn.execute(
            """INSERT INTO factor_versions(
                factor_id, version, content_hash, status, tier, direction,
                snapshot_json, change_reason, run_id, git_rev, data_cutoff,
                panel_version, label_version, source_fingerprint, trial_id, created_at
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                factor_id, version, content_hash, status_norm, tier, direction,
                _json_text(snapshot), change_reason or "", effective_run_id,
                git_rev, data_cutoff, panel_version, label_version, fp or "",
                trial_id, now,
            ),
        )

        if fp:
            self._insert_lineage(
                factor_id,
                relation_type="source_trial" if trial_id else "source_fingerprint",
                source_fingerprint=fp,
                trial_id=trial_id,
                run_id=effective_run_id,
                panel_version=panel_version,
                label_version=label_version,
                git_rev=git_rev,
                data_cutoff=data_cutoff,
                evidence={"verdict": (trial or {}).get("verdict", "")},
            )
        if trial:
            parents = [
                p.strip() for p in re.split(r"[,;\s]+", str(trial.get("parent_ids") or ""))
                if p.strip()
            ]
            for parent_fp in parents:
                parent_asset = self.get_asset(fingerprint=parent_fp)
                parent_name = parent_asset["name"] if parent_asset else (
                    "M_" + parent_fp[:8].upper()
                )
                self._insert_lineage(
                    factor_id,
                    relation_type="parent_expression",
                    parent_factor_id=parent_asset["factor_id"] if parent_asset else None,
                    parent_name=parent_name,
                    parent_fingerprint=parent_fp,
                    source_fingerprint=fp or "",
                    trial_id=trial_id,
                    run_id=effective_run_id,
                    panel_version=panel_version,
                    label_version=label_version,
                    git_rev=git_rev,
                    data_cutoff=data_cutoff,
                )
        if commit:
            self.conn.commit()
        return self.get_asset(name=name)

    def _validated_factor_direction(self, asset: dict) -> str:
        """校验已准入资产的方向元数据并返回规范化方向。"""
        from qlworks.evaluation.factor_stats import _factor_direction_metadata

        name = str((asset or {}).get("name") or "")
        if (asset or {}).get("status") != "admitted":
            raise ValueError(f"导出 factors 要求资产状态为 admitted: {name}")
        raw = self._entry_for(asset, ("admitted", "factors"))
        raw_direction = None
        if isinstance(raw, dict) and _has_direction_metadata(raw):
            raw_direction = _factor_direction_metadata(raw)
            if raw_direction is None:
                raise ValueError(f"admitted 资产方向元数据非法或冲突: {name}")
        asset_direction = _factor_direction_metadata(
            {"direction": (asset or {}).get("direction")}
        )
        if raw_direction and asset_direction and raw_direction != asset_direction:
            raise ValueError(f"admitted 资产方向元数据冲突: {name}")
        direction = raw_direction or asset_direction
        if direction not in ("positive", "negative"):
            raise ValueError(f"admitted 资产缺少合法预评估方向: {name}")
        return str(direction)

    def _assert_admitted_assets_valid(self) -> None:
        """确认目录内所有 admitted 资产方向均合法，用于同步提交前 fail-closed。"""
        for asset in self.list_assets(statuses=("admitted",)):
            self._validated_factor_direction(asset)

    # ── 各来源同步 ──

    def sync_candidate_pool(
        self,
        pool: dict,
        *,
        change_reason: str = "candidate_pool_sync",
        run_id: str = "",
        manifest: Optional[dict] = None,
    ) -> None:
        """把候选池四个区段同步到资产目录。"""
        try:
            from qlworks.evaluation.factor_stats import (
                _validate_candidate_pool_directions,
            )

            _validate_candidate_pool_directions(pool)
            self._meta_set("candidate_pool_meta", pool.get("_meta") or {}, commit=False)
            if "version" in pool:
                self._meta_set("candidate_pool_compat_version", pool.get("version"), commit=False)
            for section, status in (
                ("factors", "admitted"),
                ("watchlist", "watch"),
                ("rejected", "rejected"),
                ("retired", "retired"),
            ):
                for raw in pool.get(section) or []:
                    self._upsert_asset(
                        raw,
                        status=status,
                        section=section,
                        change_reason=change_reason,
                        run_id=run_id,
                        manifest=manifest,
                        protect_risk=True,
                        authoritative_status=True,
                        commit=False,
                    )
            self._assert_admitted_assets_valid()
            self.conn.commit()
        except Exception:
            self.conn.rollback()
            raise
        # 入池状态变化后自动刷新按周期拆分的干净因子集合
        try:
            self.export_admitted_factor_sets()
        except ValueError:
            raise
        except Exception:
            pass

    def sync_factor_members(
        self,
        members: Sequence[dict],
        *,
        change_reason: str = "factor_set_sync",
        run_id: str = "",
        manifest: Optional[dict] = None,
    ) -> None:
        """登记训练因子集合成员；不改变已存在的准入/风控状态。"""
        for raw in members or []:
            if not isinstance(raw, dict) or not raw.get("name"):
                continue
            self._upsert_asset(
                raw,
                status="selected",
                section="factor_set",
                change_reason=change_reason,
                run_id=run_id,
                manifest=manifest,
                protect_risk=True,
                authoritative_status=False,
                commit=False,
            )
        self.conn.commit()

    def sync_risk_candidates(
        self,
        data: dict,
        *,
        change_reason: str = "risk_pool_sync",
        run_id: str = "",
        manifest: Optional[dict] = None,
    ) -> None:
        """把风控备选池同步到资产目录。"""
        self._meta_set("risk_candidates_updated_at", data.get("updated_at") or _now(), commit=False)
        for raw in data.get("factors") or []:
            self._upsert_asset(
                raw,
                status="risk_staged",
                section="risk",
                change_reason=change_reason,
                run_id=run_id,
                manifest=manifest,
                protect_risk=True,
                authoritative_status=True,
                commit=False,
            )
        self.conn.commit()

    def sync_admitted_archive(
        self,
        data: dict,
        *,
        change_reason: str = "admitted_archive_sync",
        run_id: str = "",
        manifest: Optional[dict] = None,
        reactivate_retired: bool = False,
        changed_names: Optional[Iterable[str]] = None,
    ) -> None:
        """把 mining_admitted 存档同步为定义与版本血缘。"""
        try:
            header = {k: v for k, v in (data or {}).items() if k != "factors"}
            header["description"] = _ADMITTED_DESCRIPTION
            header["note"] = _ADMITTED_NOTE
            if header:
                self._meta_set("admitted_archive_header", header, commit=False)
            changed = set(changed_names) if changed_names is not None else None
            for raw in (data or {}).get("factors") or []:
                qlib_expr, _ = _extract_expression(raw)
                fp = _fingerprint_from_raw(raw, qlib_expr)
                name = str(raw.get("name") or ("M_" + fp[:8].upper() if fp else "")).strip()
                if changed is not None and name not in changed:
                    continue
                existing = self.get_asset(name=name, fingerprint=fp or None)
                raw_status = _normalize_status(raw.get("status"))
                if existing:
                    if raw_status == "retired":
                        # 只有已入池/已计算资产才因存档退役而退役；watch/rejected/risk 保持现状态。
                        target = "retired" if existing["status"] in ("admitted", "computed") else existing["status"]
                    elif reactivate_retired and raw_status == "admitted" and existing["status"] == "retired":
                        target = "admitted"
                    elif existing["status"] in ("admitted", "computed"):
                        target = "admitted"
                    else:
                        # 存档只补充定义，不允许绕过准入通道把 watch/rejected/risk 改为 admitted。
                        target = existing["status"]
                else:
                    target = raw_status
                self._upsert_asset(
                    raw,
                    status=target,
                    section="admitted",
                    change_reason=change_reason,
                    run_id=run_id,
                    manifest=manifest,
                    protect_risk=True,
                    authoritative_status=True,
                    commit=False,
                )
            self._assert_admitted_assets_valid()
            self.conn.commit()
        except Exception:
            self.conn.rollback()
            raise

    def upsert_admitted_entries(
        self,
        entries: Sequence[dict],
        *,
        status: str = "admitted",
        evidence: Optional[Dict[str, dict]] = None,
        reactivate_retired: bool = False,
        run_id: str = "",
    ) -> dict:
        """按旧 bridge.upsert_admitted 语义更新存档，并返回投影数据。"""
        archive = self.export_admitted_archive()
        factors = list(archive.get("factors") or [])
        by_fp = {
            (f.get("mining_meta") or {}).get("fingerprint"): i
            for i, f in enumerate(factors)
            if (f.get("mining_meta") or {}).get("fingerprint")
        }
        ev = evidence or {}
        changed_names: list[str] = []
        for entry in entries or []:
            meta = entry.get("mining_meta") or {}
            fp = meta.get("fingerprint")
            if not fp:
                continue
            name = str(entry.get("name") or "")
            extra_ev = ev.get(fp) or {}
            if fp in by_fp:
                cur = factors[by_fp[fp]]
                name = str(cur.get("name") or name)
                cur.setdefault("mining_meta", {}).update(meta)
                if extra_ev:
                    cur["mining_meta"].setdefault("deep_evidence", {}).update(extra_ev)
                if cur.get("status") != "retired" or reactivate_retired:
                    cur["status"] = status
            else:
                item = dict(entry)
                item["status"] = status
                if extra_ev:
                    item.setdefault("mining_meta", {})["deep_evidence"] = dict(extra_ev)
                factors.append(item)
                by_fp[fp] = len(factors) - 1
            if name:
                changed_names.append(name)
        archive["factors"] = factors
        self.sync_admitted_archive(
            archive,
            change_reason="admitted_upsert",
            run_id=run_id,
            reactivate_retired=reactivate_retired,
            changed_names=changed_names,
        )
        return archive

    # ── 兼容投影导出 ──

    def _entry_for(self, asset: dict, sections: Sequence[str]) -> Optional[dict]:
        entries = (asset.get("metadata") or {}).get("entries") or {}
        for section in sections:
            value = entries.get(section)
            if isinstance(value, dict):
                return dict(value)
        return None

    def _candidate_entry(self, asset: dict, section: str) -> dict:
        from qlworks.evaluation.factor_stats import (
            _factor_direction_metadata,
            _validate_admitted_direction_traceability,
        )

        raw = self._entry_for(asset, (section, "factors"))
        admitted = asset.get("status") == "admitted" or section == "factors"
        direction = (
            self._validated_factor_direction(asset)
            if admitted else
            (_factor_direction_metadata({"direction": asset.get("direction")}) or "")
        )
        if raw is not None:
            entry = dict(raw)
            if admitted:
                entry_direction, _ = _validate_admitted_direction_traceability(entry)
                if entry_direction != direction:
                    raise ValueError(
                        "admitted 资产候选池方向与目录方向冲突: "
                        + str(asset.get("name") or "")
                    )
                entry["direction"] = direction
                entry["expected_direction"] = direction
            return entry
        if admitted:
            raise ValueError(
                "admitted 资产缺少候选池方向溯源元数据"
                "（expected_direction/direction_source）: "
                + str(asset.get("name") or "")
            )
        metrics = asset.get("metrics") or {}
        definition = asset.get("definition") or {}
        entry = {
            "name": asset["name"],
            "tier": asset.get("tier") or "",
            "category": asset.get("family") or "",
            "sub_category": asset.get("sub_category") or "",
            "meaning": asset.get("meaning") or "",
            "direction": direction or "",
            "latest_icir": metrics.get("icir_nw", metrics.get("latest_icir", 0)),
            "label_horizon": asset.get("label_horizon"),
            "suggested_rebalance_days": asset.get("suggested_rebalance_days"),
            "horizon_profile": definition.get("horizon_profile") or {},
            "admitted_at": asset.get("admitted_at") or "",
            "status": "admitted" if section == "factors" else section,
            "_metrics": metrics,
            "_screening": asset.get("evidence") or {},
        }
        return entry

    def export_candidate_pool(self, thresholds: Optional[dict] = None) -> dict:
        """从目录生成 candidate_pool.json 兼容结构。"""
        assets = self.list_assets()
        factors, watchlist, rejected, retired = [], [], [], []
        for asset in assets:
            status = asset["status"]
            if status == "admitted":
                factors.append(self._candidate_entry(asset, "factors"))
            elif status == "watch":
                watchlist.append(self._candidate_entry(asset, "watchlist"))
            elif status == "rejected":
                rejected.append(self._candidate_entry(asset, "rejected"))
            elif status == "retired":
                retired.append(self._candidate_entry(asset, "retired"))
            elif status == "risk_staged":
                meta = asset.get("metadata") or {}
                if meta.get("alpha_pool_state") == "retired" or meta.get("entries", {}).get("retired"):
                    retired.append(self._candidate_entry(asset, "retired"))

        factors.sort(
            key=lambda e: (
                str(e.get("category", "")),
                -abs(float(e.get("latest_icir", 0) or 0)),
            )
        )
        retired.sort(key=lambda e: (
            str(e.get("retired_at") or ""),
            str(e.get("name") or ""),
        ))
        stored_meta = self._meta_get("candidate_pool_meta", {}) or {}
        if isinstance(stored_meta, dict) and stored_meta:
            meta = dict(stored_meta)
        else:
            meta = {
                "version": "2.0",
                "set_version": "v1",
                "description": (
                    "多因子准入候选池（Alpha Book）由统一资产目录生成，"
                    "原始文件仅作下游兼容投影"
                ),
                "updated_at": _now(),
                "admit_thresholds": dict(thresholds or {}),
            }
        # [口径修正] rejected 按确定性主失败原因互斥分区（corr > marginal > direction > other）：
        # 多关同败只计入首个失败项，skipped/无检查记录归入 other，保证
        # rejected_corr + rejected_marginal + rejected_direction + rejected_other == rejected_total。
        from .evaluation.candidate_pool import rejected_stats_breakdown

        stats = {
            "total_candidates": len(factors) + len(rejected) + len(watchlist),
            "admitted": len(factors),
            **rejected_stats_breakdown(rejected),
            "watchlisted": len(watchlist),
            "retired": len(retired),
        }
        out = {
            "updated_at": meta.get("updated_at") or _now(),
            "rejected": rejected,
            "factors": factors,
            "_meta": meta,
            "stats": stats,
            "retired": retired,
            "watchlist": watchlist,
        }
        compat_version = self._meta_get("candidate_pool_compat_version")
        if compat_version:
            out["version"] = compat_version
        return out

    def export_risk_candidates(self) -> dict:
        """从目录生成 mining_risk_candidates.json 兼容结构。"""
        factors = []
        for asset in self.list_assets(statuses=("risk_staged",)):
            raw = self._entry_for(asset, ("risk",))
            if raw is None:
                metrics = asset.get("metrics") or {}
                raw = {
                    "name": asset["name"],
                    "expression": asset["expression_qlib"],
                    "family": "risk",
                    "label_horizon": asset.get("label_horizon"),
                    "ic_mean": metrics.get("ic_mean"),
                    "icir_nw": metrics.get("icir_nw", metrics.get("latest_icir")),
                    "note": "风控备选：risk 家族资产，不参与 Alpha 配权",
                }
            factors.append(raw)
        return {
            "updated_at": self._meta_get("risk_candidates_updated_at", _now()),
            "factors": factors,
        }

    def export_admitted_archive(self, *, active_only: bool = False) -> dict:
        """从目录生成 mining_admitted.yaml 兼容结构（归档兼容投影）。

        入参:
            active_only: True 时只导出 status=admitted 的因子（生成 active 版投影，
                供需要"只看当前在池"的调用方使用）；False 保留 retired 条目以便追溯定义。
        出参:
            YAML 兼容 dict；训练/下游请改用 export_admitted_factor_sets 的干净清单。
        """
        header = dict(self._meta_get("admitted_archive_header", {}) or {})
        # description/note 是投影职责说明，始终用当前常量（旧登记档里的历史文案不再生效），
        # 避免归档 YAML 头部继续误导为"权威定义源"。
        header.pop("description", None)
        header.pop("note", None)
        factors = []
        for asset in self.list_assets():
            raw = self._entry_for(asset, ("admitted",))
            if raw is None:
                continue
            if active_only and asset["status"] != "admitted":
                continue
            item = dict(raw)
            if asset["status"] == "admitted":
                direction = self._validated_factor_direction(asset)
                item["status"] = "admitted"
                if not _has_direction_metadata(item):
                    item["direction"] = direction
                    item["expected_direction"] = direction
                    item["logic"] = {"expected_direction": direction}
            else:
                item["status"] = "retired"
            factors.append(item)
        out = {
            "strategy_name": header.pop("strategy_name", "mining_admitted"),
            "factors": factors,
            "strategy_name_cn": header.pop("strategy_name_cn", "自动挖掘已入池因子存档"),
            "description": header.pop(
                "description",
                _ADMITTED_DESCRIPTION,
            ),
            "note": header.pop(
                "note",
                _ADMITTED_NOTE,
            ),
        }
        out.update(header)
        if active_only:
            out["active_only"] = True
            out["description"] = (
                "【归档兼容投影·active 版】仅含 status=admitted 的因子定义；"
                "训练与下游仍以 factor_data/factor_sets/mining_admitted_h<horizon>.json 为准。"
            )
        return out

    # ── 投影与对账 ──

    def export_admitted_factor_sets(self, root: Optional[str | Path] = None) -> Dict[str, str]:
        """按 label_horizon 导出干净的入池因子集合文件（供展示与训练）。

        入参:
            root: 项目根目录；None 时使用 self.root。
        出参:
            {文件名: 内容 sha1}，仅含本次写入的周期文件。
        说明:
            事实源为 factor_assets[status='admitted']，每个周期一个文件
            factor_data/factor_sets/mining_admitted_h<horizon>.json；
            已无入池因子的旧周期文件与旧合并文件 mining_admitted_v1.json 会被清理。
            由 sync_candidate_pool / sync_projections 自动触发，新入池因子落库后
            对应周期清单即时更新。
        """
        base = Path(root).resolve() if root is not None else self.root
        admitted_assets = self.list_assets(statuses=("admitted",))
        admitted_directions = {
            str(asset.get("name") or ""): self._validated_factor_direction(asset)
            for asset in admitted_assets
        }
        out_dir = base / "factor_data" / "factor_sets"
        out_dir.mkdir(parents=True, exist_ok=True)

        # 入池审计登记档（由 scripts/mining/audit_admitted_factors.py 增量维护）：
        # 存在时仅导出 pre_cutoff_gate_pass=True 的因子，并把 OOS 等审计摘要写入条目；
        # 登记档不存在（如临时目录/测试根）时保持旧口径全量导出并标注未审计。
        audit_path = base / "factor_data" / "reports" / "admitted_audit" / "factor_audit_registry.json"
        audit_doc: Optional[dict] = None
        audit_map: Dict[str, dict] = {}
        if audit_path.exists():
            try:
                audit_doc = json.loads(audit_path.read_text(encoding="utf-8"))
                audit_map = audit_doc.get("factors") or {}
            except (OSError, ValueError):
                audit_doc = None
                audit_map = {}
        audit_active = audit_doc is not None
        audit_skipped: List[dict] = []

        groups: Dict[str, List[dict]] = {}
        for asset in admitted_assets:
            horizon = asset.get("label_horizon")
            if horizon is None:
                horizon = asset.get("suggested_rebalance_days")
            if isinstance(horizon, (int, float)) and not isinstance(horizon, bool):
                key = f"h{int(round(horizon))}"
            elif isinstance(horizon, str) and horizon.strip().isdigit():
                key = f"h{int(horizon.strip())}"
            else:
                key = "unknown"
            groups.setdefault(key, []).append(asset)

        now = _now()
        written: Dict[str, str] = {}
        for key, assets in sorted(groups.items()):
            items = []
            for asset in assets:
                audit_summary: Optional[dict] = None
                if audit_active:
                    entry = audit_map.get(asset["name"])
                    if not entry:
                        audit_skipped.append({
                            "name": asset["name"], "horizon": key,
                            "reason": "未审计（尚无登记档记录）",
                        })
                        continue
                    if not entry.get("pre_cutoff_gate_pass"):
                        er = entry.get("exposure") or {}
                        hmg = entry.get("homogeneity") or {}
                        audit_skipped.append({
                            "name": asset["name"], "horizon": key,
                            "reason": "审计门未通过（价格暴露/正交/同质红线）",
                            "price_r2": er.get("price_r2"),
                            "indmv_keep": er.get("indmv_keep"),
                            "max_abs_corr": hmg.get("max_abs_corr"),
                        })
                        continue
                    er = entry.get("exposure") or {}
                    oosr = entry.get("oos") or {}
                    hmg = entry.get("homogeneity") or {}
                    verd = entry.get("verdict") or {}
                    audit_summary = {
                        "status": verd.get("status") or "通过",
                        "pre_cutoff_gate_pass": True,
                        "price_ok": er.get("price_fail") is False,
                        "price_r2": er.get("price_r2"),
                        "resid_keep": er.get("resid_keep"),
                        "orthogonality_ok": er.get("indmv_fail") is False,
                        "indmv_keep": er.get("indmv_keep"),
                        "homogeneity_level": hmg.get("level"),
                        "max_abs_corr": hmg.get("max_abs_corr"),
                        "oos_status": entry.get("oos_status") or oosr.get("status"),
                        "oos_ic": oosr.get("ic_oos"),
                        "oos_icir_nw": oosr.get("icir_nw_oos"),
                        "oos_t_nw": oosr.get("t_nw_oos"),
                        "oos_decay": oosr.get("decay"),
                        "red_flags": verd.get("red_flags") or [],
                        "warn_flags": verd.get("warn_flags") or [],
                        "audited_at": entry.get("audited_at"),
                    }
                metrics = asset.get("metrics") or {}
                definition = asset.get("definition") or {}
                expression = definition.get("expression") or {}
                qlib_expr = asset.get("expression_qlib") or (
                    expression.get("qlib") if isinstance(expression, dict) else ""
                ) or ""
                icir = metrics.get("icir_nw", metrics.get("latest_icir"))
                item = {
                    "name": asset["name"],
                    "category": asset.get("family") or "",
                    "status": "admitted",
                    "tier": asset.get("tier") or "",
                    "direction": admitted_directions.get(
                        str(asset.get("name") or ""), ""
                    ),
                    "label_horizon": asset.get("label_horizon"),
                    "suggested_rebalance_days": asset.get("suggested_rebalance_days"),
                    "latest_icir": icir,
                    "expression": qlib_expr,
                    "meaning": asset.get("meaning") or "",
                    "admitted_at": asset.get("admitted_at") or "",
                    "_metrics": {
                        "ic_mean": metrics.get("ic_mean"),
                        "icir_nw": metrics.get("icir_nw"),
                    },
                }
                if audit_summary is not None:
                    item["audit"] = audit_summary
                items.append(item)
            if not items:
                continue
            def _sort_key(f: dict) -> tuple:
                try:
                    score = -abs(float(f.get("latest_icir") or 0))
                except (TypeError, ValueError):
                    score = 0.0
                return (str(f["category"]), score)

            items.sort(key=_sort_key)
            payload = {
                "_meta": {
                    "set_version": f"mining_admitted_{key}",
                    "horizon": key,
                    "count": len(items),
                    "updated_at": now,
                    "source": "factor_data/mining/trials.db -> factor_assets[status='admitted']",
                    "audited_only": bool(audit_active),
                    "audit_registry_updated_at": (audit_doc or {}).get("_meta", {}).get("updated_at") if audit_active else None,
                    "audit_registry_oos_end": (audit_doc or {}).get("_meta", {}).get("oos_end") if audit_active else None,
                    "audit_skipped": [x for x in audit_skipped if x.get("horizon") == key] if audit_active else [],
                    "note": (
                        "仅包含对应周期已入 Alpha 候选池（admitted）且通过 2023 前自动审计的因子；"
                        "2023+ OOS 结果仅作监测字段（audit.oos_status），不参与过滤；自动生成/更新"
                        if audit_active else
                        "仅包含对应周期已入 Alpha 候选池（admitted）的因子（未发现审计登记档，未过滤）；自动生成/更新"
                    ),
                },
                "factors": items,
            }
            path = out_dir / f"mining_admitted_{key}.json"
            written[path.name] = _atomic_json_file(path, payload)

        keep = set(written)
        for p in out_dir.glob("mining_admitted_h*.json"):
            if p.name not in keep:
                try:
                    p.unlink()
                except OSError:
                    pass
        legacy = out_dir / "mining_admitted_v1.json"
        if legacy.exists():
            try:
                legacy.unlink()
            except OSError:
                pass
        return written

    def _record_projection(self, kind: str, path: Path, sha1: str) -> None:
        self.conn.execute(
            """INSERT INTO projection_state(kind, path, content_sha1, source_version, synced_at)
               VALUES (?, ?, ?, ?, ?)
               ON CONFLICT(kind) DO UPDATE SET
                   path=excluded.path, content_sha1=excluded.content_sha1,
                   source_version=excluded.source_version, synced_at=excluded.synced_at""",
            (kind, str(path), sha1, CATALOG_SCHEMA_VERSION, _now()),
        )
        self.conn.commit()

    def record_projection(self, kind: str, path: Path) -> str:
        """登记外部已写投影文件的内容摘要。"""
        try:
            sha1 = hashlib.sha1(Path(path).read_bytes()).hexdigest()[:16]
        except OSError:
            sha1 = ""
        self._record_projection(kind, Path(path), sha1)
        return sha1

    def sync_registry_meta(self, root: Optional[str | Path] = None) -> Dict[str, object]:
        """按实际 factor_assets 重建 registry.json 的 factors/family_map 并刷新 meta。

        入参:
            root: 项目根目录；None 时使用 self.root。
        出参:
            {"path": 文件路径, "meta": 新 meta}；registry.json 不存在时 meta 为空。
        说明:
            以统一资产目录 factor_assets 为唯一事实源：保留既有同 name 条目的评测字段，
            重建 factors 列表与 family_map 分组，并同步刷新 meta 计数与更新时间，
            确保 meta / factors / family_map 三处口径一致；若 registry.json 不存在则按需创建。
        """
        base = Path(root).resolve() if root is not None else self.root
        reg_path = base / "factor_data" / "registry" / "registry.json"
        from .core.factor_registry import reconcile_registry_entries

        if reg_path.exists():
            registry = json.loads(reg_path.read_text(encoding="utf-8")) or {}
            if not isinstance(registry, dict):
                registry = {}
        else:
            registry = {}
        registry.setdefault(
            "meta",
            {"description": "Qlibworks 因子注册表（factor registry）— 由统一资产目录同步生成"},
        )
        assets = {
            asset["name"]: asset.get("family") or "unknown"
            for asset in self.list_assets()
        }
        registry = reconcile_registry_entries(registry, assets)
        _atomic_write_text(
            reg_path, json.dumps(registry, ensure_ascii=False, indent=2)
        )
        return {"path": str(reg_path), "meta": registry.get("meta") or {}}

    def sync_projections(self, root: Optional[str | Path] = None) -> Dict[str, str]:
        """从目录重写全部兼容投影，并记录内容摘要。"""
        base = Path(root).resolve() if root is not None else self.root
        pool_path = base / "factor_data" / "registry" / "candidate_pool.json"
        risk_path = base / "factor_data" / "registry" / "mining_risk_candidates.json"
        admitted_path = base / "factor_data" / "factor_library" / "mining_admitted.yaml"
        pool = self.export_candidate_pool()
        risk = self.export_risk_candidates()
        archive = self.export_admitted_archive()
        hashes = {
            "candidate_pool": _atomic_json_file(pool_path, pool),
            "risk_candidates": _atomic_json_file(risk_path, risk),
            "admitted_archive": _sha1_text(
                yaml.safe_dump(archive, allow_unicode=True, sort_keys=False)
            ),
        }
        _atomic_write_text(
            admitted_path,
            yaml.safe_dump(archive, allow_unicode=True, sort_keys=False),
        )
        self._record_projection("candidate_pool", pool_path, hashes["candidate_pool"])
        self._record_projection("risk_candidates", risk_path, hashes["risk_candidates"])
        self._record_projection("admitted_archive", admitted_path, hashes["admitted_archive"])
        hashes.update(self.export_admitted_factor_sets(base))
        # registry.json 的 meta 计数/更新时间随投影同步刷新，避免长期停留在旧快照
        self.sync_registry_meta(base)
        return hashes

    def projection_status(self, root: Optional[str | Path] = None) -> List[dict]:
        """核对目录登记的投影摘要与实际文件是否一致。"""
        base = Path(root).resolve() if root is not None else self.root
        defaults = {
            "candidate_pool": base / "factor_data" / "registry" / "candidate_pool.json",
            "risk_candidates": base / "factor_data" / "registry" / "mining_risk_candidates.json",
            "admitted_archive": base / "factor_data" / "factor_library" / "mining_admitted.yaml",
        }
        rows = self.conn.execute(
            "SELECT * FROM projection_state ORDER BY kind"
        ).fetchall()
        seen = set()
        out = []
        for row in rows:
            kind = row["kind"]
            seen.add(kind)
            path = Path(row["path"])
            if not path.exists():
                path = defaults.get(kind, path)
            actual = ""
            if path.exists():
                actual = hashlib.sha1(path.read_bytes()).hexdigest()[:16]
            out.append({
                "kind": kind,
                "path": str(path),
                "registered_sha1": row["content_sha1"],
                "actual_sha1": actual,
                "in_sync": bool(actual and actual == row["content_sha1"]),
            })
        for kind, path in defaults.items():
            if kind not in seen:
                out.append({
                    "kind": kind,
                    "path": str(path),
                    "registered_sha1": "",
                    "actual_sha1": hashlib.sha1(path.read_bytes()).hexdigest()[:16] if path.exists() else "",
                    "in_sync": False,
                })
        return out

    # ── 启动迁移 ──

    def _status_counts(self) -> Dict[str, int]:
        counts = {}
        for status in CATALOG_STATUSES:
            counts[status] = int(self.conn.execute(
                "SELECT COUNT(*) AS c FROM factor_assets WHERE status = ?",
                (status,),
            ).fetchone()["c"])
        return counts

    def bootstrap_from_legacy(
        self,
        root: Optional[str | Path] = None,
        *,
        force: bool = False,
    ) -> Dict[str, int]:
        """从旧 JSON/YAML 文件导入一次，建立统一资产目录。"""
        if self._meta_get("legacy_bootstrapped_at") and not force:
            return self._status_counts()
        base = Path(root).resolve() if root is not None else self.root
        pool_path = base / "factor_data" / "registry" / "candidate_pool.json"
        risk_path = base / "factor_data" / "registry" / "mining_risk_candidates.json"
        admitted_path = base / "factor_data" / "factor_library" / "mining_admitted.yaml"

        admitted = {}
        if admitted_path.exists():
            admitted = yaml.safe_load(admitted_path.read_text(encoding="utf-8")) or {}
        pool = {}
        if pool_path.exists():
            pool = json.loads(pool_path.read_text(encoding="utf-8")) or {}
            if "factors" not in pool:
                legacy = pool.get("candidate_pool") or []
                pool = {
                    "_meta": {
                        "version": "2.0",
                        "set_version": "v1",
                        "updated_at": _now(),
                        "admit_thresholds": {},
                    },
                    "factors": [],
                    "watchlist": [],
                    "rejected": legacy,
                    "retired": [],
                }
        risk = {}
        if risk_path.exists():
            risk = json.loads(risk_path.read_text(encoding="utf-8")) or {}

        # 优先级：存档定义 → 候选池状态 → 风控池状态。风控最后写，确保 risk 隔离不被覆盖。
        if admitted:
            self.sync_admitted_archive(
                admitted,
                change_reason="bootstrap_admitted_archive",
                reactivate_retired=False,
            )
        if pool:
            self.sync_candidate_pool(
                pool, change_reason="bootstrap_candidate_pool"
            )
        if risk:
            self.sync_risk_candidates(
                risk, change_reason="bootstrap_risk_pool"
            )

        for kind, path in (
            ("candidate_pool", pool_path),
            ("risk_candidates", risk_path),
            ("admitted_archive", admitted_path),
        ):
            if path.exists():
                self.record_projection(kind, path)
        self._meta_set("legacy_bootstrapped_at", _now())
        return self._status_counts()

    def ensure_bootstrapped(self, root: Optional[str | Path] = None) -> bool:
        """首次访问且目录为空时自动导入旧文件。"""
        n_assets = int(self.conn.execute(
            "SELECT COUNT(*) AS c FROM factor_assets"
        ).fetchone()["c"])
        if n_assets > 0 or self._meta_get("legacy_bootstrapped_at"):
            return False
        base = Path(root).resolve() if root is not None else self.root
        legacy_exists = any(
            (base / rel).exists()
            for rel in (
                "factor_data/registry/candidate_pool.json",
                "factor_data/registry/mining_risk_candidates.json",
                "factor_data/factor_library/mining_admitted.yaml",
            )
        )
        if not legacy_exists:
            return False
        self.bootstrap_from_legacy(base)
        return True

    # ── 运行清单与监控 ──

    def record_run(
        self,
        command: str,
        *,
        manifest: Optional[dict] = None,
        inputs: Optional[dict] = None,
        outputs: Optional[dict] = None,
        run_id: Optional[str] = None,
        status: str = "completed",
        panel_version: str = "",
        label_version: str = "",
        trial_fingerprints: Optional[Sequence[str]] = None,
    ) -> str:
        """登记一次可复现运行，并可把试次指纹挂到运行节点。"""
        if manifest is None:
            try:
                from .runtime_manifest import collect_runtime_manifest

                manifest = collect_runtime_manifest()
            except Exception:
                manifest = {}
        now = _now()
        rid = str(run_id or f"{command}-{datetime.now():%Y%m%d_%H%M%S}-{uuid.uuid4().hex[:8]}")
        existing_run = self.conn.execute(
            "SELECT started_at FROM catalog_runs WHERE run_id = ?", (rid,)
        ).fetchone()
        started_at = existing_run["started_at"] if existing_run is not None else now
        self.conn.execute(
            """INSERT INTO catalog_runs(
                run_id, command, status, manifest_json, inputs_json, outputs_json,
                git_rev, python_version, sample_algo_version, field_registry_sha1,
                qlib_calendar_last_date, data_snapshot_id, data_cutoff,
                panel_version, label_version, started_at, finished_at
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
               ON CONFLICT(run_id) DO UPDATE SET
                   command=excluded.command,
                   status=excluded.status,
                   manifest_json=excluded.manifest_json,
                   inputs_json=excluded.inputs_json,
                   outputs_json=excluded.outputs_json,
                   git_rev=excluded.git_rev,
                   python_version=excluded.python_version,
                   sample_algo_version=excluded.sample_algo_version,
                   field_registry_sha1=excluded.field_registry_sha1,
                   qlib_calendar_last_date=excluded.qlib_calendar_last_date,
                   data_snapshot_id=excluded.data_snapshot_id,
                   data_cutoff=excluded.data_cutoff,
                   panel_version=excluded.panel_version,
                   label_version=excluded.label_version,
                   finished_at=excluded.finished_at""",
            (
                rid, command, status, _json_text(manifest), _json_text(inputs or {}),
                _json_text(outputs or {}), manifest.get("git_rev") or "",
                manifest.get("python") or "", manifest.get("sample_algo_version") or "",
                manifest.get("field_registry_sha1") or "",
                manifest.get("qlib_calendar_last_date") or "",
                manifest.get("data_snapshot_id") or "",
                str(manifest.get("data_cutoff") or "")[:10],
                panel_version or str(manifest.get("panel_version") or ""),
                label_version or str(manifest.get("label_version") or ""),
                started_at, now,
            ),
        )
        for fp in trial_fingerprints or []:
            if fp:
                self.conn.execute(
                    """INSERT OR IGNORE INTO catalog_run_trials(run_id, fingerprint, role, created_at)
                       VALUES (?, ?, 'evaluated', ?)""",
                    (rid, str(fp), now),
                )
        self.conn.commit()
        return rid

    def record_monitor_report(
        self,
        report: dict,
        *,
        run_id: Optional[str] = None,
        manifest: Optional[dict] = None,
    ) -> str:
        """登记当前阶段监控报告，并更新资产的监控视图，不改准入状态。"""
        rid = run_id or self.record_run(
            "current_stage_monitor",
            manifest=manifest,
            inputs={"window": report.get("window") or {}},
            outputs={"counts": report.get("counts") or {}},
        )
        report_id = rid or f"monitor-{datetime.now():%Y%m%d_%H%M%S}-{uuid.uuid4().hex[:8]}"
        window = report.get("window") or {}
        start = str(window.get("start") or "")[:10]
        end = str(window.get("end") or "")[:10]
        self.conn.execute(
            """INSERT OR REPLACE INTO monitor_reports(
                report_id, run_id, window_start, window_end, total, counts_json,
                report_json, created_at
            ) VALUES (?,?,?,?,?,?,?,?)""",
            (
                report_id, rid, start, end, int(report.get("total") or 0),
                _json_text(report.get("counts") or {}), _json_text(report), _now(),
            ),
        )
        now = _now()
        for row in report.get("factors") or []:
            name = str(row.get("name") or "")
            if not name:
                continue
            asset = self.get_asset(name=name)
            if asset is None:
                asset = self._upsert_asset(
                    {"name": name, "source": "monitor"},
                    status="selected",
                    section="monitor",
                    change_reason="monitor_report",
                    run_id=rid,
                    authoritative_status=False,
                )
                if asset is None:
                    continue
            factor_id = int(asset["factor_id"])
            status = str(row.get("status") or "insufficient_data")
            self.conn.execute(
                """UPDATE factor_assets SET
                    monitor_status=?, monitor_ic_mean=?, monitor_icir_nw=?,
                    monitor_updated_at=?
                   WHERE factor_id=?""",
                (
                    status, row.get("ic_mean"), row.get("icir_nw"), now, factor_id,
                ),
            )
            self.conn.execute(
                """INSERT OR REPLACE INTO monitor_snapshots(
                    factor_id, name, run_id, window_start, window_end, status,
                    ic_mean, icir_nw, n_obs, direction_ok, threshold_ok,
                    row_json, created_at
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    factor_id, name, rid, start, end, status,
                    row.get("ic_mean"), row.get("icir_nw"), row.get("n_obs"),
                    int(bool(row.get("direction_ok")))
                    if row.get("direction_ok") is not None else None,
                    int(bool(row.get("threshold_ok")))
                    if "threshold_ok" in row else
                    (int(not row.get("reason")) if status else None),
                    _json_text(row), now,
                ),
            )
        self.conn.commit()
        return report_id

    def get_monitor_statuses(
        self,
        names: Optional[Iterable[str]] = None,
        *,
        as_of: Optional[str] = None,
    ) -> Dict[str, dict]:
        """按时间截止点返回各因子最新的当前阶段监控状态。

        入参:
            names: 可选因子名集合，只返回这些因子。
            as_of: 可选日期；只使用 window_end 不晚于该日期的快照，避免回测前视。
        出参:
            {factor_name: {status, ic_mean, icir_nw, n_obs, window_start, window_end, run_id}}
        """
        allowed = {str(n) for n in names} if names is not None else None
        cutoff = str(as_of)[:10] if as_of else ""
        rows = self.conn.execute(
            """SELECT name, status, ic_mean, icir_nw, n_obs,
                      window_start, window_end, run_id, created_at
               FROM monitor_snapshots
               ORDER BY name, window_end, created_at, snapshot_id"""
        ).fetchall()
        latest: Dict[str, dict] = {}
        for row in rows:
            name = str(row["name"])
            if allowed is not None and name not in allowed:
                continue
            window_end = str(row["window_end"] or "")[:10]
            if cutoff and window_end and window_end > cutoff:
                continue
            latest[name] = {
                "status": str(row["status"] or "insufficient_data"),
                "ic_mean": row["ic_mean"],
                "icir_nw": row["icir_nw"],
                "n_obs": row["n_obs"],
                "window_start": row["window_start"] or "",
                "window_end": window_end,
                "run_id": row["run_id"] or "",
                "created_at": row["created_at"],
            }
        return latest

    def get_lineage(self, name: str) -> dict:
        """返回单因子的版本、血缘边、运行与监控快照。"""
        asset = self.get_asset(name=name)
        if asset is None:
            return {}
        fid = int(asset["factor_id"])
        versions = [
            {
                "version": r["version"],
                "content_hash": r["content_hash"],
                "status": r["status"],
                "tier": r["tier"],
                "direction": r["direction"],
                "change_reason": r["change_reason"],
                "run_id": r["run_id"],
                "git_rev": r["git_rev"],
                "data_cutoff": r["data_cutoff"],
                "panel_version": r["panel_version"],
                "label_version": r["label_version"],
                "source_fingerprint": r["source_fingerprint"],
                "trial_id": r["trial_id"],
                "created_at": r["created_at"],
                "snapshot": _json_load(r["snapshot_json"]),
            }
            for r in self.conn.execute(
                "SELECT * FROM factor_versions WHERE factor_id = ? ORDER BY version",
                (fid,),
            ).fetchall()
        ]
        edges = [
            {
                "relation_type": r["relation_type"],
                "parent_factor_id": int(r["parent_factor_id"])
                if r["parent_factor_id"] not in (None, 0) else None,
                "parent_name": r["parent_name"],
                "parent_fingerprint": r["parent_fingerprint"],
                "source_fingerprint": r["source_fingerprint"],
                "trial_id": int(r["trial_id"]) if r["trial_id"] not in (None, 0) else None,
                "run_id": r["run_id"],
                "panel_version": r["panel_version"],
                "label_version": r["label_version"],
                "git_rev": r["git_rev"],
                "data_cutoff": r["data_cutoff"],
                "evidence": _json_load(r["evidence_json"]),
                "created_at": r["created_at"],
            }
            for r in self.conn.execute(
                "SELECT * FROM factor_lineage WHERE child_factor_id = ? ORDER BY lineage_id",
                (fid,),
            ).fetchall()
        ]
        monitors = [
            {
                "run_id": r["run_id"],
                "window_start": r["window_start"],
                "window_end": r["window_end"],
                "status": r["status"],
                "ic_mean": r["ic_mean"],
                "icir_nw": r["icir_nw"],
                "n_obs": r["n_obs"],
                "row": _json_load(r["row_json"]),
                "created_at": r["created_at"],
            }
            for r in self.conn.execute(
                "SELECT * FROM monitor_snapshots WHERE factor_id = ? ORDER BY created_at",
                (fid,),
            ).fetchall()
        ]
        return {
            "asset": asset,
            "versions": versions,
            "lineage": edges,
            "monitor_snapshots": monitors,
        }

    def summary(self) -> dict:
        """返回目录状态、版本、运行与监控汇总。"""
        status_counts = {
            r["status"]: int(r["c"])
            for r in self.conn.execute(
                "SELECT status, COUNT(*) AS c FROM factor_assets GROUP BY status"
            ).fetchall()
        }
        return {
            "db_path": str(self.db_path),
            "schema_version": self._meta_get("schema_version", CATALOG_SCHEMA_VERSION),
            "assets": sum(status_counts.values()),
            "status_counts": status_counts,
            "versions": int(self.conn.execute(
                "SELECT COUNT(*) AS c FROM factor_versions"
            ).fetchone()["c"]),
            "lineage_edges": int(self.conn.execute(
                "SELECT COUNT(*) AS c FROM factor_lineage"
            ).fetchone()["c"]),
            "runs": int(self.conn.execute(
                "SELECT COUNT(*) AS c FROM catalog_runs"
            ).fetchone()["c"]),
            "monitor_snapshots": int(self.conn.execute(
                "SELECT COUNT(*) AS c FROM monitor_snapshots"
            ).fetchone()["c"]),
            "projections": self.projection_status(),
        }
