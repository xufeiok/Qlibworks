"""ledger.py — 试次账本（Trial Ledger）。

[定位]
    记录"这个项目一共试过多少条表达式"的唯一地方。自动挖掘最大的风险不是算力，
    而是多重检验导致的假发现：只看单批 500 条里挑出的 20 条显著，看着漂亮；
    但如果历史上已经试过 8000 条，这 20 条全是选择偏差的产物。

[能力]
    seen(fp)                    该指纹是否试过；命中即跳过，不重复消耗算力
    record(**fields)            落一条试次（被拒的也要记，否则校正基数不真实）
    mark_verdict(fp, verdict)   更新状态机（to_warehouse / a_pass / admit / reject ...）
    effective_n(family)         有效独立试次数 N_eff（IC 序列相关矩阵特征值折算）
    correction_level(family)    按 N_eff 给出 Bonferroni 临界 |t|
    pending()                   本轮待下游计算 / 待评估的清单
    summary()                   按家族/状态汇总，用于看边际发现率

[边界]
    - 单文件 SQLite，默认 factor_data/mining/trials.db；同一时刻只建议单写进程。
    - 指纹为 grammar.fingerprint 的 16 位十六进制，UNIQUE 约束天然防重复。
    - ic_weekly 以 float32 压缩存储（每周一个样本，13 年约 600 点，5000 条约 12MB），
      只用于 N_eff 折算，不作为评估依据。

[注意]
    本账本不授予任何因子准入资格。准入仍由 A/B/C 三关与 candidate_pool 决定，
    verdict 只是记录"这条试次走到了哪一步"。
"""

from __future__ import annotations

import json
import math
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np

from qlworks.evaluation.weekly_ic import WEEKLY_IC_VERSION

# 历史试次未记录面板版本时统一归档到该标签，避免新版本过滤后把历史试次全部漏计。
LEGACY_PANEL_VERSION = "legacy_pre_pit_v1"
LEGACY_5D_LABEL_VERSION = "LABEL_5D_LEGACY"
LEGACY_WEEKLY_IC_VERSION = "legacy_unversioned_weekly_ic_require_reevaluation"
# 搜索空间版本上线前写入的试次无法追溯其假设空间，只在报告中作为独立桶展示；
# 它们仍计入跨空间累计基数（保守方向），不会被静默排除。
LEGACY_SEARCH_SPACE = "legacy_pre_search_space"

# 试次状态机
VERDICTS = (
    "duplicate",     # 指纹已存在，未消耗算力
    "invalid",       # 语法/白名单/结构校验未通过
    "error",         # 求值异常（除零、字段缺失等）
    "fast_reject",   # 快筛未过门槛
    "redundant",     # 与库内已有因子高度冗余（IC 序列相关超阈值）
    "deferred",      # [alpha 候选] 快筛通过但被当日配额截断，未进下游
    "risk_deferred", # [风控候选] risk 家族过了风控快筛门但未被 --risk-quota 放行；
                     # 与 deferred 分开记账，避免 alpha 候选名册被弱信号淹没
                     # （实测 risk 占 deferred 73.9%，|ICIR| 中位低于 alpha 地板）
    "to_warehouse",  # 已放行至全量计算
    "computed",      # 全量计算完成
    "a_pass",        # 通过 A 段粗筛
    "b_pass",        # 通过 B 段深评
    "admit",         # 通过 C 段准入
    "risk_stash",    # risk 家族因子已转入风控备选池（mining_risk_candidates.json）
    "reject",        # 下游明确淘汰
)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS trials (
    trial_id      INTEGER PRIMARY KEY AUTOINCREMENT,
    fingerprint   TEXT    NOT NULL UNIQUE,
    expr_qlib     TEXT    NOT NULL,
    ast_json      TEXT    DEFAULT '',
    backend       TEXT    DEFAULT '',
    search_space_version TEXT DEFAULT '',
    engine        TEXT    DEFAULT 'template',
    family        TEXT    DEFAULT 'other',
    seed          INTEGER DEFAULT 0,
    gen_params    TEXT    DEFAULT '',
    split         TEXT    DEFAULT 'mine',
    sample_cfg    TEXT    DEFAULT '',
    horizon       INTEGER,
    label_version TEXT    DEFAULT '',
    panel_version TEXT    DEFAULT '',
    weekly_ic_version TEXT DEFAULT '',
    experiment_id TEXT    DEFAULT '',
    identity_json TEXT    DEFAULT '',
    coverage      REAL,
    ic_mean       REAL,
    ic_std        REAL,
    icir          REAL,
    icir_nw       REAL,
    win_rate      REAL,
    n_weeks       INTEGER,
    ic_weekly     BLOB,
    max_corr_inlib REAL,
    max_corr_name TEXT DEFAULT '',
    gate_json     TEXT DEFAULT '',
    verdict       TEXT    DEFAULT 'invalid',
    parent_ids    TEXT    DEFAULT '',
    cost_seconds  REAL,
    created_at    TEXT,
    updated_at    TEXT
);
CREATE INDEX IF NOT EXISTS idx_trials_family  ON trials(family);
CREATE INDEX IF NOT EXISTS idx_trials_verdict ON trials(verdict);
CREATE INDEX IF NOT EXISTS idx_trials_split   ON trials(split);
CREATE TABLE IF NOT EXISTS trial_evaluations (
    evaluation_id      INTEGER PRIMARY KEY AUTOINCREMENT,
    experiment_id      TEXT    NOT NULL UNIQUE,
    fingerprint        TEXT    NOT NULL,
    grammar_version    TEXT    DEFAULT '',
    cost_model_version TEXT    DEFAULT '',
    panel_version      TEXT    DEFAULT '',
    label_version      TEXT    DEFAULT '',
    family             TEXT    DEFAULT '',
    horizon            INTEGER,
    ic_weekly          BLOB,
    weekly_ic_version  TEXT    DEFAULT '',
    identity_json      TEXT    NOT NULL DEFAULT '{}',
    verdict            TEXT    DEFAULT 'invalid',
    metrics_json       TEXT    NOT NULL DEFAULT '{}',
    created_at         TEXT    NOT NULL,
    updated_at         TEXT    NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_evaluations_fp ON trial_evaluations(fingerprint);
CREATE INDEX IF NOT EXISTS idx_evaluations_context
    ON trial_evaluations(panel_version, grammar_version, cost_model_version);
CREATE TABLE IF NOT EXISTS oos_access_log (
    access_id      INTEGER PRIMARY KEY AUTOINCREMENT,
    script         TEXT NOT NULL DEFAULT '',
    window_start   TEXT DEFAULT '',
    window_end     TEXT DEFAULT '',
    n_factors      INTEGER DEFAULT 0,
    note           TEXT DEFAULT '',
    created_at     TEXT NOT NULL
);
"""


@dataclass
class TrialRecord:
    """一条试次的入参（只列出常用字段，其余走 kwargs）。"""

    fingerprint: str
    expr_qlib: str
    engine: str = "template"
    family: str = "other"
    seed: int = 0
    gen_params: str = ""
    split: str = "mine"
    sample_cfg: str = ""
    horizon: Optional[int] = None
    label_version: str = ""
    panel_version: str = ""
    coverage: Optional[float] = None
    ic_mean: Optional[float] = None
    ic_std: Optional[float] = None
    icir: Optional[float] = None
    icir_nw: Optional[float] = None
    win_rate: Optional[float] = None
    n_weeks: Optional[int] = None
    ic_weekly: Optional[np.ndarray] = None
    ic_weekly_dates: Optional[Sequence[str]] = None
    weekly_ic_version: str = ""
    max_corr_inlib: Optional[float] = None
    max_corr_name: str = ""
    verdict: str = "invalid"
    parent_ids: str = ""
    cost_seconds: Optional[float] = None
    extra: Dict[str, str] = field(default_factory=dict)
    experiment_id: str = ""
    experiment_identity: Dict[str, object] = field(default_factory=dict)
    # 执行该试次的引擎（native/duckdb/qlib），用于口径追溯；
    # 留空时由 record() 按表达式可执行性推断，不阻塞写入。
    backend: str = ""
    # AST 快照（JSON 文本）；留空时由 record() 从 expr_qlib 反解生成。
    ast_json: str = ""
    # 搜索空间版本（假设检验族的身份）；留空时由 record() 取当前默认空间，
    # 历史行无法追溯，统一记为 LEGACY_SEARCH_SPACE，不与新空间混算。
    search_space_version: str = ""


class Ledger:
    """试次账本。所有方法内部自行提交事务，适合脚本内反复调用。"""

    def __init__(self, db_path: Optional[str] = None):
        """初始化账本连接。

        入参: db_path 为 None 时落到 factor_data/mining/trials.db。
        出参: 无；成功时建立 SQLite 连接并完成 schema 迁移。
        边界: 同库 WAL 模式，busy_timeout=30s；多进程共享时仍应保持单写入者。
        异常: 打开或初始化失败时关闭半开连接并抛出带路径的 RuntimeError。
        注意: 失败不得回退到临时库或 YAML，避免静默丢失试次计数。
        """
        if db_path is None:
            root = Path(__file__).resolve().parents[3]
            db_path = str(root / "factor_data" / "mining" / "trials.db")
        self.path = Path(db_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        conn = None
        try:
            conn = sqlite3.connect(str(self.path), timeout=30.0)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA busy_timeout=30000")
            conn.execute("PRAGMA journal_mode=WAL")
            conn.executescript(_SCHEMA)
            self.conn = conn
            self._migrate_schema()
            self.conn.commit()
        except sqlite3.Error as exc:
            if conn is not None:
                conn.close()
            raise RuntimeError(
                f"Ledger 数据库打开或初始化失败（{self.path}）: {exc}"
            ) from exc

    def _migrate_schema(self) -> None:
        """兼容旧账本：补 horizon/version 列并回填历史口径。

        说明:
            早期试次未写入 horizon 与版本列。未显式记录 horizon 的旧行按当时
            默认 5 日标签归档，缺失 panel_version 统一标为 legacy_pre_pit_v1，
            防止新面板版本精确过滤后让 N_eff/Bonferroni 静默归零。
        """
        cols = {r["name"] for r in self.conn.execute("PRAGMA table_info(trials)").fetchall()}
        additions = {
            "horizon": "INTEGER",
            "label_version": "TEXT DEFAULT ''",
            "panel_version": "TEXT DEFAULT ''",
            "experiment_id": "TEXT DEFAULT ''",
            "identity_json": "TEXT DEFAULT ''",
            "weekly_ic_version": "TEXT DEFAULT ''",
            # 旧账本没有 AST 快照与执行引擎列：必须在这里补，否则 record() 直接报
            # "table trials has no column named ast_json"
            "ast_json": "TEXT DEFAULT ''",
            "backend": "TEXT DEFAULT ''",
            "search_space_version": "TEXT DEFAULT ''",
            "ic_weekly_dates": "TEXT DEFAULT ''",
        }
        for name, ddl in additions.items():
            if name not in cols:
                self.conn.execute(f"ALTER TABLE trials ADD COLUMN {name} {ddl}")
        self.conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_trials_horizon_panel "
            "ON trials(horizon, panel_version)"
        )
        rows = self.conn.execute(
            "SELECT trial_id, gate_json FROM trials "
            "WHERE horizon IS NULL AND gate_json IS NOT NULL AND gate_json != ''"
        ).fetchall()
        updates = []
        for row in rows:
            try:
                g = json.loads(row["gate_json"])
                h = int(g.get("horizon")) if g.get("horizon") is not None else None
            except Exception:
                h = None
            if h:
                updates.append((h, row["trial_id"]))
        if updates:
            self.conn.executemany("UPDATE trials SET horizon = ? WHERE trial_id = ?", updates)
        # 旧账本没有 horizon 列：按早期统一 5 日标签口径归档，并保留明确标记。
        self.conn.execute(
            "UPDATE trials SET horizon = 5, label_version = ? "
            "WHERE horizon IS NULL",
            (LEGACY_5D_LABEL_VERSION,),
        )
        rows = self.conn.execute(
            "SELECT trial_id, horizon FROM trials WHERE label_version = '' OR label_version IS NULL"
        ).fetchall()
        label_updates = []
        for row in rows:
            h = row["horizon"]
            if h:
                label_updates.append((f"LABEL_{int(h)}D", row["trial_id"]))
        if label_updates:
            self.conn.executemany(
                "UPDATE trials SET label_version = ? WHERE trial_id = ?", label_updates
            )
        self.conn.execute(
            "UPDATE trials SET panel_version = ? "
            "WHERE panel_version = '' OR panel_version IS NULL",
            (LEGACY_PANEL_VERSION,),
        )
        # 旧库非空周频序列无版本信息，统一标记为旧口径并要求重评，避免 DSR 混用。
        self.conn.execute(
            "UPDATE trials SET weekly_ic_version = ? "
            "WHERE ic_weekly IS NOT NULL AND length(ic_weekly) > 0 "
            "AND (weekly_ic_version IS NULL OR weekly_ic_version = '')",
            (LEGACY_WEEKLY_IC_VERSION,),
        )
        eval_cols = {
            r["name"]
            for r in self.conn.execute(
                "PRAGMA table_info(trial_evaluations)"
            ).fetchall()
        }
        eval_additions = {
            "family": "TEXT DEFAULT ''",
            "horizon": "INTEGER",
            "ic_weekly": "BLOB",
            "weekly_ic_version": "TEXT DEFAULT ''",
            "ic_weekly_dates": "TEXT DEFAULT ''",
            "search_space_version": "TEXT DEFAULT ''",
        }
        for name, ddl in eval_additions.items():
            if name not in eval_cols:
                self.conn.execute(
                    f"ALTER TABLE trial_evaluations ADD COLUMN {name} {ddl}"
                )
        self.conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_evaluations_family_horizon "
            "ON trial_evaluations(family, horizon, panel_version)"
        )
        self.conn.execute(
            "UPDATE trial_evaluations SET weekly_ic_version = ? "
            "WHERE ic_weekly IS NOT NULL AND length(ic_weekly) > 0 "
            "AND (weekly_ic_version IS NULL OR weekly_ic_version = '')",
            (LEGACY_WEEKLY_IC_VERSION,),
        )

    # ── 基础查询 ──

    def seen(self, fingerprint: str) -> Optional[Dict]:
        """指纹是否已试过；命中返回该行字典，否则 None。"""
        row = self.conn.execute(
            "SELECT * FROM trials WHERE fingerprint = ?", (fingerprint,)
        ).fetchone()
        return dict(row) if row else None

    def count(self, family: Optional[str] = None, verdict: Optional[str] = None,
              horizon: Optional[int] = None, panel_version: Optional[str] = None,
              include_legacy_panel: bool = False,
              extra_where: str = "", extra_args: Optional[Sequence] = None) -> int:
        sql = "SELECT COUNT(*) AS c FROM trials WHERE 1=1"
        args: List = []
        if family:
            sql += " AND family = ?"
            args.append(family)
        if verdict:
            sql += " AND verdict = ?"
            args.append(verdict)
        if horizon is not None:
            sql += " AND horizon = ?"
            args.append(int(horizon))
        if panel_version:
            if include_legacy_panel:
                sql += " AND panel_version IN (?, ?, '')"
                args.extend([str(panel_version), LEGACY_PANEL_VERSION])
            else:
                sql += " AND panel_version = ?"
                args.append(str(panel_version))
        if extra_where:
            sql += extra_where
            args.extend(list(extra_args or []))
        return int(self.conn.execute(sql, args).fetchone()["c"])

    def fingerprints(self, panel_version: Optional[str] = None) -> set:
        """返回已试指纹集合。

        入参:
            panel_version: 非空时仅返回当前面板版本的指纹；None 返回全历史。
        出参:
            fingerprint 字符串集合。
        边界:
            仅供生成阶段跳过“当前版本已评估”表达式；跨版本重评由
            mine_factors 在 record 返回重复后调用 refresh。
        异常:
            SQLite 查询失败时向上抛出。
        注意:
            仍保留全历史查询作为旧调用方兼容行为。
        """
        if panel_version:
            rows = self.conn.execute(
                "SELECT fingerprint FROM trials WHERE panel_version = ?",
                (str(panel_version),),
            ).fetchall()
        else:
            rows = self.conn.execute("SELECT fingerprint FROM trials").fetchall()
        return {r["fingerprint"] for r in rows}

    def fingerprints_by_context(
        self,
        *,
        panel_version: Optional[str] = None,
        grammar_version: Optional[str] = None,
        cost_model_version: Optional[str] = None,
    ) -> set:
        """按实验上下文返回已评估指纹。

        入参:
            panel_version/grammar_version/cost_model_version: 任一非空即按
            trial_evaluations 精确过滤；三者均空时返回全历史指纹。
        出参:
            fingerprint 字符串集合。
        边界:
            历史 trials 未生成 experiment_id 时不会命中上下文查询，允许按新口径重评。
        异常:
            SQLite 查询失败时向上抛出。
        注意:
            生成阶段用该集合跳过当前实验上下文已评估的表达式。
        """
        if not any((panel_version, grammar_version, cost_model_version)):
            return self.fingerprints()
        # 旧周频口径结果必须重评：仅跳过无周频序列或当前口径版本的评估。
        sql = (
            "SELECT DISTINCT fingerprint FROM trial_evaluations "
            "WHERE (ic_weekly IS NULL OR length(ic_weekly) = 0 "
            "OR weekly_ic_version = ?)"
        )
        args: List = [WEEKLY_IC_VERSION]
        if panel_version:
            sql += " AND panel_version = ?"
            args.append(str(panel_version))
        if grammar_version:
            sql += " AND grammar_version = ?"
            args.append(str(grammar_version))
        if cost_model_version:
            sql += " AND cost_model_version = ?"
            args.append(str(cost_model_version))
        rows = self.conn.execute(sql, args).fetchall()
        return {r["fingerprint"] for r in rows}

    @staticmethod
    def _identity_payload(rec: TrialRecord) -> Dict[str, object]:
        """把 TrialRecord 中的实验身份归一化为可序列化字典。"""
        identity = rec.experiment_identity
        return dict(identity) if isinstance(identity, dict) else {}

    @staticmethod
    def _resolve_experiment_id(rec: TrialRecord, identity: Dict[str, object]) -> str:
        """优先使用显式 experiment_id，缺失时从身份字典重算。"""
        eid = str(rec.experiment_id or "").strip()
        if eid or not identity:
            return eid
        try:
            from qlworks.experiment_identity import experiment_id_from_identity

            return experiment_id_from_identity(identity)
        except Exception:
            return ""

    @staticmethod
    def _resolve_weekly_ic_version(
        identity: Dict[str, object],
        has_weekly: bool,
        explicit: str = "",
    ) -> str:
        """解析周频 IC 口径版本；新写入的非空序列默认当前版本，旧行由迁移标记。"""
        version = str(explicit or "").strip()
        if not version:
            version = str(identity.get("weekly_ic_version") or "").strip()
        if has_weekly and not version:
            version = WEEKLY_IC_VERSION
        return version

    @staticmethod
    def _metrics_payload(rec: TrialRecord) -> Dict[str, object]:
        """提取试次可审计指标，写入实验身份历史表。"""
        metrics: Dict[str, object] = {}
        for key in (
            "coverage", "ic_mean", "ic_std", "icir", "icir_nw",
            "win_rate", "max_corr_inlib",
        ):
            value = getattr(rec, key, None)
            if value is None:
                continue
            try:
                number = float(value)
            except (TypeError, ValueError):
                continue
            if math.isfinite(number):
                metrics[key] = number
        if rec.n_weeks is not None:
            try:
                metrics["n_weeks"] = int(rec.n_weeks)
            except (TypeError, ValueError):
                pass
        if rec.max_corr_name:
            metrics["max_corr_name"] = str(rec.max_corr_name)
        return metrics

    def _upsert_evaluation(
        self,
        *,
        fingerprint: str,
        experiment_id: str,
        identity: Dict[str, object],
        verdict: str,
        metrics: Dict[str, object],
        now: str,
        commit: bool,
        family: str = "",
        horizon: Optional[int] = None,
        ic_weekly: Optional[np.ndarray] = None,
        weekly_ic_version: Optional[str] = None,
        ic_weekly_dates: Optional[Sequence[str]] = None,
        search_space_version: str = "",
    ) -> None:
        """写入或刷新一条实验身份历史；同一 experiment_id 幂等更新。

        入参:
            family/horizon/ic_weekly/ic_weekly_dates/search_space_version:
                用于把人工重评、调参和深评统一纳入多重检验并保持日期与空间口径一致。
            其余参数同调用方说明。
        边界:
            ic_weekly 按 float32 存储，空序列存 NULL，避免把缺失伪装为零信号。
        """
        if not experiment_id:
            return
        blob = None
        dates_json = ""
        if ic_weekly is not None and len(ic_weekly) > 0:
            blob = np.asarray(ic_weekly, dtype=np.float32).tobytes()
            if ic_weekly_dates and len(ic_weekly_dates) == len(ic_weekly):
                dates_json = json.dumps([str(d)[:10] for d in ic_weekly_dates], ensure_ascii=False)
        resolved_weekly_version = self._resolve_weekly_ic_version(
            identity, blob is not None, weekly_ic_version or ""
        )
        resolved_horizon = horizon
        if resolved_horizon is None and identity.get("horizon") is not None:
            try:
                resolved_horizon = int(identity["horizon"])
            except (TypeError, ValueError):
                resolved_horizon = None
        resolved_space = str(search_space_version or identity.get("search_space_version") or "")
        self.conn.execute(
            """INSERT INTO trial_evaluations(
                experiment_id, fingerprint, grammar_version, cost_model_version,
                panel_version, label_version, family, horizon, ic_weekly, weekly_ic_version,
                ic_weekly_dates, search_space_version, identity_json, verdict,
                metrics_json, created_at, updated_at
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
               ON CONFLICT(experiment_id) DO UPDATE SET
                fingerprint=excluded.fingerprint,
                grammar_version=excluded.grammar_version,
                cost_model_version=excluded.cost_model_version,
                panel_version=excluded.panel_version,
                label_version=excluded.label_version,
                family=excluded.family,
                horizon=excluded.horizon,
                ic_weekly=excluded.ic_weekly,
                weekly_ic_version=excluded.weekly_ic_version,
                ic_weekly_dates=excluded.ic_weekly_dates,
                search_space_version=COALESCE(NULLIF(excluded.search_space_version, ''), trial_evaluations.search_space_version),
                identity_json=excluded.identity_json,
                verdict=excluded.verdict,
                metrics_json=excluded.metrics_json,
                updated_at=excluded.updated_at""",
            (
                str(experiment_id),
                str(fingerprint or ""),
                str(identity.get("grammar_version") or ""),
                str(identity.get("cost_model_version") or ""),
                str(identity.get("panel_version") or ""),
                str(identity.get("label_version") or ""),
                str(family or ""),
                int(resolved_horizon) if resolved_horizon is not None else None,
                blob,
                resolved_weekly_version,
                dates_json,
                resolved_space,
                json.dumps(identity, ensure_ascii=False, sort_keys=True, default=str),
                str(verdict or "invalid"),
                json.dumps(metrics or {}, ensure_ascii=False, sort_keys=True, default=str),
                now,
                now,
            ),
        )
        if commit:
            self.conn.commit()

    # ── 写入 ──

    @staticmethod
    def _ast_and_backend(rec: "TrialRecord") -> tuple:
        """补齐 AST 快照与执行引擎标记，返回 (ast_json, backend)。

        入参:
            rec: 试次记录；ast_json/backend 可留空。
        出参:
            (ast_json 文本, backend 名)；无法解析时原样返回（可能为空）。
        说明:
            AST 必须落盘：它是因子的权威定义，expr_qlib 只是可再生的派生产物。
            backend 由 AdapterRegistry 按 OperatorSpec 判定，不做关键字猜测。
        注意:
            解析失败不抛异常，避免因个别历史表达式（ClickHouse 片段等）
            阻断整批写入。
        """
        ast_json = str(getattr(rec, "ast_json", "") or "")
        backend = str(getattr(rec, "backend", "") or "")
        if ast_json and backend:
            return ast_json, backend
        try:
            from qlworks.mining import grammar as G

            node = G.parse(str(rec.expr_qlib))
        except Exception:
            return ast_json, backend
        if not ast_json:
            try:
                # 与 factor_assets.ast_json 统一使用 G.ast_payload 包装格式（含 canonical 校验），
                # 历史裸节点/简包装格式由 G.ast_from_json 兼容读取。
                ast_json = json.dumps(
                    G.ast_payload(node), ensure_ascii=False, sort_keys=True
                )
            except Exception:
                ast_json = ""
        if not backend:
            try:
                from qlworks.mining import expression_adapters as EA

                backend = EA.AdapterRegistry().resolve(node)
            except Exception:
                backend = ""
        return ast_json, backend

    @staticmethod
    def _space_filter_sql(search_space_version: Optional[str]) -> tuple:
        """构造 search_space_version 过滤片段，返回 (SQL 片段, 参数列表)。

        边界:
            None 表示不过滤（跨空间累计，准入判定用的保守口径）；
            空串表示"精确匹配未标注空间的行"（历史试次），二者语义不同，不可合并。
        """
        if search_space_version is None:
            return "", []
        return " AND COALESCE(search_space_version, '') = ?", [str(search_space_version)]

    @staticmethod
    def _resolve_search_space_version(rec: "TrialRecord") -> str:
        """确定该试次所属的搜索空间版本（假设检验族身份）。

        入参:
            rec: 试次记录；search_space_version 可留空。
        出参:
            12 位摘要；显式传入时原样返回。
        说明:
            未显式标注的试次（模板/人工/gp 以外的路径）一律落到当前默认空间，
            保证"新写入必然带空间标识"；历史行不做猜测，见 backfill 脚本。
        注意:
            该值只影响多重检验的分组统计，不影响单条因子的评估结果。
        """
        explicit = str(getattr(rec, "search_space_version", "") or "")
        if explicit:
            return explicit
        try:
            from qlworks.mining import grammar as G

            return G.search_space_version()
        except Exception:  # noqa: BLE001 空间摘要失败不应阻断试次落盘
            return ""

    @staticmethod
    def _weekly_dates_json(rec: "TrialRecord") -> str:
        """序列化与 ic_weekly 一一对应的周截止日期；长度不匹配时留空避免错配。"""
        dates = rec.ic_weekly_dates
        n = len(rec.ic_weekly) if rec.ic_weekly is not None else 0
        if not dates or n <= 0 or len(dates) != n:
            return ""
        return json.dumps([str(d)[:10] for d in dates], ensure_ascii=False)

    @staticmethod
    def _align_ic_entries(
        entries: Sequence[tuple[Optional[list], np.ndarray]],
        min_overlap: int = 20,
    ) -> List[np.ndarray]:
        """当所有序列都带齐日期时按日期交集对齐，否则回退原数组交由调用方尾部对齐。

        入参:
            entries: (日期字符串列表或 None, IC 数组) 列表。
            min_overlap: 最小公共周数；交集不足时回退位置对齐，避免返回空矩阵。
        出参:
            日期齐全且交集充足时返回等长的共同日期序列；否则原样返回 IC 数组列表。
        """
        if not entries:
            return []
        dated = all(ds is not None and len(ds) == len(arr) for ds, arr in entries)
        if not dated:
            return [arr for _, arr in entries]
        dicts = [{str(d)[:10]: float(v) for d, v in zip(ds, arr)} for ds, arr in entries]
        try:
            common = sorted(set.intersection(*(set(d.keys()) for d in dicts)))
        except TypeError:
            return [arr for _, arr in entries]
        if len(common) < int(min_overlap):
            return [arr for _, arr in entries]
        return [
            np.asarray([row[k] for k in common], dtype=float) for row in dicts
        ]

    def record(self, rec: TrialRecord, commit: bool = True) -> bool:
        """写入一条试次。

        入参:
            rec: 试次记录
            commit: 是否立即提交。批量写入时应传 False，最后统一 flush()，
                    否则逐行 commit 的 fsync 会成为主要耗时。
        出参:
            True=新增成功；False=指纹已存在（幂等，不覆盖历史）。
        说明:
            已存在记录保留原 verdict 与指标，避免重跑同一表达式时把
            下游已经推进的状态回退。
        """
        now = time.strftime("%Y-%m-%d %H:%M:%S")
        blob = b""
        if rec.ic_weekly is not None and len(rec.ic_weekly) > 0:
            blob = np.asarray(rec.ic_weekly, dtype=np.float32).tobytes()
        horizon = rec.horizon
        if horizon is None and rec.extra.get("horizon") is not None:
            try:
                horizon = int(rec.extra["horizon"])
            except (TypeError, ValueError):
                horizon = None
        identity = self._identity_payload(rec)
        identity_json = (
            json.dumps(identity, ensure_ascii=False, sort_keys=True, default=str)
            if identity else ""
        )
        weekly_version = self._resolve_weekly_ic_version(
            identity, bool(blob), rec.weekly_ic_version
        )
        experiment_id = self._resolve_experiment_id(rec, identity)
        ast_json, backend = self._ast_and_backend(rec)
        search_space = self._resolve_search_space_version(rec)
        try:
            self.conn.execute(
                """INSERT INTO trials (
                    fingerprint, expr_qlib, ast_json, backend, search_space_version,
                    engine, family, seed,
                    gen_params, split,
                    sample_cfg, horizon, label_version, panel_version,
                    coverage, ic_mean, ic_std, icir, icir_nw, win_rate,
                    n_weeks, ic_weekly, weekly_ic_version, ic_weekly_dates, max_corr_inlib, max_corr_name, verdict,
                    parent_ids, cost_seconds, gate_json, experiment_id,
                    identity_json, created_at, updated_at
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    rec.fingerprint, rec.expr_qlib, ast_json, backend, search_space,
                    rec.engine, rec.family, rec.seed,
                    rec.gen_params, rec.split, rec.sample_cfg, horizon,
                    rec.label_version, rec.panel_version,
                    rec.coverage, rec.ic_mean, rec.ic_std, rec.icir, rec.icir_nw,
                    rec.win_rate, rec.n_weeks, blob, weekly_version,
                    self._weekly_dates_json(rec),
                    rec.max_corr_inlib, rec.max_corr_name, rec.verdict, rec.parent_ids,
                    rec.cost_seconds,
                    json.dumps(rec.extra, ensure_ascii=False) if rec.extra else "",
                    experiment_id, identity_json,
                    now, now,
                ),
            )
            if experiment_id:
                self._upsert_evaluation(
                    fingerprint=rec.fingerprint,
                    experiment_id=experiment_id,
                    identity=identity,
                    verdict=rec.verdict,
                    metrics=self._metrics_payload(rec),
                    now=now,
                    commit=False,
                    family=rec.family,
                    horizon=horizon,
                    ic_weekly=rec.ic_weekly,
                    weekly_ic_version=weekly_version,
                    ic_weekly_dates=rec.ic_weekly_dates,
                    search_space_version=search_space,
                )
            if commit:
                self.conn.commit()
            return True
        except sqlite3.IntegrityError:
            if experiment_id:
                self._upsert_evaluation(
                    fingerprint=rec.fingerprint,
                    experiment_id=experiment_id,
                    identity=identity,
                    verdict=rec.verdict,
                    metrics=self._metrics_payload(rec),
                    now=now,
                    commit=commit,
                    family=rec.family,
                    horizon=horizon,
                    ic_weekly=rec.ic_weekly,
                    weekly_ic_version=weekly_version,
                    ic_weekly_dates=rec.ic_weekly_dates,
                    search_space_version=search_space,
                )
            return False

    def flush(self) -> None:
        """批量写入后统一提交。"""
        self.conn.commit()

    def refresh(self, rec: TrialRecord, commit: bool = True) -> None:
        """[P2-1] 复活重评：用最新口径的指标与 verdict 覆盖已存在试次。

        入参:
            rec: 试次记录（fingerprint 必须已在账本中）
            commit: 是否立即提交（批量写入传 False，最后 flush）
        说明:
            仅供 deferred 复活使用：旧口径被压下的条目按现行门链重评后，
            指标与状态要写回原行（record() 遇重复指纹会保持原样，
            否则复活永远停在 deferred）。created_at 保留首次试次时间，
            gen_params 追加 "revived=1" 便于追溯；其余列全部覆盖。
        """
        if rec.fingerprint not in self.fingerprints():
            raise KeyError(f"指纹不存在，无法刷新: {rec.fingerprint}")
        now = time.strftime("%Y-%m-%d %H:%M:%S")
        blob = b""
        if rec.ic_weekly is not None and len(rec.ic_weekly) > 0:
            blob = np.asarray(rec.ic_weekly, dtype=np.float32).tobytes()
        horizon = rec.horizon
        if horizon is None and rec.extra.get("horizon") is not None:
            try:
                horizon = int(rec.extra["horizon"])
            except (TypeError, ValueError):
                horizon = None
        gp = str(rec.gen_params or "")
        if "revived=1" not in gp:
            gp = (gp + ",revived=1").lstrip(",")
        identity = self._identity_payload(rec)
        identity_json = (
            json.dumps(identity, ensure_ascii=False, sort_keys=True, default=str)
            if identity else ""
        )
        weekly_version = self._resolve_weekly_ic_version(
            identity, bool(blob), rec.weekly_ic_version
        )
        experiment_id = self._resolve_experiment_id(rec, identity)
        ast_json, backend = self._ast_and_backend(rec)
        self.conn.execute(
            """UPDATE trials SET expr_qlib = ?, ast_json = ?, backend = ?,
                   search_space_version = COALESCE(NULLIF(?, ''), search_space_version),
                   engine = ?, family = ?, seed = ?,
                   gen_params = ?, split = ?, sample_cfg = ?, horizon = ?,
                   label_version = ?, panel_version = ?, coverage = ?, ic_mean = ?,
                   ic_std = ?, icir = ?, icir_nw = ?, win_rate = ?, n_weeks = ?,
                   ic_weekly = ?, weekly_ic_version = ?, ic_weekly_dates = ?, max_corr_inlib = ?, max_corr_name = ?, verdict = ?,
                   cost_seconds = ?, gate_json = ?, experiment_id = ?,
                   identity_json = ?, updated_at = ?
               WHERE fingerprint = ?""",
            (rec.expr_qlib, ast_json, backend,
             str(rec.search_space_version or ""), rec.engine, rec.family, rec.seed, gp, rec.split,
             rec.sample_cfg, horizon, rec.label_version, rec.panel_version,
             rec.coverage, rec.ic_mean, rec.ic_std, rec.icir, rec.icir_nw,
             rec.win_rate, rec.n_weeks, blob, weekly_version,
             self._weekly_dates_json(rec), rec.max_corr_inlib, rec.max_corr_name,
             rec.verdict, rec.cost_seconds,
             json.dumps(rec.extra, ensure_ascii=False) if rec.extra else "",
             experiment_id, identity_json,
             now, rec.fingerprint),
        )
        if experiment_id:
            self._upsert_evaluation(
                fingerprint=rec.fingerprint,
                experiment_id=experiment_id,
                identity=identity,
                verdict=rec.verdict,
                metrics=self._metrics_payload(rec),
                now=now,
                commit=False,
                family=rec.family,
                horizon=horizon,
                ic_weekly=rec.ic_weekly,
                weekly_ic_version=weekly_version,
                ic_weekly_dates=rec.ic_weekly_dates,
                search_space_version=str(rec.search_space_version or ""),
            )
        if commit:
            self.conn.commit()

    def record_evaluation(
        self,
        fingerprint: str,
        experiment_id: str,
        identity: Dict[str, object],
        *,
        verdict: str = "computed",
        metrics: Optional[Dict[str, object]] = None,
        commit: bool = True,
        family: str = "",
        horizon: Optional[int] = None,
        ic_weekly: Optional[np.ndarray] = None,
        weekly_ic_version: Optional[str] = None,
        ic_weekly_dates: Optional[Sequence[str]] = None,
        search_space_version: str = "",
    ) -> None:
        """写入独立实验身份评估，不覆盖 trials 的最新快筛状态。

        入参:
            fingerprint: 表达式指纹。
            experiment_id: 实验唯一标识；空值时从 identity 重算。
            identity: 统一实验身份字典。
            verdict: 本次实验结论；必须属于状态机枚举。
            metrics: 可审计指标字典。
            commit: 是否立即提交。
            family/horizon/ic_weekly: 人工调参、重评与下游实验的统计上下文；
                非空 ic_weekly 会进入 N_eff 相关性折算，防止同公式重评被重复计数。
            weekly_ic_version: 周频口径版本；缺省时取 identity 或当前共享版本。
        出参: 无。
        边界: 同一 experiment_id 重复写入保持幂等，仅刷新结论与指标。
        异常: 未知 verdict 抛出 ValueError。
        注意: 深评、准入等下游实验应与挖掘快筛实验分别留档。
        """
        if verdict not in VERDICTS:
            raise ValueError(f"未知 verdict: {verdict}")
        payload = dict(identity or {})
        eid = str(experiment_id or "").strip()
        if not eid and payload:
            from qlworks.experiment_identity import experiment_id_from_identity

            eid = experiment_id_from_identity(payload)
        if not eid:
            raise ValueError("record_evaluation 缺少 experiment_id")
        self._upsert_evaluation(
            fingerprint=str(fingerprint or ""),
            experiment_id=eid,
            identity=payload,
            verdict=verdict,
            metrics=dict(metrics or {}),
            now=time.strftime("%Y-%m-%d %H:%M:%S"),
            commit=commit,
            family=family,
            horizon=horizon,
            ic_weekly=ic_weekly,
            weekly_ic_version=weekly_ic_version,
            ic_weekly_dates=ic_weekly_dates,
            search_space_version=search_space_version,
        )

    def list_evaluations(self, fingerprint: str) -> List[Dict]:
        """按表达式指纹列出全部实验身份评估（按写入顺序）。"""
        rows = self.conn.execute(
            """SELECT * FROM trial_evaluations
               WHERE fingerprint = ? ORDER BY evaluation_id""",
            (str(fingerprint or ""),),
        ).fetchall()
        out: List[Dict] = []
        for row in rows:
            item = dict(row)
            identity_json = item.pop("identity_json", "") or "{}"
            metrics_json = item.pop("metrics_json", "") or "{}"
            try:
                item["identity"] = json.loads(identity_json)
            except Exception:
                item["identity"] = {}
            try:
                item["metrics"] = json.loads(metrics_json)
            except Exception:
                item["metrics"] = {}
            out.append(item)
        return out

    def mark_verdict(self, fingerprint: str, verdict: str, commit: bool = True,
                     **extra) -> None:
        """推进状态机。extra 会合并进 gate_json（保留历史键）。"""
        if verdict not in VERDICTS:
            raise ValueError(f"未知 verdict: {verdict}")
        row = self.seen(fingerprint)
        if row is None:
            raise KeyError(f"指纹不存在: {fingerprint}")
        gate = {}
        if row.get("gate_json"):
            try:
                gate = json.loads(row["gate_json"])
            except Exception:
                gate = {}
        gate.update(extra)
        self.conn.execute(
            "UPDATE trials SET verdict = ?, gate_json = ?, updated_at = ? WHERE fingerprint = ?",
            (verdict, json.dumps(gate, ensure_ascii=False), time.strftime("%Y-%m-%d %H:%M:%S"),
             fingerprint),
        )
        if row.get("experiment_id"):
            self.conn.execute(
                """UPDATE trial_evaluations
                   SET verdict = ?, updated_at = ?
                   WHERE experiment_id = ?""",
                (verdict, time.strftime("%Y-%m-%d %H:%M:%S"),
                 str(row["experiment_id"])),
            )
        if commit:
            self.conn.commit()

    def family_pool(self, neut_families: Iterable[str] = (),
                    horizon: Optional[int] = None,
                    panel_version: Optional[str] = None,
                    include_legacy_panel: bool = True) -> Dict[str, tuple]:
        """各家族历史试次的 (|ic_gate|, |icir|) 分布，供家族内分位做累计参照池。

        [为什么需要 P1-2]
            批内分位在每批每族只有 3~15 条合格候选时样本太少（< _MIN_FAMILY_QUANTILE_N
            就退化为绝对门），"族内前 5%" 的名额随批次候选数摇摆。账本已累计上万条
            同族试次，把参照池扩到"账本同族历史 + 本批候选"，分位门槛才有稳定口径。

        口径:
            ic: 优先 gate_json['ic_gate']（quality/value 为行业+市值正交后的 IC）；
                neut 家族缺 ic_gate 的旧口径记录（裸 IC）不入池，避免两把尺子混用；
                其余家族缺 ic_gate 时回退 |ic_mean|。
            icir: 取 trials.icir（裸 ICIR，阈值口径本身即裸 ICIR）。
            排除 verdict ∈ {error, invalid, duplicate}（无有效指标）及非有限值。

        出参:
            {family: (ic_abs: np.ndarray, icir_abs: np.ndarray)}，仅含至少 20 条历史的家族。
        过滤:
            horizon / panel_version 非空时只统计同周期、同面板版本的历史试次。
        """
        neut = set(neut_families or ())
        acc: Dict[str, List[tuple]] = {}
        sql = (
            "SELECT family, ic_mean, icir, gate_json, verdict FROM trials "
            "WHERE verdict NOT IN ('error','invalid','duplicate') AND icir IS NOT NULL"
        )
        args: List = []
        if horizon is not None:
            sql += " AND horizon = ?"
            args.append(int(horizon))
        if panel_version:
            if include_legacy_panel:
                sql += " AND panel_version IN (?, ?, '')"
                args.extend([str(panel_version), LEGACY_PANEL_VERSION])
            else:
                sql += " AND panel_version = ?"
                args.append(str(panel_version))
        rows = self.conn.execute(sql, args).fetchall()
        if not rows and panel_version and include_legacy_panel:
            fallback_sql = (
                "SELECT family, ic_mean, icir, gate_json, verdict FROM trials "
                "WHERE verdict NOT IN ('error','invalid','duplicate') AND icir IS NOT NULL"
            )
            fallback_args: List = []
            if horizon is not None:
                fallback_sql += " AND horizon = ?"
                fallback_args.append(int(horizon))
            rows = self.conn.execute(fallback_sql, fallback_args).fetchall()
        for r in rows:
            icir = r["icir"]
            if icir is None or not math.isfinite(float(icir)):
                continue
            g: Dict = {}
            if r["gate_json"]:
                try:
                    g = json.loads(r["gate_json"])
                except Exception:
                    g = {}
            ic = g.get("ic_gate") if "ic_gate" in g else None
            if ic is None:
                if r["family"] in neut:
                    continue
                ic = r["ic_mean"]
            if ic is None or not math.isfinite(float(ic)):
                continue
            acc.setdefault(r["family"], []).append((abs(float(ic)), abs(float(icir))))
        out: Dict[str, tuple] = {}
        for fam, pairs in acc.items():
            if len(pairs) < 20:
                continue
            arr = np.asarray(pairs, dtype="float64")
            out[fam] = (arr[:, 0], arr[:, 1])
        return out

    # ── 多重检验校正 ──

    def _load_ic_matrix(self, family: Optional[str] = None,
                        horizon: Optional[int] = None,
                        panel_version: Optional[str] = None,
                        include_legacy_panel: bool = False,
                        weekly_ic_version: Optional[str] = None,
                        search_space_version: Optional[str] = None) -> List[np.ndarray]:
        """读取 trials 与人工评估的周频序列并集。

        入参:
            family/horizon/panel_version/include_legacy_panel: 上下文过滤条件。
            search_space_version: 非空时只读同一搜索空间的序列（人工评估无归属，不计）。
        出参:
            至少 20 周的序列列表，按 experiment_id 去重 trials 内的重复镜像。
        边界:
            trial_evaluations 中与 trials 相同 experiment_id 的行不重复计数；
            同表达式但不同 experiment_id 的人工调参/重评必须保留并参与相关性折算。
        """
        sql = (
            "SELECT experiment_id, ic_weekly, ic_weekly_dates FROM trials "
            "WHERE ic_weekly IS NOT NULL AND length(ic_weekly) > 0"
        )
        args: List = []
        if family:
            sql += " AND family = ?"
            args.append(family)
        if horizon is not None:
            sql += " AND horizon = ?"
            args.append(int(horizon))
        if panel_version:
            if include_legacy_panel:
                sql += " AND panel_version IN (?, ?, '')"
                args.extend([str(panel_version), LEGACY_PANEL_VERSION])
            else:
                sql += " AND panel_version = ?"
                args.append(str(panel_version))
        if weekly_ic_version:
            sql += " AND weekly_ic_version = ?"
            args.append(str(weekly_ic_version))
        space_sql, space_args = self._space_filter_sql(search_space_version)
        if space_sql:
            sql += space_sql
            args.extend(space_args)
        sql += " ORDER BY trial_id DESC"
        rows = self.conn.execute(sql, args).fetchall()
        pairs: List[tuple[Optional[list], np.ndarray]] = []
        seen_experiments: set[str] = set()
        for r in rows:
            arr = np.frombuffer(r["ic_weekly"], dtype=np.float32).astype(float)
            if arr.size >= 20:
                dates = None
                if r["ic_weekly_dates"]:
                    try:
                        parsed = json.loads(r["ic_weekly_dates"])
                        if isinstance(parsed, list) and len(parsed) == arr.size:
                            dates = [str(d)[:10] for d in parsed]
                    except (TypeError, ValueError):
                        dates = None
                pairs.append((dates, arr))
                eid = str(r["experiment_id"] or "").strip()
                if eid:
                    seen_experiments.add(eid)

        eval_cols = {
            r[1]
            for r in self.conn.execute("PRAGMA table_info(trial_evaluations)").fetchall()
        }
        has_eval_dates = "ic_weekly_dates" in eval_cols
        has_eval_space = "search_space_version" in eval_cols
        eval_dates_expr = "ic_weekly_dates" if has_eval_dates else "'' AS ic_weekly_dates"
        eval_sql = (
            f"SELECT experiment_id, ic_weekly, {eval_dates_expr} FROM trial_evaluations "
            "WHERE ic_weekly IS NOT NULL AND length(ic_weekly) > 0"
        )
        eval_args: List = []
        if family:
            eval_sql += " AND family = ?"
            eval_args.append(family)
        if horizon is not None:
            eval_sql += " AND horizon = ?"
            eval_args.append(int(horizon))
        if panel_version:
            if include_legacy_panel:
                eval_sql += " AND panel_version IN (?, ?, '')"
                eval_args.extend([str(panel_version), LEGACY_PANEL_VERSION])
            else:
                eval_sql += " AND panel_version = ?"
                eval_args.append(str(panel_version))
        if weekly_ic_version:
            eval_sql += " AND weekly_ic_version = ?"
            eval_args.append(str(weekly_ic_version))
        if space_sql:
            if has_eval_space:
                eval_sql += space_sql
                eval_args.extend(space_args)
            else:
                eval_sql += " AND 1 = 0"
        eval_sql += " ORDER BY evaluation_id DESC"
        for r in self.conn.execute(eval_sql, eval_args).fetchall():
            eid = str(r["experiment_id"] or "").strip()
            if eid and eid in seen_experiments:
                continue
            arr = np.frombuffer(r["ic_weekly"], dtype=np.float32).astype(float)
            if arr.size >= 20:
                dates = None
                if r["ic_weekly_dates"]:
                    try:
                        parsed = json.loads(r["ic_weekly_dates"])
                        if isinstance(parsed, list) and len(parsed) == arr.size:
                            dates = [str(d)[:10] for d in parsed]
                    except (TypeError, ValueError):
                        dates = None
                pairs.append((dates, arr))
                if eid:
                    seen_experiments.add(eid)
        # 全部序列均有日期时按公共周对齐（防不同批次结束日错位），否则保留原位置截尾口径
        return self._align_ic_entries(pairs, min_overlap=20)

    def effective_n(self, family: Optional[str] = None,
                    horizon: Optional[int] = None,
                    panel_version: Optional[str] = None,
                    include_legacy_panel: bool = True) -> float:
        """有效独立试次数。

        口径: N_eff = (Σλ)² / Σλ²，λ 为各试次周频 IC 序列相关矩阵的特征值
        （Li & Ji 2005 的有效独立检验数）。彼此高度相关的换皮表达式会被折算掉。

        实现 [2026-12-17 P1]:
            相关矩阵 corr = XXᵀ/T 是 n×n（当前 n≈1.2 万，直接特征分解 O(n³) 实测 ~74s、
            约 1.1GB 内存，且每批 summary 要算 2 次）。利用 XXᵀ 与 XᵀX 非零特征值相同，
            改在 T×T 的 Gram 矩阵上做特征分解（T=632 周），Σλ 与 Σλ² 数学上完全等价，
            实测耗时降到秒级，结果与旧实现逐位一致（selftest 校验）。

        出参:
            N_eff（≥1.0）；试次不足 2 条时返回实际条数。
        过滤:
            horizon / panel_version 非空时只读取同周期、同面板版本的 IC 序列。
        """
        return float(self.multiplicity_summary(
            family=family,
            horizon=horizon,
            panel_version=panel_version,
            include_legacy_panel=include_legacy_panel,
        )["n_eff"])

    @staticmethod
    def _effective_n_from_series(series: Sequence[np.ndarray]) -> float:
        """由周频 IC 序列列表计算有效独立试次数。"""
        n = len(series)
        if n == 0:
            return 0.0
        if n == 1:
            return 1.0
        # 对齐到最短长度（不同批次的周数可能略有差异）
        m = min(len(s) for s in series)
        mat = np.vstack([s[-m:] for s in series])
        mat = np.nan_to_num(mat, nan=0.0)
        # 剔除零方差列，避免相关矩阵奇异
        std = mat.std(axis=1)
        keep = std > 1e-12
        if keep.sum() < 2:
            return float(keep.sum())
        mat = (mat[keep] - mat[keep].mean(axis=1, keepdims=True)) / std[keep][:, None]
        # 特征值等价变换：corr 的 n 个特征值 = (XᵀX / T) 的 T 个特征值 + (n-T) 个 0
        gram = (mat.T @ mat) / float(mat.shape[1])
        eig = np.linalg.eigvalsh(gram)
        eig = np.clip(eig, 1e-12, None)
        return float((eig.sum() ** 2) / (eig ** 2).sum())

    def multiplicity_summary(
        self,
        family: Optional[str] = None,
        horizon: Optional[int] = None,
        panel_version: Optional[str] = None,
        include_legacy_panel: bool = True,
        search_space_version: Optional[str] = None,
    ) -> Dict:
        """汇总自动试次与人工评估的统一多重检验基数。

        入参:
            family/horizon/panel_version/include_legacy_panel: 与校正口径一致的过滤器。
            search_space_version: 只统计同一搜索空间的试次；None=全量累计（默认，最保守）。
        出参:
            n_trials: trials 表试次数；
            n_evaluation_only: 仅在 trial_evaluations 中的独立实验数；
            n_raw: 去重后的总实验数；
            n_eff: 基于周频 IC 相关性的有效独立次数；
            method: correlation_effective_n 或缺少序列时的显式 raw_count_fallback。
        边界:
            同 experiment_id 的 trials/trial_evaluations 镜像只计一次；
            旧口径周频序列只保留在 n_raw/legacy 标记，不进入相关性折算；
            当前口径缺失序列按独立试次保守叠加，无序列时退回原始计数并明确标注。
        说明:
            search_space_version 只切换统计范围，不改变算法；
            默认 None 表示"跨所有空间累计"，是唯一允许用于准入判定的口径。
        """
        space_sql, space_args = self._space_filter_sql(search_space_version)
        n_trials = self.count(
            family=family,
            horizon=horizon,
            panel_version=panel_version,
            include_legacy_panel=include_legacy_panel,
            extra_where=space_sql,
            extra_args=space_args,
        )
        t_sql = "SELECT experiment_id FROM trials WHERE experiment_id IS NOT NULL AND experiment_id != ''"
        t_args: List = []
        if family:
            t_sql += " AND family = ?"
            t_args.append(family)
        if horizon is not None:
            t_sql += " AND horizon = ?"
            t_args.append(int(horizon))
        if panel_version:
            if include_legacy_panel:
                t_sql += " AND panel_version IN (?, ?, '')"
                t_args.extend([str(panel_version), LEGACY_PANEL_VERSION])
            else:
                t_sql += " AND panel_version = ?"
                t_args.append(str(panel_version))
        if space_sql:
            t_sql += space_sql
            t_args.extend(space_args)
        trial_eids = {
            str(r["experiment_id"])
            for r in self.conn.execute(t_sql, t_args).fetchall()
            if r["experiment_id"]
        }
        eval_cols = {
            r[1]
            for r in self.conn.execute("PRAGMA table_info(trial_evaluations)").fetchall()
        }
        has_eval_space = "search_space_version" in eval_cols
        e_sql = "SELECT experiment_id FROM trial_evaluations WHERE 1=1"
        e_args: List = []
        if family:
            e_sql += " AND family = ?"
            e_args.append(family)
        if horizon is not None:
            e_sql += " AND horizon = ?"
            e_args.append(int(horizon))
        if panel_version:
            if include_legacy_panel:
                e_sql += " AND panel_version IN (?, ?, '')"
                e_args.extend([str(panel_version), LEGACY_PANEL_VERSION])
            else:
                e_sql += " AND panel_version = ?"
                e_args.append(str(panel_version))
        if space_sql:
            if has_eval_space:
                e_sql += space_sql
                e_args.extend(space_args)
            else:
                e_sql += " AND 1 = 0"
        eval_only = {
            str(r["experiment_id"])
            for r in self.conn.execute(e_sql, e_args).fetchall()
            if r["experiment_id"] and str(r["experiment_id"]) not in trial_eids
        }
        n_raw = int(n_trials + len(eval_only))
        legacy_where = (
            "ic_weekly IS NOT NULL AND length(ic_weekly) > 0 "
            "AND (weekly_ic_version IS NULL OR weekly_ic_version = '' "
            "OR weekly_ic_version != ?)"
        )
        tl_sql = f"SELECT COUNT(*) AS c FROM trials WHERE {legacy_where}"
        tl_args: List = [WEEKLY_IC_VERSION]
        el_sql = (
            "SELECT experiment_id, ic_weekly, weekly_ic_version "
            f"FROM trial_evaluations WHERE {legacy_where}"
        )
        el_args: List = [WEEKLY_IC_VERSION]
        if family:
            tl_sql += " AND family = ?"
            tl_args.append(family)
            el_sql += " AND family = ?"
            el_args.append(family)
        if horizon is not None:
            tl_sql += " AND horizon = ?"
            tl_args.append(int(horizon))
            el_sql += " AND horizon = ?"
            el_args.append(int(horizon))
        if panel_version:
            if include_legacy_panel:
                tl_sql += " AND panel_version IN (?, ?, '')"
                tl_args.extend([str(panel_version), LEGACY_PANEL_VERSION])
                el_sql += " AND panel_version IN (?, ?, '')"
                el_args.extend([str(panel_version), LEGACY_PANEL_VERSION])
            else:
                tl_sql += " AND panel_version = ?"
                tl_args.append(str(panel_version))
                el_sql += " AND panel_version = ?"
                el_args.append(str(panel_version))
        if space_sql:
            tl_sql += space_sql
            tl_args.extend(space_args)
            if has_eval_space:
                el_sql += space_sql
                el_args.extend(space_args)
            else:
                el_sql += " AND 1 = 0"
        legacy_trials = int(
            self.conn.execute(tl_sql, tl_args).fetchone()["c"]
        )
        legacy_eval_only = 0
        for row in self.conn.execute(el_sql, el_args).fetchall():
            eid = str(row["experiment_id"] or "").strip()
            if eid and eid in trial_eids:
                continue
            legacy_eval_only += 1
        legacy_weekly_ic_count = int(legacy_trials + legacy_eval_only)
        series = self._load_ic_matrix(
            family=family,
            horizon=horizon,
            panel_version=panel_version,
            include_legacy_panel=include_legacy_panel,
            weekly_ic_version=WEEKLY_IC_VERSION,
            search_space_version=search_space_version,
        )
        n_series = len(series)
        n_missing_series = max(n_raw - n_series, 0)
        series_coverage = float(n_series / n_raw) if n_raw > 0 else 0.0
        correlation_n = (
            self._effective_n_from_series(series) if n_series >= 2
            else (1.0 if n_series == 1 else 0.0)
        )
        if n_raw == 0:
            n_eff = 0.0
            method = "empty"
            reason = ""
        elif n_series == 0:
            # 无任何周频序列时无法估计相关性，退回原始计数而非静默归零。
            n_eff = float(n_raw)
            method = "raw_count_fallback_no_series"
            reason = "缺少全部周频 IC 序列，按原始试次数保守校正"
        elif n_missing_series > 0:
            # 缺失序列无法证明与已观测序列相关，保守当作独立试次叠加。
            n_eff = min(float(n_raw), max(correlation_n, 1.0) + n_missing_series)
            method = "partial_series_conservative"
            reason = (
                f"缺失 {n_missing_series}/{n_raw} 条周频 IC 序列，"
                "缺失项按独立试次保守计入"
            )
        else:
            n_eff = max(correlation_n, 1.0)
            method = "correlation_effective_n"
            reason = ""
        return {
            "n_trials": int(n_trials),
            "n_evaluation_only": int(len(eval_only)),
            "n_raw": n_raw,
            "n_eff": float(n_eff),
            "method": method,
            "reason": reason,
            "degradation_reason": reason,
            "n_series": int(n_series),
            "n_missing_series": int(n_missing_series),
            "series_coverage": float(series_coverage),
            "degraded": bool(n_missing_series > 0 or n_series == 0),
            "legacy_weekly_ic_count": legacy_weekly_ic_count,
            "requires_reevaluation": bool(legacy_weekly_ic_count > 0),
            "search_space_version": str(search_space_version or ""),
        }

    def multiplicity_by_search_space(
        self,
        family: Optional[str] = None,
        horizon: Optional[int] = None,
        panel_version: Optional[str] = None,
        include_legacy_panel: bool = True,
    ) -> List[Dict]:
        """按搜索空间版本分组给出多重检验基数，用于报告与族内对比。

        出参:
            每项 {search_space_version, n_trials, n_raw, n_eff, method}，按 n_raw 降序。
        说明:
            这是"同一批假设在哪个空间里被检验过"的台账视图。准入判定仍必须用
            correction_level(不带空间过滤) 的累计值，避免换空间重复领配额。
        边界:
            未标注空间的历史行归入 LEGACY_SEARCH_SPACE，不参与空间内相关性折算之外的推断。
        """
        rows = self.conn.execute(
            "SELECT COALESCE(search_space_version, '') AS space, COUNT(*) AS c "
            "FROM trials WHERE 1=1"
            + (" AND family = ?" if family else "")
            + (" AND horizon = ?" if horizon is not None else "")
            + (
                " AND panel_version IN (?, ?, '')" if panel_version and include_legacy_panel
                else (" AND panel_version = ?" if panel_version else "")
            )
            + " GROUP BY COALESCE(search_space_version, '') ORDER BY c DESC",
            (
                ([] if not family else [family])
                + ([] if horizon is None else [int(horizon)])
                + (
                    [] if not panel_version
                    else ([str(panel_version), LEGACY_PANEL_VERSION] if include_legacy_panel
                          else [str(panel_version)])
                )
            ),
        ).fetchall()
        out: List[Dict] = []
        for row in rows:
            space = str(row["space"] or "")
            summary = self.multiplicity_summary(
                family=family,
                horizon=horizon,
                panel_version=panel_version,
                include_legacy_panel=include_legacy_panel,
                search_space_version=space,
            )
            out.append({
                "search_space_version": space or LEGACY_SEARCH_SPACE,
                "n_trials": int(row["c"]),
                "n_raw": int(summary["n_raw"]),
                "n_eff": float(summary["n_eff"]),
                "method": summary["method"],
            })
        return out

    def correction_level(self, family: Optional[str] = None, alpha: float = 0.05,
                         horizon: Optional[int] = None,
                         panel_version: Optional[str] = None,
                         include_legacy_panel: bool = True,
                         search_space_version: Optional[str] = None) -> Dict:
        """按 Bonferroni 给出当前应使用的临界 |t|。

        出参:
            {n_raw, n_eff, t_crit, alpha, search_space_version}
        过滤:
            horizon / panel_version 同时作用于 n_raw 与 effective_n。
            search_space_version 仅供分析与报告：准入判定必须保持 None（跨空间累计）。
        说明:
            t_crit = Φ⁻¹(1 - α/(2·N_eff))。试次越多门槛越高，这是设计使然；
            若 N_eff 已大到让门槛不可达，应换字段/换家族，而不是放宽门槛。
        """
        summary = self.multiplicity_summary(
            family=family,
            horizon=horizon,
            panel_version=panel_version,
            include_legacy_panel=include_legacy_panel,
            search_space_version=search_space_version,
        )
        n_raw = summary["n_raw"]
        panel_scope = "all" if not panel_version else (
            "current+legacy" if include_legacy_panel else "current"
        )
        if n_raw == 0 and panel_version and include_legacy_panel:
            summary = self.multiplicity_summary(
                family=family,
                horizon=horizon,
                panel_version=None,
                include_legacy_panel=True,
                search_space_version=search_space_version,
            )
            n_raw = summary["n_raw"]
            panel_scope = "all_history_fallback"
        n_eff = max(float(summary["n_eff"]), 1.0)
        if n_eff <= 1.0 and panel_version and include_legacy_panel and n_raw > 0:
            all_hist = self.multiplicity_summary(
                family=family,
                horizon=horizon,
                panel_version=None,
                include_legacy_panel=True,
                search_space_version=search_space_version,
            )
            n_eff = max(float(all_hist["n_eff"]), 1.0)
            if panel_scope == "current+legacy":
                panel_scope = "all_history_fallback"
        try:
            from scipy.stats import norm

            t_crit = float(norm.ppf(1 - alpha / (2 * n_eff)))
        except Exception:
            # 无 scipy 时的粗近似（双尾 5% 附近）
            t_crit = 1.96 + math.sqrt(2 * math.log(max(n_eff, 1.0)))
        return {
            "n_raw": n_raw,
            "n_eff": n_eff,
            "t_crit": t_crit,
            "alpha": alpha,
            "panel_scope": panel_scope,
            "multiplicity_method": summary["method"],
            "multiplicity_reason": summary.get("reason", ""),
            "multiplicity_degraded": bool(summary.get("degraded", False)),
            "n_series": int(summary.get("n_series", 0)),
            "n_missing_series": int(summary.get("n_missing_series", 0)),
            "series_coverage": float(summary.get("series_coverage", 0.0)),
            "legacy_weekly_ic_count": int(
                summary.get("legacy_weekly_ic_count", 0)
            ),
            "requires_reevaluation": bool(
                summary.get("requires_reevaluation", False)
            ),
            "search_space_version": str(summary.get("search_space_version") or ""),
        }

    def bhy_step_up(self, p_values: Sequence[float], alpha: float = 0.05,
                    m_eff: Optional[float] = None,
                    search_space_version: Optional[str] = None) -> Dict:
        """Benjamini-Hochberg-Yekutieli（BHY）步进式 FDR 准入判定。

        入参:
            p_values: 本批候选因子的 p 值序列（单侧或双侧须由调用方统一口径并保持一致）。
            alpha: 目标 FDR 水平（0 < alpha < 1）。
            m_eff: 有效假设族大小；None 时取 multiplicity_summary 的相关性折算 n_eff，
                   且默认 search_space_version=None（跨空间累计），防止换批缩小基数。
            search_space_version: 仅诊断用空间过滤，默认 None。
        出参:
            {method, rejected(与输入等长的布尔列表), rejected_indices, k_rejected,
             p_cutoff, alpha_at_cutoff, m_eff, n_candidates, c_m, alpha}。
        边界:
            p_values 为空时返回全空结果；p 值越出 [0, 1] 或非有限值抛 ValueError。
            BHY 临界值依赖整批排序后的 p 值，**不能**化简成单一 t_crit，因此本方法
            返回准入掩码而非临界 t 值。
        注意:
            准入主门仍是 correction_level 的累计 Bonferroni；本方法仅作为候选批
            需要控制 FDR（而非 FWER）时的显式替代口径，调用方须自行声明所用方法。
        """
        if not (0.0 < float(alpha) < 1.0):
            raise ValueError(f"alpha 必须在 (0,1) 内，收到 {alpha}")
        arr = np.asarray(list(p_values), dtype=float)
        if arr.size == 0:
            return {
                "method": "bhy", "rejected": [], "rejected_indices": [],
                "k_rejected": 0, "p_cutoff": 0.0, "alpha_at_cutoff": 0.0,
                "m_eff": 0.0, "n_candidates": 0, "c_m": 0.0, "alpha": float(alpha),
            }
        if np.isnan(arr).any() or (arr < 0).any() or (arr > 1).any():
            raise ValueError("bhy_step_up 收到越界或非有限的 p 值")
        if m_eff is None:
            m_val = float(self.multiplicity_summary(
                search_space_version=search_space_version
            )["n_eff"])
        else:
            m_val = float(m_eff)
        m_val = max(m_val, float(len(arr)), 1.0)
        # 调和数 c(m) = Σ 1/j：小 m 精确求和，大 m 用渐近展开避免 O(m) 循环开销
        if m_val <= 100000:
            m_int = int(math.ceil(m_val))
            c_m = sum(1.0 / j for j in range(1, m_int + 1))
            m_val = float(m_int)
        else:
            c_m = math.log(m_val) + 0.5772156649015329 + 1.0 / (2.0 * m_val)
        order = np.argsort(arr, kind="stable")
        ranks = np.arange(1, len(arr) + 1, dtype=float)
        thresholds = ranks * float(alpha) / (m_val * c_m)
        eligible = np.nonzero(arr[order] <= thresholds)[0]
        k_rej = int(eligible[-1]) + 1 if eligible.size else 0
        mask = [False] * len(arr)
        for idx in order[:k_rej]:
            mask[int(idx)] = True
        p_cut = float(arr[order[k_rej - 1]]) if k_rej > 0 else 0.0
        return {
            "method": "bhy",
            "rejected": mask,
            "rejected_indices": [int(i) for i in np.flatnonzero(np.asarray(mask))],
            "k_rejected": k_rej,
            "p_cutoff": p_cut,
            "alpha_at_cutoff": float(k_rej * alpha / (m_val * c_m)) if k_rej else 0.0,
            "m_eff": float(m_val),
            "n_candidates": int(len(arr)),
            "c_m": float(c_m),
            "alpha": float(alpha),
        }

    def icir_history(self, limit: int = 2000, family: Optional[str] = None,
                     horizon: Optional[int] = None,
                     panel_version: Optional[str] = None,
                     include_legacy_panel: bool = True,
                     transform: str = "reported",
                     include_legacy_weekly: bool = False) -> List[float]:
        """读取带符号的历史 ICIR/Sharpe，用于 DSR 先验离散度估计。

        入参:
            limit: 最多读取的近期试次数。
            family/horizon/panel_version: 可选过滤条件。
            include_legacy_panel: 是否把历史面板版本纳入统计。
            transform: reported=沿用 trials.icir；weekly_raw_sharpe=直接从
                ic_weekly 计算周频 mean/std(ddof=1)；
                两者数值口径不同，DSR 必须显式指定同一变换。
            include_legacy_weekly: 仅排查旧账本时显式纳入旧口径周频序列；
                默认 False，旧 5 日块/末值序列不得混入同口径 DSR 历史。
        出参:
            有限、非零的带符号 ICIR 列表。
        说明:
            不取绝对值，避免半正态折叠低估试验间 SR 离散度。
        """
        if transform not in {"reported", "weekly_raw_sharpe"}:
            raise ValueError(f"不支持的历史 ICIR 变换: {transform}")
        if transform == "weekly_raw_sharpe":
            series = self._load_ic_matrix(
                family=family,
                horizon=horizon,
                panel_version=panel_version,
                include_legacy_panel=include_legacy_panel,
                weekly_ic_version=(
                    None if include_legacy_weekly else WEEKLY_IC_VERSION
                ),
            )
            out: List[float] = []
            for arr in series:
                values = np.asarray(arr, dtype=float)
                values = values[np.isfinite(values)]
                if values.size < 2:
                    continue
                std = float(np.std(values, ddof=1))
                if std <= 1e-12:
                    continue
                value = float(np.mean(values) / std)
                if math.isfinite(value) and value != 0.0:
                    out.append(value)
            return out[: max(int(limit), 1)]

        sql = "SELECT icir FROM trials WHERE icir IS NOT NULL AND icir != 0"
        args: List = []
        if family:
            sql += " AND family = ?"
            args.append(family)
        if horizon is not None:
            sql += " AND horizon = ?"
            args.append(int(horizon))
        if panel_version:
            if include_legacy_panel:
                sql += " AND panel_version IN (?, ?, '')"
                args.extend([str(panel_version), LEGACY_PANEL_VERSION])
            else:
                sql += " AND panel_version = ?"
                args.append(str(panel_version))
        sql += " ORDER BY trial_id DESC LIMIT ?"
        args.append(max(int(limit), 1))
        out: List[float] = []
        for row in self.conn.execute(sql, args).fetchall():
            try:
                value = float(row["icir"])
            except (TypeError, ValueError):
                continue
            if math.isfinite(value) and value != 0.0:
                out.append(value)
        if not family and horizon is None and not panel_version:
            return out[: max(int(limit), 1)]

        # 人工重评/调参只落在 trial_evaluations 时，也应进入 DSR 先验离散度。
        t_sql = (
            "SELECT experiment_id FROM trials "
            "WHERE experiment_id IS NOT NULL AND experiment_id != ''"
        )
        t_args: List = []
        e_sql = "SELECT experiment_id, metrics_json FROM trial_evaluations WHERE 1=1"
        e_args: List = []
        for clause, value in (("family", family), ("horizon", horizon)):
            if value is None or value == "":
                continue
            t_sql += f" AND {clause} = ?"
            t_args.append(int(value) if clause == "horizon" else value)
            e_sql += f" AND {clause} = ?"
            e_args.append(int(value) if clause == "horizon" else value)
        if panel_version:
            if include_legacy_panel:
                clause = " AND panel_version IN (?, ?, '')"
                vals = [str(panel_version), LEGACY_PANEL_VERSION]
            else:
                clause = " AND panel_version = ?"
                vals = [str(panel_version)]
            t_sql += clause
            t_args.extend(vals)
            e_sql += clause
            e_args.extend(vals)
        trial_eids = {
            str(r["experiment_id"])
            for r in self.conn.execute(t_sql, t_args).fetchall()
            if r["experiment_id"]
        }
        for row in self.conn.execute(e_sql, e_args).fetchall():
            eid = str(row["experiment_id"] or "")
            if eid and eid in trial_eids:
                continue
            try:
                metrics = json.loads(row["metrics_json"] or "{}")
                value = float(metrics.get("icir"))
            except (TypeError, ValueError, json.JSONDecodeError):
                continue
            if math.isfinite(value) and value != 0.0:
                out.append(value)
        return out[: max(int(limit), 1)]

    # ── 清单导出 ──

    def pending(self, verdict: str = "to_warehouse", limit: Optional[int] = None) -> List[Dict]:
        """按状态导出待处理清单（默认：待全量计算的因子）。"""
        sql = "SELECT fingerprint, expr_qlib, family, ic_mean, icir, verdict FROM trials WHERE verdict = ?"
        args: List = [verdict]
        if limit:
            sql += " LIMIT ?"
            args.append(limit)
        return [dict(r) for r in self.conn.execute(sql, args).fetchall()]

    def oos_access_count(self) -> int:
        """样本外访问次数（试次 + 显式访问日志）。

        入参: 无。
        出参: split='oos' 试次数与 oos_access_log 记录数之和。
        边界: 兼容旧账本仅写 split='oos' 的历史口径。
        异常: SQLite 查询失败时向上抛出，避免掩盖账本损坏。
        注意: 生产审计脚本必须在实际读取 OOS 后调用 record_oos_access。
        """
        legacy = int(
            self.conn.execute(
                "SELECT COUNT(*) AS c FROM trials WHERE split = 'oos'"
            ).fetchone()["c"]
        )
        logged = int(
            self.conn.execute(
                "SELECT COUNT(*) AS c FROM oos_access_log"
            ).fetchone()["c"]
        )
        return legacy + logged

    def record_oos_access(
        self,
        script: str,
        window_start: str,
        window_end: str,
        *,
        n_factors: int = 0,
        note: str = "",
        commit: bool = True,
    ) -> int:
        """记录一次样本外数据访问。

        入参:
            script: 访问入口脚本名。
            window_start/window_end: 绝对日期边界。
            n_factors: 本次访问涉及的因子数量。
            note: 可审计说明。
            commit: 是否立即提交。
        出参: 新增日志主键。
        边界: 只记录访问事实，不授权、不改变候选池状态。
        异常: SQLite 写入失败时向上抛出，由调用方 fail-closed。
        注意: 任何 2023+ 生产审计都应留下记录。
        """
        cur = self.conn.execute(
            """INSERT INTO oos_access_log(
                   script, window_start, window_end, n_factors, note, created_at
               ) VALUES (?, ?, ?, ?, ?, ?)""",
            (
                str(script or ""),
                str(window_start or "")[:10],
                str(window_end or "")[:10],
                int(n_factors or 0),
                str(note or ""),
                time.strftime("%Y-%m-%d %H:%M:%S"),
            ),
        )
        if commit:
            self.conn.commit()
        return int(cur.lastrowid)

    def summary(self) -> List[Dict]:
        """按家族 × 状态汇总，用于计算边际发现率。"""
        rows = self.conn.execute(
            """SELECT family, verdict, COUNT(*) AS n,
                      ROUND(AVG(ABS(ic_mean)), 5) AS avg_abs_ic,
                      ROUND(AVG(icir), 4) AS avg_icir
               FROM trials GROUP BY family, verdict ORDER BY family, n DESC"""
        ).fetchall()
        return [dict(r) for r in rows]

    def marginal_hit_rate(self, window: int = 1000, family: Optional[str] = None) -> float:
        """边际发现率：最近 window 条试次中，进入 to_warehouse 及更深状态的比例。

        用途: 判断语法空间是否见底。连续两日低于 0.1‰ 时应换字段或换模板。
        """
        sql = "SELECT verdict FROM trials WHERE 1=1"
        args: List = []
        if family:
            sql += " AND family = ?"
            args.append(family)
        sql += " ORDER BY trial_id DESC LIMIT ?"
        args.append(int(window))
        rows = self.conn.execute(sql, args).fetchall()
        if not rows:
            return 0.0
        deep = {"to_warehouse", "computed", "a_pass", "b_pass", "admit", "risk_stash"}
        return sum(1 for r in rows if r["verdict"] in deep) / len(rows)

    def close(self) -> None:
        self.conn.close()
