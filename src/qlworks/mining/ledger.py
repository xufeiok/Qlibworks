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

# 历史试次未记录面板版本时统一归档到该标签，避免新版本过滤后把历史试次全部漏计。
LEGACY_PANEL_VERSION = "legacy_pre_pit_v1"
LEGACY_5D_LABEL_VERSION = "LABEL_5D_LEGACY"

# 试次状态机
VERDICTS = (
    "duplicate",     # 指纹已存在，未消耗算力
    "invalid",       # 语法/白名单/结构校验未通过
    "error",         # 求值异常（除零、字段缺失等）
    "fast_reject",   # 快筛未过门槛
    "redundant",     # 与库内已有因子高度冗余（IC 序列相关超阈值）
    "deferred",      # 快筛通过但被当日配额截断，未进下游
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
    engine        TEXT    DEFAULT 'template',
    family        TEXT    DEFAULT 'other',
    seed          INTEGER DEFAULT 0,
    gen_params    TEXT    DEFAULT '',
    split         TEXT    DEFAULT 'mine',
    sample_cfg    TEXT    DEFAULT '',
    horizon       INTEGER,
    label_version TEXT    DEFAULT '',
    panel_version TEXT    DEFAULT '',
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
    max_corr_inlib: Optional[float] = None
    max_corr_name: str = ""
    verdict: str = "invalid"
    parent_ids: str = ""
    cost_seconds: Optional[float] = None
    extra: Dict[str, str] = field(default_factory=dict)
    experiment_id: str = ""
    experiment_identity: Dict[str, object] = field(default_factory=dict)


class Ledger:
    """试次账本。所有方法内部自行提交事务，适合脚本内反复调用。"""

    def __init__(self, db_path: Optional[str] = None):
        """入参 db_path 为 None 时落到 factor_data/mining/trials.db。"""
        if db_path is None:
            root = Path(__file__).resolve().parents[3]
            db_path = str(root / "factor_data" / "mining" / "trials.db")
        self.path = Path(db_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.path), timeout=30.0)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA busy_timeout=30000")
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.executescript(_SCHEMA)
        self._migrate_schema()
        self.conn.commit()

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

    # ── 基础查询 ──

    def seen(self, fingerprint: str) -> Optional[Dict]:
        """指纹是否已试过；命中返回该行字典，否则 None。"""
        row = self.conn.execute(
            "SELECT * FROM trials WHERE fingerprint = ?", (fingerprint,)
        ).fetchone()
        return dict(row) if row else None

    def count(self, family: Optional[str] = None, verdict: Optional[str] = None,
              horizon: Optional[int] = None, panel_version: Optional[str] = None,
              include_legacy_panel: bool = False) -> int:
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
        sql = "SELECT DISTINCT fingerprint FROM trial_evaluations WHERE 1=1"
        args: List = []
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
    ) -> None:
        """写入或刷新一条实验身份历史；同一 experiment_id 幂等更新。"""
        if not experiment_id:
            return
        self.conn.execute(
            """INSERT INTO trial_evaluations(
                experiment_id, fingerprint, grammar_version, cost_model_version,
                panel_version, label_version, identity_json, verdict,
                metrics_json, created_at, updated_at
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?)
               ON CONFLICT(experiment_id) DO UPDATE SET
                fingerprint=excluded.fingerprint,
                grammar_version=excluded.grammar_version,
                cost_model_version=excluded.cost_model_version,
                panel_version=excluded.panel_version,
                label_version=excluded.label_version,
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
        experiment_id = self._resolve_experiment_id(rec, identity)
        try:
            self.conn.execute(
                """INSERT INTO trials (
                    fingerprint, expr_qlib, engine, family, seed, gen_params, split,
                    sample_cfg, horizon, label_version, panel_version,
                    coverage, ic_mean, ic_std, icir, icir_nw, win_rate,
                    n_weeks, ic_weekly, max_corr_inlib, max_corr_name, verdict,
                    parent_ids, cost_seconds, gate_json, experiment_id,
                    identity_json, created_at, updated_at
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    rec.fingerprint, rec.expr_qlib, rec.engine, rec.family, rec.seed,
                    rec.gen_params, rec.split, rec.sample_cfg, horizon,
                    rec.label_version, rec.panel_version,
                    rec.coverage, rec.ic_mean, rec.ic_std, rec.icir, rec.icir_nw,
                    rec.win_rate, rec.n_weeks, blob,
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
        experiment_id = self._resolve_experiment_id(rec, identity)
        self.conn.execute(
            """UPDATE trials SET expr_qlib = ?, engine = ?, family = ?, seed = ?,
                   gen_params = ?, split = ?, sample_cfg = ?, horizon = ?,
                   label_version = ?, panel_version = ?, coverage = ?, ic_mean = ?,
                   ic_std = ?, icir = ?, icir_nw = ?, win_rate = ?, n_weeks = ?,
                   ic_weekly = ?, max_corr_inlib = ?, max_corr_name = ?, verdict = ?,
                   cost_seconds = ?, gate_json = ?, experiment_id = ?,
                   identity_json = ?, updated_at = ?
               WHERE fingerprint = ?""",
            (rec.expr_qlib, rec.engine, rec.family, rec.seed, gp, rec.split,
             rec.sample_cfg, horizon, rec.label_version, rec.panel_version,
             rec.coverage, rec.ic_mean, rec.ic_std, rec.icir, rec.icir_nw,
             rec.win_rate, rec.n_weeks, blob, rec.max_corr_inlib, rec.max_corr_name,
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
    ) -> None:
        """写入独立实验身份评估，不覆盖 trials 的最新快筛状态。

        入参:
            fingerprint: 表达式指纹。
            experiment_id: 实验唯一标识；空值时从 identity 重算。
            identity: 统一实验身份字典。
            verdict: 本次实验结论；必须属于状态机枚举。
            metrics: 可审计指标字典。
            commit: 是否立即提交。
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
                        include_legacy_panel: bool = False) -> List[np.ndarray]:
        sql = "SELECT ic_weekly FROM trials WHERE ic_weekly IS NOT NULL AND length(ic_weekly) > 0"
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
        rows = self.conn.execute(sql, args).fetchall()
        out = []
        for r in rows:
            arr = np.frombuffer(r["ic_weekly"], dtype=np.float32).astype(float)
            if arr.size >= 20:
                out.append(arr)
        return out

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
        series = self._load_ic_matrix(
            family=family, horizon=horizon, panel_version=panel_version,
            include_legacy_panel=include_legacy_panel,
        )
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

    def correction_level(self, family: Optional[str] = None, alpha: float = 0.05,
                         horizon: Optional[int] = None,
                         panel_version: Optional[str] = None,
                         include_legacy_panel: bool = True) -> Dict:
        """按 Bonferroni 给出当前应使用的临界 |t|。

        出参:
            {n_raw, n_eff, t_crit, alpha}
        过滤:
            horizon / panel_version 同时作用于 n_raw 与 effective_n。
        说明:
            t_crit = Φ⁻¹(1 - α/(2·N_eff))。试次越多门槛越高，这是设计使然；
            若 N_eff 已大到让门槛不可达，应换字段/换家族，而不是放宽门槛。
        """
        n_raw = self.count(
            family=family, horizon=horizon, panel_version=panel_version,
            include_legacy_panel=include_legacy_panel,
        )
        panel_scope = "all" if not panel_version else (
            "current+legacy" if include_legacy_panel else "current"
        )
        if n_raw == 0 and panel_version and include_legacy_panel:
            n_raw = self.count(family=family, horizon=horizon, panel_version=None)
            panel_scope = "all_history_fallback"
        n_eff = max(
            self.effective_n(
                family=family, horizon=horizon, panel_version=panel_version,
                include_legacy_panel=include_legacy_panel,
            ),
            1.0,
        )
        if n_eff <= 1.0 and panel_version and include_legacy_panel:
            n_eff = max(
                self.effective_n(family=family, horizon=horizon, panel_version=None),
                1.0,
            )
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
        }

    def icir_history(self, limit: int = 2000, family: Optional[str] = None,
                     horizon: Optional[int] = None,
                     panel_version: Optional[str] = None,
                     include_legacy_panel: bool = True) -> List[float]:
        """读取带符号的历史 ICIR，用于 DSR 先验离散度估计。

        入参:
            limit: 最多读取的近期试次数。
            family/horizon/panel_version: 可选过滤条件。
            include_legacy_panel: 是否把历史面板版本纳入统计。
        出参:
            有限、非零的带符号 ICIR 列表。
        说明:
            不取绝对值，避免半正态折叠低估试验间 SR 离散度。
        """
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
        return out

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
