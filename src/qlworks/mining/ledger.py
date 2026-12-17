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


class Ledger:
    """试次账本。所有方法内部自行提交事务，适合脚本内反复调用。"""

    def __init__(self, db_path: Optional[str] = None):
        """入参 db_path 为 None 时落到 factor_data/mining/trials.db。"""
        if db_path is None:
            root = Path(__file__).resolve().parents[3]
            db_path = str(root / "factor_data" / "mining" / "trials.db")
        self.path = Path(db_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.path))
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.executescript(_SCHEMA)
        self.conn.commit()

    # ── 基础查询 ──

    def seen(self, fingerprint: str) -> Optional[Dict]:
        """指纹是否已试过；命中返回该行字典，否则 None。"""
        row = self.conn.execute(
            "SELECT * FROM trials WHERE fingerprint = ?", (fingerprint,)
        ).fetchone()
        return dict(row) if row else None

    def count(self, family: Optional[str] = None, verdict: Optional[str] = None) -> int:
        sql = "SELECT COUNT(*) AS c FROM trials WHERE 1=1"
        args: List = []
        if family:
            sql += " AND family = ?"
            args.append(family)
        if verdict:
            sql += " AND verdict = ?"
            args.append(verdict)
        return int(self.conn.execute(sql, args).fetchone()["c"])

    def fingerprints(self) -> set:
        """全部已试指纹，供生成阶段直接跳过，省掉重复解析与求值。"""
        return {r["fingerprint"] for r in
                self.conn.execute("SELECT fingerprint FROM trials").fetchall()}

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
        try:
            self.conn.execute(
                """INSERT INTO trials (
                    fingerprint, expr_qlib, engine, family, seed, gen_params, split,
                    sample_cfg, coverage, ic_mean, ic_std, icir, icir_nw, win_rate,
                    n_weeks, ic_weekly, max_corr_inlib, max_corr_name, verdict,
                    parent_ids, cost_seconds, gate_json, created_at, updated_at
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    rec.fingerprint, rec.expr_qlib, rec.engine, rec.family, rec.seed,
                    rec.gen_params, rec.split, rec.sample_cfg, rec.coverage, rec.ic_mean,
                    rec.ic_std, rec.icir, rec.icir_nw, rec.win_rate, rec.n_weeks, blob,
                    rec.max_corr_inlib, rec.max_corr_name, rec.verdict, rec.parent_ids,
                    rec.cost_seconds,
                    json.dumps(rec.extra, ensure_ascii=False) if rec.extra else "",
                    now, now,
                ),
            )
            if commit:
                self.conn.commit()
            return True
        except sqlite3.IntegrityError:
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
        gp = str(rec.gen_params or "")
        if "revived=1" not in gp:
            gp = (gp + ",revived=1").lstrip(",")
        self.conn.execute(
            """UPDATE trials SET expr_qlib = ?, engine = ?, family = ?, seed = ?,
                   gen_params = ?, split = ?, sample_cfg = ?, coverage = ?, ic_mean = ?,
                   ic_std = ?, icir = ?, icir_nw = ?, win_rate = ?, n_weeks = ?,
                   ic_weekly = ?, max_corr_inlib = ?, max_corr_name = ?, verdict = ?,
                   cost_seconds = ?, gate_json = ?, updated_at = ?
               WHERE fingerprint = ?""",
            (rec.expr_qlib, rec.engine, rec.family, rec.seed, gp, rec.split,
             rec.sample_cfg, rec.coverage, rec.ic_mean, rec.ic_std, rec.icir, rec.icir_nw,
             rec.win_rate, rec.n_weeks, blob, rec.max_corr_inlib, rec.max_corr_name,
             rec.verdict, rec.cost_seconds,
             json.dumps(rec.extra, ensure_ascii=False) if rec.extra else "",
             now, rec.fingerprint),
        )
        if commit:
            self.conn.commit()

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
        if commit:
            self.conn.commit()

    def family_pool(self, neut_families: Iterable[str] = ()) -> Dict[str, tuple]:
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
        """
        neut = set(neut_families or ())
        acc: Dict[str, List[tuple]] = {}
        rows = self.conn.execute(
            "SELECT family, ic_mean, icir, gate_json, verdict FROM trials "
            "WHERE verdict NOT IN ('error','invalid','duplicate') AND icir IS NOT NULL"
        ).fetchall()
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

    def _load_ic_matrix(self, family: Optional[str] = None) -> List[np.ndarray]:
        sql = "SELECT ic_weekly FROM trials WHERE ic_weekly IS NOT NULL AND length(ic_weekly) > 0"
        args: List = []
        if family:
            sql += " AND family = ?"
            args.append(family)
        rows = self.conn.execute(sql, args).fetchall()
        out = []
        for r in rows:
            arr = np.frombuffer(r["ic_weekly"], dtype=np.float32).astype(float)
            if arr.size >= 20:
                out.append(arr)
        return out

    def effective_n(self, family: Optional[str] = None) -> float:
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
        """
        series = self._load_ic_matrix(family)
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

    def correction_level(self, family: Optional[str] = None, alpha: float = 0.05) -> Dict:
        """按 Bonferroni 给出当前应使用的临界 |t|。

        出参:
            {n_raw, n_eff, t_crit, alpha}
        说明:
            t_crit = Φ⁻¹(1 - α/(2·N_eff))。试次越多门槛越高，这是设计使然；
            若 N_eff 已大到让门槛不可达，应换字段/换家族，而不是放宽门槛。
        """
        n_raw = self.count(family=family)
        n_eff = max(self.effective_n(family), 1.0)
        try:
            from scipy.stats import norm

            t_crit = float(norm.ppf(1 - alpha / (2 * n_eff)))
        except Exception:
            # 无 scipy 时的粗近似（双尾 5% 附近）
            t_crit = 1.96 + math.sqrt(2 * math.log(max(n_eff, 1.0)))
        return {"n_raw": n_raw, "n_eff": n_eff, "t_crit": t_crit, "alpha": alpha}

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
        """样本外访问次数（split='oos' 的试次条数），用于监控 OOS 被反复偷看。"""
        return int(
            self.conn.execute(
                "SELECT COUNT(*) AS c FROM trials WHERE split = 'oos'"
            ).fetchone()["c"]
        )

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