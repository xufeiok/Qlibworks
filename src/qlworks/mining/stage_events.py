"""因子阶段事件流水：把"每一关对每个因子做了什么判定"追加进 SQLite。

设计要点：
    1. 只增不改（append-only）。与 factor_assets.status 的"覆盖式当前状态"互补：
       status 只回答"现在在哪"，事件流水回答"怎么走到这里、被谁拦过几次、用什么阈值"。
    2. 一表通用：粗筛、深评、准入前审计、准入三关、监控、退休都写同一张
       factor_stage_events，用 stage 区分，避免每关各写一份 CSV 后无法联查。
    3. 写失败不阻断业务：事件流水是旁路审计，任何异常只记日志（与既有 fail-closed
       口径相反——这里丢一条审计记录比让整批评测失败代价更小，但会打印 WARNING）。

stage 取值（与 pipeline 顺序一致）：
    discovered      因子首次进仓库（有定义，尚无结论）
    screened        粗筛（可解析性、字段白名单、覆盖率、L1 统计门）
    deep_eval       深评（Walk-Forward、分档、分周期 IC/ICIR）
    pre_admit_audit 准入前审计（暴露审计 + 同质审计）
    admission       准入三关（相关性 → 组合净边际 → 方向一致）
    monitor         入池后监控
    retired         退休/归档

verdict 取值：
    pass / fail / error / na（不适用：如档位不足未进三关、组内无配对）
"""

from __future__ import annotations

import json
import logging
import os
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Optional

from qlworks.asset_catalog import _STAGE_EVENTS_DDL

logger = logging.getLogger(__name__)

STAGES = (
    "discovered",
    "screened",
    "deep_eval",
    "pre_admit_audit",
    "admission",
    "monitor",
    "retired",
)
VERDICTS = ("pass", "fail", "error", "na")

# 仓库根 = src/qlworks/mining/stage_events.py 的第 4 级父目录（parents[3]），
# parents[2] 是 src/，写进去会落在 src/factor_data（曾误建），必须返回到仓库根。
_DEFAULT_DB = Path(__file__).resolve().parents[3] / "factor_data" / "mining" / "trials.db"


def _db_path(db_path: Optional[str | Path] = None) -> Path:
    """解析事件库路径：显式入参 > 环境变量 > 主账本。

    环境变量 QLWORKS_STAGE_EVENTS_DB 供测试/旁路库重定向，避免用例污染正式账本。
    """
    if db_path is not None:
        return Path(db_path)
    env = os.environ.get("QLWORKS_STAGE_EVENTS_DB")
    if env:
        return Path(env)
    return _DEFAULT_DB


def _jsonify(value: Any) -> str:
    """把 dict/list/标量序列化为 JSON 文本；None 归零为空对象，避免写 "null"。"""
    if value is None:
        return "{}"
    if isinstance(value, str):
        return value if value.strip() else "{}"
    try:
        return json.dumps(value, ensure_ascii=False, default=str)
    except (TypeError, ValueError):
        return "{}"


def record_event(
    name: str,
    stage: str,
    verdict: str,
    *,
    reason_code: str = "",
    reason_text: str = "",
    metrics: Any = None,
    thresholds: Any = None,
    engine: str = "",
    run_id: str = "",
    artifact_path: str = "",
    created_at: Optional[str] = None,
    db_path: Optional[str | Path] = None,
) -> bool:
    """追加一条阶段事件。

    入参:
        name: 因子名（与 factor_assets.name / YAML name 一致）。
        stage: 见 STAGES；未登记的值照写，但记 WARNING（不拦截，方便新阶段试水）。
        verdict: 见 VERDICTS；同样只告警不拦截。
        reason_code / reason_text: 机器可判的原因码（如 pre_admit_homogeneity_fail）
            与人类可读解释（如"同组同质(最大|corr|=0.73>=0.70)"）。
        metrics / thresholds: 当次结论依据与当时的门限快照（dict 或 JSON 文本）。
        engine / run_id / artifact_path: 谁跑的、哪一次、证据文件在哪。
        created_at: ISO 时间；缺省取当前时间。
        db_path: 测试或旁路库用；缺省落在主账本。
    出参: 是否写入成功。
    异常: 全部内部消化并记日志——事件流水不得阻断评测主流程。
    """
    if not name:
        logger.warning("阶段事件缺少因子名，跳过写入 (stage=%s)", stage)
        return False
    if stage not in STAGES:
        logger.warning("未登记的事件阶段 %s（因子 %s），按原文写入", stage, name)
    if verdict not in VERDICTS:
        logger.warning("未登记的判定值 %s（因子 %s/%s），按原文写入", verdict, name, stage)
    ts = created_at or datetime.now().isoformat(timespec="seconds")
    try:
        db = _db_path(db_path)
        db.parent.mkdir(parents=True, exist_ok=True)
        con = sqlite3.connect(str(db), timeout=30.0)
        try:
            con.executescript(_STAGE_EVENTS_DDL)
            con.execute(
                "INSERT INTO factor_stage_events"
                "(name, stage, verdict, reason_code, reason_text, metrics_json,"
                " thresholds_json, engine, run_id, artifact_path, created_at)"
                " VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (
                    str(name), str(stage), str(verdict), str(reason_code or ""),
                    str(reason_text or ""), _jsonify(metrics), _jsonify(thresholds),
                    str(engine or ""), str(run_id or ""), str(artifact_path or ""), ts,
                ),
            )
            con.commit()
        finally:
            con.close()
        return True
    except Exception as exc:  # noqa: BLE001 旁路审计失败不阻断主流程
        logger.warning("阶段事件写入失败（%s/%s/%s）: %s", name, stage, verdict, exc)
        return False


def record_events(rows: Iterable[dict], db_path: Optional[str | Path] = None) -> int:
    """批量追加事件（回填历史结论用），返回成功条数。

    每行字段同 record_event 的关键字参数名（name/stage/verdict/reason_code/…）。
    """
    ok = 0
    for row in rows:
        payload = dict(row)
        if record_event(
            payload.pop("name"), payload.pop("stage"), payload.pop("verdict"),
            db_path=db_path, **payload,
        ):
            ok += 1
    return ok


def query_events(
    name: Optional[str] = None,
    stage: Optional[str] = None,
    verdict: Optional[str] = None,
    limit: int = 200,
    db_path: Optional[str | Path] = None,
) -> list[dict]:
    """按因子名/阶段/判定检索事件（按时间升序），供核实与排查。"""
    sql = (
        "SELECT event_id, name, stage, verdict, reason_code, reason_text,"
        " metrics_json, thresholds_json, engine, run_id, artifact_path, created_at"
        " FROM factor_stage_events WHERE 1=1"
    )
    params: list[Any] = []
    if name:
        sql += " AND name = ?"
        params.append(name)
    if stage:
        sql += " AND stage = ?"
        params.append(stage)
    if verdict:
        sql += " AND verdict = ?"
        params.append(verdict)
    sql += " ORDER BY created_at, event_id LIMIT ?"
    params.append(int(limit))
    db = _db_path(db_path)
    if not db.exists():
        return []
    con = sqlite3.connect(str(db), timeout=30.0)
    con.row_factory = sqlite3.Row
    try:
        con.executescript(_STAGE_EVENTS_DDL)
        return [dict(r) for r in con.execute(sql, params).fetchall()]
    finally:
        con.close()
