"""阶段事件流水护栏测试（2026-12-27）。

背景：粗筛结论此前只落 CSV、审计结论只落日志，383 条库因子"筛过被否"与
"从没筛过"无法区分。新增 factor_stage_events 单表事件流水后，需要保证：
    1. 表结构随建即用（旧库无需 ALTER），只增不改；
    2. 同一因子多阶段按时间可查询出完整时间线；
    3. 写失败不抛异常（旁路审计不得阻断评测主流程）；
    4. 环境变量可把事件重定向到临时库，测试不污染正式账本。

注意：本文件所有用例都通过 monkeypatch 设定 QLWORKS_STAGE_EVENTS_DB。
"""

from __future__ import annotations

import sqlite3

import pytest

from qlworks.mining import stage_events as SE


@pytest.fixture()
def ev_db(tmp_path, monkeypatch):
    """把事件库重定向到临时文件，返回路径。"""
    db = tmp_path / "events.db"
    monkeypatch.setenv("QLWORKS_STAGE_EVENTS_DB", str(db))
    return db


def test_record_event_creates_table_and_row(ev_db):
    assert SE.record_event(
        "UT_F1", "screened", "fail", reason_code="l1_fail",
        reason_text="L1 未过: icir=0.09", metrics={"ic": 0.01}, thresholds={"gate_l1": False},
        engine="ut",
    )
    rows = SE.query_events(name="UT_F1")
    assert len(rows) == 1
    assert rows[0]["stage"] == "screened" and rows[0]["verdict"] == "fail"
    assert rows[0]["reason_code"] == "l1_fail"
    assert '"ic": 0.01' in rows[0]["metrics_json"]


def test_chain_orders_by_stage_time(ev_db):
    """同一因子按 created_at 升序返回，能还原先筛后评的次序。"""
    SE.record_event("UT_F2", "screened", "pass", created_at="2026-12-26T10:00:00")
    SE.record_event("UT_F2", "deep_eval", "pass", created_at="2026-12-27T11:00:00")
    SE.record_event("UT_F2", "admission", "fail", reason_code="marginal_fail",
                    created_at="2026-12-27T12:00:00")
    chain = [r["stage"] for r in SE.query_events(name="UT_F2")]
    assert chain == ["screened", "deep_eval", "admission"]


def test_append_only_no_overwrite(ev_db):
    """同一因子同一关重复写只追加，不覆盖历史判定。"""
    SE.record_event("UT_F3", "admission", "fail", reason_code="corr_fail")
    SE.record_event("UT_F3", "admission", "pass")
    verdicts = [r["verdict"] for r in SE.query_events(name="UT_F3")]
    assert verdicts == ["fail", "pass"]


def test_write_failure_is_swallowed(tmp_path, monkeypatch):
    """库路径不可用（指向目录）时只返回 False + 日志，不得抛出异常。"""
    bad_dir = tmp_path / "is_a_dir"
    bad_dir.mkdir()
    monkeypatch.setenv("QLWORKS_STAGE_EVENTS_DB", str(bad_dir))
    assert SE.record_event("UT_F4", "screened", "fail") is False


def test_empty_name_skipped(ev_db):
    assert SE.record_event("", "screened", "fail") is False
    assert SE.query_events() == []


def test_record_events_batch(ev_db):
    n = SE.record_events([
        {"name": "UT_F5", "stage": "discovered", "verdict": "na"},
        {"name": "UT_F5", "stage": "screened", "verdict": "fail", "reason_code": "parse_fail"},
    ])
    assert n == 2
    con = sqlite3.connect(str(ev_db))
    try:
        assert con.execute("SELECT COUNT(*) FROM factor_stage_events").fetchone()[0] == 2
    finally:
        con.close()
