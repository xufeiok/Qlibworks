"""2023+ 样本外「需处理」转人工复核清单的回归测试。

覆盖：
  1) OOS 方向翻转（含「样本外」红旗）→ 登记复核清单，且不删除、不退役、不移出候选池；
  2) 只有 2023 前问题（价格暴露）的「需处理」不进 OOS 复核清单（走隔离路径）；
  3) 幂等：重复登记保留 first_seen、更新 last_seen；无红旗时返回空且不写文件。
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))


@pytest.fixture(scope="module")
def audit_mod():
    """加载 audit_admitted_factors.py（scripts 目录不是包）。"""
    path = ROOT / "scripts" / "mining" / "audit_admitted_factors.py"
    spec = importlib.util.spec_from_file_location("audit_admitted_p3", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _entry(*, status: str, red_flags: list[str], oos_status: str = "") -> dict:
    """构造一条审计条目（只保留复核清单关心的字段）。"""
    return {
        "name": "M_TEST0001",
        "horizon": 20,
        "family": "momentum_price",
        "expression": "Mean($close, 5)",
        "oos_status": oos_status,
        "oos": {"ic_oos": -0.01, "icir_nw_oos": -0.4, "t_nw_oos": -1.2, "ic_is": 0.03},
        "verdict": {"status": status, "red_flags": red_flags, "warn_flags": []},
    }


def test_oos_flagged_factor_goes_to_review_not_retire(tmp_path, audit_mod, monkeypatch):
    """OOS 转「需处理」→ 只登记复核清单，不写候选池 retired。"""
    monkeypatch.setattr(audit_mod, "REVIEW_QUEUE", tmp_path / "admitted_audit" / "oos_review_watchlist.json")
    names = audit_mod.update_oos_review_watchlist({
        "M_TEST0001": _entry(status="需处理", red_flags=["2023+ 样本外方向翻转"], oos_status="预警-方向翻转"),
    })

    assert names == ["M_TEST0001"]
    payload = json.loads(audit_mod.REVIEW_QUEUE.read_text(encoding="utf-8"))
    rec = payload["factors"]["M_TEST0001"]
    assert rec["oos_status"] == "预警-方向翻转"
    assert rec["red_flags"] == ["2023+ 样本外方向翻转"]
    assert "人工复核" in rec["action"]
    assert "不自动退役" in rec["rule"]
    assert payload["_meta"]["count"] == 1
    # 复核清单不是候选池：不得出现退役动作字段
    assert "retired_at" not in rec and "retired_reason" not in rec


def test_pre_cutoff_only_issue_not_in_oos_review(tmp_path, audit_mod, monkeypatch):
    """仅 2023 前问题（价格暴露）的「需处理」不进 OOS 复核清单。"""
    monkeypatch.setattr(audit_mod, "REVIEW_QUEUE", tmp_path / "admitted_audit" / "oos_review_watchlist.json")
    names = audit_mod.update_oos_review_watchlist({
        "M_TEST0001": _entry(status="需处理", red_flags=["价格暴露门未过: price_r2=0.42>=0.30"]),
    })
    assert names == []
    assert not audit_mod.REVIEW_QUEUE.exists()


def test_review_watchlist_idempotent_keeps_first_seen(tmp_path, audit_mod, monkeypatch):
    """重复登记保留 first_seen，last_seen 更新；无红旗时不写文件。"""
    monkeypatch.setattr(audit_mod, "REVIEW_QUEUE", tmp_path / "admitted_audit" / "oos_review_watchlist.json")
    entry = {"M_TEST0001": _entry(status="需处理", red_flags=["2023+ 样本外方向翻转"])}

    audit_mod.update_oos_review_watchlist(entry)
    first = json.loads(audit_mod.REVIEW_QUEUE.read_text(encoding="utf-8"))
    first_seen = first["factors"]["M_TEST0001"]["first_seen"]

    audit_mod.update_oos_review_watchlist(entry)
    second = json.loads(audit_mod.REVIEW_QUEUE.read_text(encoding="utf-8"))
    assert second["factors"]["M_TEST0001"]["first_seen"] == first_seen
    assert second["_meta"]["count"] == 1

    # 全部通过时不改动已有清单
    before = audit_mod.REVIEW_QUEUE.read_text(encoding="utf-8")
    assert audit_mod.update_oos_review_watchlist({"M_TEST0001": _entry(status="通过", red_flags=[])}) == []
    assert audit_mod.REVIEW_QUEUE.read_text(encoding="utf-8") == before


def test_review_only_mode_reads_registry(tmp_path, audit_mod, monkeypatch):
    """--review-only 只读既有登记档刷新复核清单，返回 0。"""
    registry = tmp_path / "factor_audit_registry.json"
    registry.write_text(json.dumps({
        "_meta": {"updated_at": "2026-12-21T00:00:00"},
        "factors": {"M_TEST0001": _entry(status="需处理", red_flags=["2023+ 样本外方向翻转"])},
    }, ensure_ascii=False), encoding="utf-8")
    monkeypatch.setattr(audit_mod, "AUDIT_REGISTRY", registry)
    monkeypatch.setattr(audit_mod, "REVIEW_QUEUE", tmp_path / "oos_review_watchlist.json")

    assert audit_mod.main(["--review-only"]) == 0
    payload = json.loads(audit_mod.REVIEW_QUEUE.read_text(encoding="utf-8"))
    assert list(payload["factors"]) == ["M_TEST0001"]


def test_close_review_entry_idempotent_and_no_retire(tmp_path, audit_mod, monkeypatch):
    """显式关闭复核条目：移入 closed 区、幂等、不自动退役且不被后续审计重新登记。"""
    monkeypatch.setattr(audit_mod, "REVIEW_QUEUE", tmp_path / "oos_review_watchlist.json")
    entry = {"M_TEST0001": _entry(status="需处理", red_flags=["2023+ 样本外方向翻转"])}
    audit_mod.update_oos_review_watchlist(entry)

    closed = audit_mod.close_oos_review_entries(["M_TEST0001"], note="复查确认可继续观察")
    assert closed == ["M_TEST0001"]
    payload = json.loads(audit_mod.REVIEW_QUEUE.read_text(encoding="utf-8"))
    assert payload["factors"] == {}
    assert "M_TEST0001" in payload["closed"]
    rec = payload["closed"]["M_TEST0001"]
    assert rec["close_note"] == "复查确认可继续观察"
    assert rec["closed_by"] == "manual" and rec["closed_at"]
    assert payload["_meta"]["count"] == 0 and payload["_meta"]["closed_count"] == 1
    # 不产生退役动作字段（候选池与 factor_assets 均未被本函数修改）
    assert "retired_at" not in rec and "retired_reason" not in rec

    # 重复关闭幂等：不报错、不改内容
    before = audit_mod.REVIEW_QUEUE.read_text(encoding="utf-8")
    assert audit_mod.close_oos_review_entries(["M_TEST0001"]) == []
    assert audit_mod.close_oos_review_entries(["M_NOT_EXIST"]) == []
    assert audit_mod.REVIEW_QUEUE.read_text(encoding="utf-8") == before

    # 后续审计再次标红同一因子：已关闭条目保持关闭，不重新进入待复核区
    assert audit_mod.update_oos_review_watchlist(entry) == []
    payload2 = json.loads(audit_mod.REVIEW_QUEUE.read_text(encoding="utf-8"))
    assert payload2["factors"] == {} and "M_TEST0001" in payload2["closed"]


def test_close_review_cli_entrypoint(tmp_path, audit_mod, monkeypatch):
    """--close-review CLI 可关闭条目并输出备注，不改候选池，返回 0。"""
    monkeypatch.setattr(audit_mod, "REVIEW_QUEUE", tmp_path / "oos_review_watchlist.json")
    monkeypatch.setattr(audit_mod, "AUDIT_REGISTRY", tmp_path / "factor_audit_registry.json")
    audit_mod.update_oos_review_watchlist({
        "M_TEST0001": _entry(status="需处理", red_flags=["2023+ 样本外方向翻转"]),
        "M_TEST0002": _entry(status="需处理", red_flags=["2023+ 样本外 IDIR 衰减"]),
    })

    assert audit_mod.main(["--close-review", "M_TEST0001", "--close-note", "人工复核通过"]) == 0
    payload = json.loads(audit_mod.REVIEW_QUEUE.read_text(encoding="utf-8"))
    assert list(payload["factors"]) == ["M_TEST0002"]
    assert payload["closed"]["M_TEST0001"]["close_note"] == "人工复核通过"
    # 重复执行返回 0 且清单保持不变（幂等）
    before = audit_mod.REVIEW_QUEUE.read_text(encoding="utf-8")
    assert audit_mod.main(["--close-review", "M_TEST0001"]) == 0
    assert audit_mod.REVIEW_QUEUE.read_text(encoding="utf-8") == before
