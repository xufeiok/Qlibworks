"""把账本（factor_assets）与历史审计 CSV 的既有结论回填成阶段事件。

用途：factor_stage_events 是 2026-12-27 才建的表，此前 94 条资产的深评/准入结论
只存在 factor_assets.status 与 trials 表里，事件流水查不到。本脚本按资产现状
补 deep_eval / admission / retired 事件，并按审计 CSV 补 pre_admit_audit 事件，
让每个因子都有一条"从发现到结论"的时间线。

用法：
    python scripts/mining/backfill_stage_events_from_ledger.py            # dry-run
    python scripts/mining/backfill_stage_events_from_ledger.py --apply

边界：
    · 时间戳取 factor_assets 的 created_at/updated_at（已存在历史时间就按历史排）；
    · 幂等性由"同 name+stage+verdict+created_at"人工判断承担，脚本不自动去重，
      因此不要在同一份账本上反复执行（如需重跑，先删对应事件）。
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DB = ROOT / "factor_data" / "mining" / "trials.db"
AUDIT_CSVS = [
    ROOT / "factor_data" / "mining" / "pre_admit_audit_fullchain_20261226.csv",
    ROOT / "factor_data" / "mining" / "pre_admit_audit_20261227.csv",
]

# 资产状态 → 事件判定（见 docs/准入基础设施修复_20261227.md 的口径表）
_STATUS_PLAN = {
    "admitted": ("admission", "pass", "status_admitted"),
    "watch": ("admission", "na", "status_watchlist"),
    "rejected": ("admission", "fail", "status_rejected"),
    "selected": ("admission", "na", "status_selected_not_admitted"),
    "risk_staged": ("admission", "na", "status_risk_staged"),
}


def _load_events():
    from qlworks.mining import stage_events as SE

    return SE


def _plan_from_ledger() -> list[dict]:
    """按 factor_assets 现状生成事件行（deep_eval + admission + retired）。"""
    con = sqlite3.connect(str(DB), timeout=30.0)
    con.row_factory = sqlite3.Row
    try:
        rows = [dict(r) for r in con.execute(
            "SELECT name, status, tier, direction, label_horizon, metrics_json,"
            " created_at, updated_at, admitted_at, retired_at FROM factor_assets"
        ).fetchall()]
    finally:
        con.close()

    out = []
    for r in rows:
        tier = str(r.get("tier") or "")
        try:
            metrics = json.loads(r.get("metrics_json") or "{}")
        except Exception:  # noqa: BLE001
            metrics = {}
        ts = str(r.get("updated_at") or r.get("created_at") or "") or None
        deep_pass = tier in ("core", "satellite")
        out.append({
            "name": r["name"], "stage": "deep_eval",
            "verdict": "pass" if deep_pass else ("fail" if tier else "na"),
            "reason_code": f"tier_{tier or 'none'}",
            "reason_text": f"账本回填：深评档位={tier or '无记录'}",
            "metrics": {
                "tier": tier, "direction": r.get("direction"),
                "label_horizon": r.get("label_horizon"),
                "ic_mean": metrics.get("ic_mean"),
                "icir_nw": metrics.get("icir_nw"),
            },
            "engine": "factor_assets(backfill)", "created_at": ts,
        })
        stage, verdict, code = _STATUS_PLAN.get(
            str(r.get("status") or ""), ("admission", "na", "status_other")
        )
        out.append({
            "name": r["name"], "stage": stage, "verdict": verdict,
            "reason_code": code,
            "reason_text": f"账本回填：资产状态={r.get('status')}",
            "metrics": {"status": r.get("status"), "tier": tier,
                        "admitted_at": r.get("admitted_at")},
            "engine": "factor_assets(backfill)", "created_at": ts,
        })
        if r.get("retired_at"):
            out.append({
                "name": r["name"], "stage": "retired", "verdict": "na",
                "reason_code": "retired", "reason_text": "账本回填：已退休",
                "metrics": {"status": r.get("status")},
                "engine": "factor_assets(backfill)", "created_at": str(r["retired_at"]),
            })
    return out


def _plan_from_audit() -> list[dict]:
    """按历史准入前审计 CSV 生成 pre_admit_audit 事件（只取有 name 的行）。"""
    out = []
    for p in AUDIT_CSVS:
        if not p.exists():
            continue
        try:
            df = pd.read_csv(p, encoding="utf-8-sig")
        except Exception as exc:  # noqa: BLE001
            print(f"  [跳过] {p.name} 读取失败: {exc}")
            continue
        for r in df.to_dict("records"):
            name = str(r.get("name") or r.get("factor_name") or "").strip()
            if not name:
                continue
            status = str(r.get("status") or "")
            out.append({
                "name": name, "stage": "pre_admit_audit",
                "verdict": "pass" if status.lower() == "pass" else "fail",
                "reason_code": str(r.get("skip_code") or "") or ("pass" if status.lower() == "pass" else "fail"),
                "reason_text": str(r.get("reasons") or "")[:500],
                "metrics": {"max_abs_corr": r.get("max_abs_corr"), "peer": r.get("peer"),
                            "family": r.get("family"), "horizon": r.get("horizon")},
                "engine": "pre_admit_audit.csv(backfill)",
                "artifact_path": str(p.resolve()),
            })
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="从账本与审计 CSV 回填阶段事件")
    ap.add_argument("--apply", action="store_true", help="实际写入（默认 dry-run）")
    args = ap.parse_args()
    SE = _load_events()

    ledger = _plan_from_ledger()
    audit = _plan_from_audit()
    print(f"账本事件 {len(ledger)} 条 / 审计 CSV 事件 {len(audit)} 条")
    for row in ledger[:3] + audit[:3]:
        print(f"  {row['name']:24s} {row['stage']:16s} {row['verdict']:5s} {row['reason_code']}")
    if not args.apply:
        print("\n[dry-run] 未写入。加 --apply 执行。")
        return 0

    ok = SE.record_events(ledger) + SE.record_events(audit)
    print(f"[写] 事件 {ok}/{len(ledger) + len(audit)} 条")
    return 0


if __name__ == "__main__":
    sys.exit(main())
