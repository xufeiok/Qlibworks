"""把历史粗筛结论回写进账本（事件流水 + 因子仓库 verdict），默认 dry-run。

背景：2026-12-26 那次粗筛只落了 CSV 与日志，383 条无账本结论的因子因此
既无法证明"筛过被否"，也无法和"从没筛过"区分。本脚本做一次性回填：
  ① 事件流水 stage=screened：逐条 status/reason/指标/证据 CSV 路径；
  ② warehouse/<name>/meta.json：verdict=fast_reject / screened_pass（只补空值）；
另外可选回填 stage=discovered（477 个仓库目录都有 meta.json 即视为已发现）。

用法：
    python scripts/mining/backfill_screen_verdicts.py                 # dry-run，只统计
    python scripts/mining/backfill_screen_verdicts.py --apply         # 实际写入
    python scripts/mining/backfill_screen_verdicts.py --apply --discovery
    python scripts/mining/backfill_screen_verdicts.py --apply --csv <其它粗筛CSV>

边界与约束：
    · CSV 首列带 BOM，必须 utf-8-sig 读；
    · meta.json 已有非空 verdict 一律不覆盖，仅追加事件；
    · 事件写入失败只告警，不阻断；脚本可重复执行（靠 trials.db 时间戳判断，不强去重）。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CSV = ROOT / "factor_data" / "mining" / "library_screen_20261226.csv"
WAREHOUSE = ROOT / "factor_data" / "warehouse"


def _load_events():
    """导入阶段事件模块（需 PYTHONPATH 含 src）。"""
    from qlworks.mining import stage_events as SE

    return SE


def _rows(csv_path: Path) -> list[dict]:
    """读取粗筛 CSV（utf-8-sig 以吃掉首列 BOM）。"""
    if not csv_path.exists():
        raise SystemExit(f"粗筛 CSV 不存在: {csv_path}")
    df = pd.read_csv(csv_path, encoding="utf-8-sig")
    return df.to_dict("records")


def _metric(r: dict) -> dict:
    """抽指标字段，剔除 NaN/None。"""
    keys = ("coverage", "nunique", "ic", "icir_nw", "icir_raw", "win_rate", "n_weeks",
            "gate_cov", "gate_nunique", "gate_ic", "gate_icir", "gate_winrate")
    out = {}
    for k in keys:
        v = r.get(k)
        if v is None or (isinstance(v, float) and pd.isna(v)):
            continue
        out[k] = float(v) if isinstance(v, (int, float)) else v
    return out


def _pool_names() -> set[str]:
    """已进候选池（factors/watchlist/rejected）的因子名：这些已有全链结论，不回写 verdict。"""
    p = ROOT / "factor_data" / "registry" / "candidate_pool.json"
    if not p.exists():
        return set()
    try:
        pool = json.loads(p.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return set()
    out = set()
    for key in ("factors", "watchlist", "rejected"):
        for e in pool.get(key) or []:
            n = str(e.get("name") or e.get("factor_name") or "")
            if n:
                out.add(n)
    return out


def _l1_reason(r: dict) -> str:
    """为 L1 未过者拼一条可读原因（粗筛当时没记 reason，只有各门布尔与指标）。"""
    parts = []
    for gate, metric in (("gate_cov", "coverage"), ("gate_nunique", "nunique"),
                         ("gate_ic", "ic"), ("gate_icir", "icir_nw"),
                         ("gate_winrate", "win_rate")):
        if r.get(gate) is False:
            v = r.get(metric)
            if v is None or (isinstance(v, float) and pd.isna(v)):
                parts.append(gate.replace("gate_", ""))
            else:
                parts.append(f"{gate.replace('gate_', '')}={float(v):.4g}")
    return ("L1 未过: " + ", ".join(parts)) if parts else "L1 未过（门槛未达标）"


def main() -> int:
    ap = argparse.ArgumentParser(description="回填历史粗筛结论到账本")
    ap.add_argument("--csv", default=str(DEFAULT_CSV), help="粗筛结果 CSV")
    ap.add_argument("--apply", action="store_true", help="实际写入（默认 dry-run）")
    ap.add_argument("--discovery", action="store_true",
                    help="同时回填 stage=discovered（warehouse 下有 meta.json 的目录）")
    args = ap.parse_args()

    SE = _load_events()
    rows = _rows(Path(args.csv))
    print(f"粗筛 CSV: {args.csv} → {len(rows)} 条")

    stat = {"pass": 0, "fail": 0, "parse_fail": 0, "eval_fail": 0, "no_field": 0, "l1_fail": 0}
    plan = []
    for r in rows:
        name = str(r.get("name") or "").strip()
        if not name:
            continue
        status = str(r.get("status") or "")
        l1 = bool(r.get("gate_l1"))
        passed = status == "ok" and l1
        reason_code = status if status != "ok" else ("l1_fail" if not l1 else "")
        reason = str(r.get("reason") or "")
        reason = "" if reason.lower() == "nan" else reason[:500]
        if not reason and reason_code == "l1_fail":
            reason = _l1_reason(r)
        stat["pass" if passed else (reason_code or "fail")] = \
            stat.get("pass" if passed else (reason_code or "fail"), 0) + 1
        plan.append((name, passed, reason_code, reason, _metric(r), r))

    print("分布: " + " | ".join(f"{k}={v}" for k, v in stat.items() if v))

    verdict_plan = []
    pool_names = _pool_names()
    skipped_pool = 0
    for name, passed, reason_code, reason, metrics, r in plan:
        if name in pool_names:
            skipped_pool += 1
            continue
        mp = WAREHOUSE / name / "meta.json"
        if not mp.exists():
            continue
        try:
            meta = json.loads(mp.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            print(f"  [跳过] {name}: meta.json 无法解析")
            continue
        if str(meta.get("verdict") or ""):
            continue
        verdict_plan.append((name, mp, passed, reason_code, reason))
    print(f"待写 verdict（原为空值且目录存在）: {len(verdict_plan)} 条"
          f"（跳过已在候选池 {skipped_pool} 条）")

    if not args.apply:
        print("\n[dry-run] 未写入。加 --apply 执行。抽样前 5 条：")
        for name, mp, passed, rc, reason in verdict_plan[:5]:
            print(f"  {name}: verdict={'screened_pass' if passed else 'fast_reject'} rc={rc} reason={reason[:60]}")
        return 0

    n_ev = 0
    for name, passed, reason_code, reason, metrics, _r in plan:
        if SE.record_event(
            name, "screened", "pass" if passed else "fail",
            reason_code=reason_code, reason_text=reason,
            metrics=metrics, thresholds={"gate_l1": passed},
            engine="backfill_screen_verdicts.py",
            artifact_path=str(Path(args.csv).resolve()),
        ):
            n_ev += 1
    print(f"[写] screened 事件 {n_ev}/{len(plan)} 条")

    n_v = 0
    for name, mp, passed, reason_code, reason in verdict_plan:
        meta = json.loads(mp.read_text(encoding="utf-8"))
        meta["verdict"] = "screened_pass" if passed else "fast_reject"
        meta["verdict_reason"] = reason or reason_code
        meta["verdict_source"] = "screen_library_factors.stage_one(backfill)"
        meta["screened_at"] = pd.Timestamp.now().isoformat(timespec="seconds")
        mp.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        n_v += 1
    print(f"[写] verdict 回写 {n_v} 条")

    if args.discovery:
        n_d = 0
        for d in sorted(WAREHOUSE.iterdir()):
            if not d.is_dir() or not (d / "meta.json").exists():
                continue
            if SE.record_event(
                d.name, "discovered", "na",
                reason_text="warehouse 已有定义（历史发现回填）",
                engine="backfill_screen_verdicts.py",
                artifact_path=str((d / "meta.json").resolve()),
            ):
                n_d += 1
        print(f"[写] discovered 事件 {n_d} 条")
    return 0


if __name__ == "__main__":
    sys.exit(main())
