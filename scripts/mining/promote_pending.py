"""promote_pending.py — 账本 to_warehouse 队列 → 因子库队列 YAML → 深评(factor_screen) 衔接脚本。

[为什么需要 P1-3]
    快筛把因子判成 to_warehouse 后，只写当批的 mining_pending.yaml / pending_factors.json；
    下一批整批覆盖，旧批 to_warehouse 因子在因子库里找不到定义 → 深评入口
    (`factor_screen.py --factor-list ... --deep-eval --admit`) 根本消费不到，账本里
    累积 126 条放行积压、computed 仅 21 条。本脚本把"放行队列 → 深评"接成一步：

      1) 读账本 verdict='to_warehouse' 的试次（先进先出，按 trial_id 升序），
         重建定义（expr_qlib → grammar.parse → bridge.build_entries）；
      2) 写入 factor_data/factor_library/mining_queue.yaml（独立文件名，不覆盖
         mining_pending.yaml / mining_admitted.yaml，供因子库检索到定义）；
      3) 写因子名单 JSON factor_data/mining/deep_eval_queue.json（factor_screen 可读）；
      4) 默认只落盘并打印可复制命令（不调深评）；加 --run 直接调 factor_screen 子进程
         执行深评（--admit 透传三关准入）。深评/准入完成后由 factor_screen 的
         _sync_mining_ledger 把账本状态推进为 computed / admit，队列自动缩短。

用法:
    $env:PYTHONPATH="src"
    python scripts/mining/promote_pending.py                 # 生成队列文件(默认最多 10 条)+打印命令
    python scripts/mining/promote_pending.py --limit 5 --run --admit
    python scripts/mining/promote_pending.py --family quality --limit 3 --run --admit
"""
from __future__ import annotations

import argparse
import json
import os
import sqlite3
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List

import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from qlworks.mining import bridge  # noqa: E402
from qlworks.mining import grammar as G  # noqa: E402
from qlworks.mining.ledger import Ledger  # noqa: E402

FIVE_FAMS = ("quality", "value", "momentum_price", "sentiment", "risk")
QUEUE_YAML = ROOT / "factor_data" / "mining" / "mining_queue.yaml"
QUEUE_JSON = ROOT / "factor_data" / "mining" / "deep_eval_queue.json"
WAREHOUSE_DIR = ROOT / "factor_data" / "warehouse"


def _in_warehouse(fp: str) -> bool:
    """该指纹对应的因子在 factor_data/warehouse/<M_XXXXXXXX>/data.parquet 是否已存在。

    [P0-1 2026-12-17] 早期批次遗留：个别因子已全量算过落库，账本状态却停在
    to_warehouse（实测 M_40D6505F、M_86C9AB56）。若不再过滤，会被重复送去
    深评（每条约 3–8 分钟）。
    """
    return (WAREHOUSE_DIR / bridge.name_for(fp) / "data.parquet").exists()


def _admitted_fps() -> set:
    """已在 mining_admitted.yaml 里的 fingerprint（避免重复送深评）。"""
    try:
        data = bridge.load_admitted()
        return {str((f.get("mining_meta") or {}).get("fingerprint"))
                for f in data.get("factors", []) if (f.get("mining_meta") or {}).get("fingerprint")}
    except Exception:
        return set()


def _queue_rows(led: Ledger, family: str | None, limit: int):
    """取 to_warehouse 队列。

    出参: (run_rows, stale_rows, done_rows)
        run_rows:   当前 grammar 合法、可送深评的行（按 trial_id 先进先出）
        stale_rows: [(fingerprint, 原因), ...] 现行 grammar 复核不合法的旧口径放行条目
                    （旧语法曾放行的裸 Gt/Lt、量纲错配等，本次不送深评）
        done_rows:  warehouse 已有产物、无需重复深评的指纹列表
    """
    sql = ("SELECT trial_id, fingerprint, expr_qlib, family, ic_mean, icir, win_rate, "
           "coverage, gate_json FROM trials WHERE verdict = 'to_warehouse'")
    args: list = []
    if family:
        sql += " AND family = ?"
        args.append(family)
    sql += " ORDER BY trial_id ASC"
    rows = [dict(r) for r in led.conn.execute(sql, args).fetchall()]
    skip = _admitted_fps()
    out, stale, done = [], [], []
    for r in rows:
        if r["fingerprint"] in skip:
            continue
        if _in_warehouse(r["fingerprint"]):
            done.append(r["fingerprint"])
            continue
        try:
            node = G.parse(str(r["expr_qlib"]))
        except Exception as exc:
            stale.append((r["fingerprint"], f"parse: {exc}"))
            continue
        errs = G.validate(node)
        if errs:
            stale.append((r["fingerprint"], "; ".join(errs)[:180]))
            continue
        out.append(r)
    return (out[:limit] if limit > 0 else out), stale, done


def main() -> int:
    ap = argparse.ArgumentParser(description="账本 to_warehouse → 深评队列衔接")
    ap.add_argument("--limit", type=int, default=10, help="本次最多送深评的条数（0=全部）")
    ap.add_argument("--family", default=None, help="只取指定家族")
    ap.add_argument("--run", action="store_true", help="落盘后直接调用 factor_screen 深评")
    ap.add_argument("--admit", action="store_true", help="透传给 factor_screen：深评后执行三关准入")
    ap.add_argument("--walk-forward", action="store_true", help="透传给 factor_screen：Walk-Forward 模式")
    ap.add_argument("--prune-stale", action="store_true",
                    help="[P2-3] 把 to_warehouse 中按现行 grammar 复核不合法的旧口径条目"
                         "从队列剔除：账本 verdict 改为 fast_reject 并记 stale_prune 原因")
    args = ap.parse_args()

    led = Ledger()
    total_q = int(led.conn.execute(
        "SELECT COUNT(*) AS c FROM trials WHERE verdict='to_warehouse'").fetchone()["c"])
    rows, stale, done_wh = _queue_rows(led, args.family, args.limit)
    if done_wh:
        print(f"  [warehouse 去重] {len(done_wh)} 条 to_warehouse 在 warehouse 已有产物"
              f"（{', '.join(bridge.name_for(fp) for fp in done_wh[:6])}"
              f"{' ...' if len(done_wh) > 6 else ''}），已跳过不送深评")
    if stale:
        print(f"  [过期队列] to_warehouse 中 {len(stale)} 条按现行 grammar 已不合法（旧口径放行）")
        if args.prune_stale:
            for fp, why in stale:
                led.mark_verdict(fp, "fast_reject", commit=False, stale_prune=why)
            led.flush()
            print(f"  [过期队列] 已剔除 {len(stale)} 条（verdict→fast_reject，gate_json.stale_prune 留痕）")
        else:
            print("           加 --prune-stale 可把它们移出队列（账本改 fast_reject 并留痕）")
    if args.prune_stale and stale:
        # 剔除后重算队列剩余量（上面的 total_q 是剔除前快照）
        total_q = int(led.conn.execute(
            "SELECT COUNT(*) AS c FROM trials WHERE verdict='to_warehouse'").fetchone()["c"])
    if not rows:
        print(f"[队列为空] 账本 to_warehouse 共 {total_q} 条（family={args.family or '全部'}），无待深评项")
        led.close()
        return 0

    entries: List[dict] = []
    for r in rows:
        try:
            node = G.parse(str(r["expr_qlib"]))
        except Exception:
            continue
        try:
            g = json.loads(r.get("gate_json") or "{}")
        except Exception:
            g = {}
        fam = r.get("family") if r.get("family") in FIVE_FAMS else None
        entry = bridge.build_entries([{
            "fingerprint": r["fingerprint"], "node": node,
            "ic": r["ic_mean"], "icir": r["icir"],
            "win_rate": r.get("win_rate"), "coverage": r.get("coverage"),
            "horizon": g.get("horizon") or 5,
            "ic_5d": None,
        }], family=fam, engine="promote")[0]
        entries.append(entry)

    # 1) 队列 YAML（因子库只认 factor_data/factor_library/*.yaml，供 --factor-list 查定义）
    header = {
        "strategy_name": "mining_queue",
        "strategy_name_cn": "自动挖掘待深评队列",
        "description": "由 scripts/mining/promote_pending.py 维护；消费账本 to_warehouse 队列，"
                       "仅供 --factor-list 深评使用，不参与正式家族聚合。",
        "note": f"生成时间 {time.strftime('%Y-%m-%d %H:%M:%S')}；每次运行整文件覆盖为本批队列；"
                "深评完成后状态由账本 verdict 推进（computed/admit），队列自动出队。",
        "factors": entries,
    }
    QUEUE_YAML.parent.mkdir(parents=True, exist_ok=True)
    QUEUE_YAML.write_text(yaml.safe_dump(header, allow_unicode=True, sort_keys=False), encoding="utf-8")

    # 2) 因子名单 JSON
    by_fam: Dict[str, List[str]] = {}
    for e in entries:
        fam_e = str(e["category"]).rsplit("-", 1)[-1]
        by_fam.setdefault(fam_e, []).append(e["name"])
    bridge.write_factor_list(by_fam, path=str(QUEUE_JSON), extra={
        "source": "promote_pending",
        "queued": len(entries), "ledger_to_warehouse_total": total_q,
        "limit": args.limit, "family": args.family,
    })

    print(f"[队列] 账本 to_warehouse 共 {total_q} 条（family={args.family or '全部'}）"
          f" → 本次取 {len(entries)} 条")
    for e in entries:
        print(f"    {e['name']}  {e['category']}  h={e['mining_meta']['label_horizon']}d"
              f"  {e['expression']['qlib']}")
    print(f"  YAML: {QUEUE_YAML}")
    print(f"  名单: {QUEUE_JSON}")

    cmd = [sys.executable, str(ROOT / "scripts" / "training" / "factor_screen.py"),
           "--factor-list", str(QUEUE_JSON), "--deep-eval"]
    if args.admit:
        cmd.append("--admit")
    if args.walk_forward:
        cmd.append("--walk-forward")
    print("\n[下一步命令]\n  " + " ".join(f'"{c}"' if " " in c else c for c in cmd))
    if not args.run:
        led.close()
        return 0

    print("\n[执行] 调用 factor_screen 子进程深评 ...", flush=True)
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
    t0 = time.time()
    rc = subprocess.run(cmd, cwd=str(ROOT), env=env).returncode
    print(f"[执行结束] returncode={rc}  耗时 {time.time() - t0:.1f}s")

    # 回显本批因子在账本里的最新状态
    fps = [r["fingerprint"] for r in rows]
    q = ",".join("?" * len(fps))
    cur = led.conn.execute(
        f"SELECT verdict, COUNT(*) AS c FROM trials WHERE fingerprint IN ({q}) GROUP BY 1", fps)
    print("[账本状态] 本批: " + " / ".join(f"{r['verdict']}={r['c']}" for r in cur.fetchall()))
    rest = int(led.conn.execute(
        "SELECT COUNT(*) AS c FROM trials WHERE verdict='to_warehouse'").fetchone()["c"])
    print(f"[账本状态] 剩余 to_warehouse: {rest} 条")
    led.close()
    return rc


if __name__ == "__main__":
    sys.exit(main())