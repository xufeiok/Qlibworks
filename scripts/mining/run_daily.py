"""run_daily.py — 因子自动挖掘日批编排（P0-3 无人值守入口）。

[定位]
    把原先分散的三步串成一条可定时执行的流水线：
      1) 快筛挖掘  scripts/mining/mine_factors.py   （随机种子按日期派生，日批不同）
      2) 深评+准入 scripts/mining/promote_pending.py --limit N --run [--admit]
      3) 收尾汇总  账本 verdict 分布 + 本批摘要 → factor_data/mining/_runs/<日期>/run_report.json

[用法]
    $env:PYTHONPATH="src"
    python scripts/mining/run_daily.py                    # 完整一轮（默认 budget=3000, 深评 2 条）
    python scripts/mining/run_daily.py --skip-mine        # 只推进积压队列的深评
    python scripts/mining/run_daily.py --skip-promote     # 只挖不快评
    python scripts/mining/run_daily.py --budget 500 --promote-limit 1 --admit

[注意]
    - 同一时间只允许一轮在跑：factor_data/mining/_runs/run.lock 存在且 12h 内更新则拒绝
      启动（--force 可强跑，用于确认上次异常中断后手工续跑）。
    - 任一步子进程非 0 退出，汇总仍会写 run_report.json（便于排查），但本脚本返回非 0。
    - Windows 定时任务示例（每天 22:30）：
      schtasks /Create /SC DAILY /ST 22:30 /TN "QlibMiningDaily" /TR ^
        "powershell -NoProfile -Command \"$env:PYTHONPATH='E:\\Quant\\Qlibworks\\src'; & 'E:\\Conda_env\\Qlib_env\\python.exe' 'E:\\Quant\\Qlibworks\\scripts\\mining\\run_daily.py'\""
"""
from __future__ import annotations

import argparse
import json
import os
import sqlite3
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PY = sys.executable
MINING_DIR = ROOT / "factor_data" / "mining"
RUNS_DIR = MINING_DIR / "_runs"
LOCK_FILE = RUNS_DIR / "run.lock"
LEDGER_DB = MINING_DIR / "trials.db"
LOCK_MAX_AGE_SEC = 12 * 3600


def _tee_run(cmd: list[str], log_path: Path, env: dict) -> int:
    """执行子进程并把 stdout/stderr 落盘到 log_path；返回退出码。"""
    t0 = time.time()
    with open(log_path, "a", encoding="utf-8") as fh:
        fh.write("\n$ " + " ".join(cmd) + "\n")
        fh.flush()
        rc = subprocess.run(cmd, cwd=str(ROOT), env=env, stdout=fh,
                            stderr=subprocess.STDOUT).returncode
        fh.write(f"\n[exit] rc={rc} elapsed={time.time() - t0:.1f}s\n")
    print(f"  -> 日志 {log_path.name}  rc={rc}  耗时 {time.time() - t0:.1f}s", flush=True)
    return rc


def _ledger_counts() -> dict:
    """读账本各 verdict 计数（只读，不建表；DB 不存在返回空 dict）。"""
    if not LEDGER_DB.exists():
        return {}
    try:
        conn = sqlite3.connect(f"file:{LEDGER_DB}?mode=ro", uri=True)
        try:
            rows = conn.execute("SELECT verdict, COUNT(*) FROM trials GROUP BY 1").fetchall()
            return {str(k): int(v) for k, v in rows}
        finally:
            conn.close()
    except Exception as exc:
        return {"_error": str(exc)}


def _latest_summary() -> str | None:
    """本批 mine_factors 产出的最新摘要 JSON 路径（无则 None）。"""
    cands = sorted(MINING_DIR.glob("mine_summary_*.json"), key=lambda p: p.stat().st_mtime)
    return str(cands[-1]) if cands else None


def _lock_ok(force: bool) -> bool:
    """检查运行锁：未过期的锁存在时返回 False（除非 force）。"""
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    if LOCK_FILE.exists() and not force:
        age = time.time() - LOCK_FILE.stat().st_mtime
        if age < LOCK_MAX_AGE_SEC:
            print(f"[锁定] {LOCK_FILE} 存在（{age / 60:.1f} 分钟前更新），"
                  f"疑似上一轮仍在跑；等待或加 --force", flush=True)
            return False
    LOCK_FILE.write_text(json.dumps({
        "pid": os.getpid(), "started_at": datetime.now().isoformat(timespec="seconds"),
    }, ensure_ascii=False), encoding="utf-8")
    return True


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="因子自动挖掘日批编排（快筛 → 深评准入 → 汇总）")
    ap.add_argument("--budget", type=int, default=3000, help="快筛试次预算（默认 3000）")
    ap.add_argument("--family", default="auto", help="快筛家族（auto/quality/value/...）")
    ap.add_argument("--seed", type=int, default=0, help="随机种子；0=按日期 YYYYMMDD 派生")
    ap.add_argument("--revive-deferred", type=int, default=20, help="从 deferred 池复活的条数")
    ap.add_argument("--promote-limit", type=int, default=2, help="深评队列本批条数（每条约 5-10 分钟）")
    ap.add_argument("--admit", dest="admit", action="store_true", default=True,
                    help="深评后走三关准入（默认开）")
    ap.add_argument("--no-admit", dest="admit", action="store_false", help="只深评不准入")
    ap.add_argument("--walk-forward", action="store_true", help="深评启用 Walk-Forward（更慢）")
    ap.add_argument("--skip-mine", action="store_true", help="跳过快筛挖掘")
    ap.add_argument("--skip-promote", action="store_true", help="跳过深评")
    ap.add_argument("--force", action="store_true", help="忽略未过期运行锁强跑")
    args = ap.parse_args(argv)

    if not _lock_ok(args.force):
        return 2
    day = datetime.now().strftime("%Y%m%d")
    run_dir = RUNS_DIR / day
    run_dir.mkdir(parents=True, exist_ok=True)
    seed = args.seed or int(day)
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")

    t_start = time.time()
    report: dict = {"day": day, "seed": seed, "args": vars(args),
                    "started_at": datetime.now().isoformat(timespec="seconds"), "stages": {}}
    print(f"=== run_daily {day}  seed={seed}  budget={args.budget}  "
          f"promote_limit={args.promote_limit} admit={args.admit} ===", flush=True)
    try:
        if not args.skip_mine:
            print("[1/3] 快筛挖掘 ...", flush=True)
            cmd = [PY, str(ROOT / "scripts" / "mining" / "mine_factors.py"),
                   "--budget", str(args.budget), "--seed", str(seed),
                   "--family", args.family, "--revive-deferred", str(args.revive_deferred)]
            rc = _tee_run(cmd, run_dir / "mine.log", env)
            report["stages"]["mine"] = {"rc": rc, "log": str(run_dir / "mine.log")}
        if not args.skip_promote:
            print("[2/3] 深评准入 ...", flush=True)
            cmd = [PY, str(ROOT / "scripts" / "mining" / "promote_pending.py"),
                   "--limit", str(args.promote_limit), "--run"]
            if args.admit:
                cmd.append("--admit")
            if args.walk_forward:
                cmd.append("--walk-forward")
            rc = _tee_run(cmd, run_dir / "promote.log", env)
            report["stages"]["promote"] = {"rc": rc, "log": str(run_dir / "promote.log")}
        print("[3/3] 汇总 ...", flush=True)
        report["ledger"] = _ledger_counts()
        report["latest_summary"] = _latest_summary()
        report["elapsed_sec"] = round(time.time() - t_start, 1)
        report["finished_at"] = datetime.now().isoformat(timespec="seconds")
        (run_dir / "run_report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[汇总] 账本: {report['ledger']}")
        print(f"[汇总] 报告: {run_dir / 'run_report.json'}")
        bad = [k for k, v in report["stages"].items() if v.get("rc")]
        print(f"[结束] 耗时 {report['elapsed_sec']}s" + (f"  失败阶段={bad}" if bad else "  全部成功"))
        report["rc"] = 1 if bad else 0
        (run_dir / "run_report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        return report["rc"]
    finally:
        try:
            LOCK_FILE.unlink()
        except Exception:
            pass


if __name__ == "__main__":
    sys.exit(main())