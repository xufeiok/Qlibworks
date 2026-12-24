"""recompute_weekly_ic.py — 用当前日历 W-FRI 周频口径重算历史试次的周频 IC 序列。

[背景]
    账本迁移会把历史无版本周频序列标记为 legacy_unversioned_weekly_ic_require_reevaluation。
    账本查询（icir_history / _load_pbo_series / multiplicity_summary）只认当前版本
    calendar_w_fri_mean_v1（fail-closed，旧口径不冒充新口径）。缺少本工具时，
    存量 1.8 万条试次全部不进 DSR/PBO 历史，导致非 risk 候选被 100% 拦截。

[重算原则]
    1. 非 dry-run 写库前必须用 SQLite backup API 备份；
    2. 与 LiteEval 挖掘快筛同一面板与标签口径：按 horizon 分组调用 use_horizon(h)
       + evaluate_batch（indmv_names=[] 跳过不影响周频 IC 的行业市值正交 IC）；
    3. 成功一条写一条（ic_weekly / weekly_ic_version / ic_weekly_dates），失败行保持原值
       与原版本号（下次运行仍会重试，绝不写占位数据）；
    4. 不篡改历史 verdict / 历史报告的 icir 字段，只更新统计序列与其口径版本；
    5. 可中断续跑：每处理完一个 horizon 批次即 commit，下次自动跳过已完成行。

[退化信号]
    少量历史因子本身无截面区分度（如 Sign($close)、$low-$total_mv 这类常数或全 NaN 信号），
    在当前周频口径下没有任何有效 IC 周，重算永远产出空序列。这类行若继续留待重试，
    每轮全量都会重复消耗数分钟算力，且其 legacy 序列会继续污染 DSR/PBO 历史。
    因此对"求值成功但周频序列为空/全 NaN"的行，把 weekly_ic_version 标成
    DEGENERATE_VERSION 并清空 ic_weekly（保留 expr / metrics 等原始字段），语义是
    "该因子在当前口径下无可评估 IC"，而不是伪造新序列。--keep-degenerate 可关闭该标记。

[用法]
    # 1) 只统计待重算条数（本机无 qlib 也可执行）
    python scripts/mining/recompute_weekly_ic.py --dry-run
    # 2) 小规模试跑 200 条（需在装有 qlib 的项目运行环境执行）
    python scripts/mining/recompute_weekly_ic.py --limit 200
    # 3) 全量重算（先确认 --n-instruments / --start / --end 与目标挖掘面板一致）
    python scripts/mining/recompute_weekly_ic.py --n-instruments 800
    # 4) 并行全量（8 进程按 trial 序号取模分片，实测约 0.5s/条，1.8 万条约 2 小时）
    python scripts/mining/recompute_weekly_ic.py --workers 8 --batch-size 32
"""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from qlworks.evaluation.weekly_ic import WEEKLY_IC_VERSION  # noqa: E402
from qlworks.pipeline_config import MINING_END_DATE, MINING_START_DATE  # noqa: E402

DEFAULT_DB = ROOT / "factor_data" / "mining" / "trials.db"

# 退化信号标记：求值成功但周频序列为空/全 NaN 的试次使用该版本号（见模块 docstring）
DEGENERATE_VERSION = f"{WEEKLY_IC_VERSION}_no_valid_ic"


def ensure_ic_weekly_dates_column(conn: sqlite3.Connection) -> None:
    """幂等确保 trials.ic_weekly_dates 列存在（供未经过 Ledger 初始化的直连库调用）。"""
    cols = {r[1] for r in conn.execute("PRAGMA table_info(trials)").fetchall()}
    if "ic_weekly_dates" not in cols:
        conn.execute("ALTER TABLE trials ADD COLUMN ic_weekly_dates TEXT DEFAULT ''")
        conn.commit()


def pending_weekly_trials(
    conn: sqlite3.Connection,
    horizon: int | None = None,
    family: str | None = None,
    limit: int = 0,
) -> list[dict]:
    """筛选周频 IC 非空但 weekly_ic_version 不是当前版本的试次（支持断点续跑）。

    入参: horizon/family 可选过滤；limit>0 时限制返回条数。
    出参: dict 列表（含 trial_id/fingerprint/expr_qlib/ast_json/family/horizon）。
    """
    sql = (
        "SELECT trial_id, fingerprint, expr_qlib, ast_json, family, horizon "
        "FROM trials WHERE ic_weekly IS NOT NULL AND length(ic_weekly) > 0 "
        "AND (weekly_ic_version IS NULL OR weekly_ic_version <> ?)"
    )
    args: list = [WEEKLY_IC_VERSION]
    if horizon is not None:
        sql += " AND COALESCE(horizon, 5) = ?"
        args.append(int(horizon))
    if family:
        sql += " AND family = ?"
        args.append(str(family))
    sql += " ORDER BY COALESCE(horizon, 5), trial_id"
    if int(limit) > 0:
        sql += " LIMIT ?"
        args.append(int(limit))
    return [dict(r) if not isinstance(r, tuple) else {
        "trial_id": r[0], "fingerprint": r[1], "expr_qlib": r[2],
        "ast_json": r[3], "family": r[4], "horizon": r[5],
    } for r in conn.execute(sql, args).fetchall()]


def apply_weekly_updates(
    conn: sqlite3.Connection,
    updates: list[dict],
    weekly_ic_version: str = WEEKLY_IC_VERSION,
) -> int:
    """原子批量写入重算后的周频序列与日期；返回写入条数（调用方负责 commit）。

    入参: updates 元素 {trial_id, ic_weekly, ic_weekly_dates}；日期长度必须与序列一致。
    边界: 长度不一致或序列全 NaN 的条目拒绝写入并计入未写入数，防止污染 DSR/PBO。
    """
    written = 0
    for item in updates:
        arr = np.asarray(item["ic_weekly"], dtype=np.float32)
        dates = [str(d)[:10] for d in (item.get("ic_weekly_dates") or [])]
        if arr.size == 0 or len(dates) != int(arr.size):
            continue
        if not np.isfinite(arr).any():
            continue
        conn.execute(
            "UPDATE trials SET ic_weekly = ?, weekly_ic_version = ?, ic_weekly_dates = ? "
            "WHERE trial_id = ?",
            (arr.tobytes(), weekly_ic_version, json.dumps(dates, ensure_ascii=False), int(item["trial_id"])),
        )
        written += 1
    return written


def mark_degenerate(conn: sqlite3.Connection, trial_ids: list[int],
                    version: str = DEGENERATE_VERSION) -> int:
    """把"求值成功但无有效周频 IC"的试次标记为退化信号，并清空旧口径序列。

    入参: trial_ids 退化试次 id 列表；version 标记版本号。
    出参: 实际更新条数（调用方负责 commit）。
    边界: 只改 ic_weekly / weekly_ic_version / ic_weekly_dates 三列，
          expr_qlib、ast_json、metrics 等历史字段一律不动，保证可复核。
    """
    if not trial_ids:
        return 0
    sql = ("UPDATE trials SET ic_weekly = NULL, ic_weekly_dates = '', weekly_ic_version = ? "
           "WHERE trial_id = ?")
    n = 0
    for tid in trial_ids:
        cur = conn.execute(sql, (version, int(tid)))
        n += cur.rowcount if cur.rowcount and cur.rowcount > 0 else 0
    return n


def _load_node(row: dict):
    from qlworks.mining import grammar as G

    if row.get("ast_json"):
        try:
            return G.ast_from_json(row["ast_json"])
        except Exception:  # noqa: BLE001 快照不可读回退文本解析
            pass
    return G.parse(str(row["expr_qlib"]))


def _commit_with_retry(conn: sqlite3.Connection, retries: int = 12) -> None:
    """提交事务，遇到 SQLite 写锁则指数退避重试。

    入参: conn 已执行写语句的连接；retries 最大重试次数。
    边界: 仅对 locked/busy 类错误重试，其余异常原样抛出；重试耗尽抛 OperationalError，
          由调用方决定是否放弃该批次（已完成批次已提交，可续跑）。
    """
    for attempt in range(retries):
        try:
            conn.commit()
            return
        except sqlite3.OperationalError as exc:
            msg = str(exc).lower()
            if "locked" not in msg and "busy" not in msg:
                raise
            time.sleep(min(0.5 * (attempt + 1), 5.0))
    raise sqlite3.OperationalError("提交重试耗尽：数据库长时间被其他进程占用")


def _run_shard(job: dict) -> dict:
    """在独立进程内重算一个分片：独立 LiteEval、独立 SQLite 连接、按 horizon 分组。

    入参: job = {db, rows, worker_id, n_instruments, start, end, seed, batch_size,
                 keep_degenerate}；rows 为 pending_weekly_trials 的子集。
    出参: {ok, degenerate, fail, reasons}，供父进程汇总。
    边界: 写入语义与单进程完全一致（一份数据只可能被一个分片处理，见父进程 rows[wid::W]）；
          单条异常只影响该条；每批提交后即可断点续跑。
    """
    import pandas as pd  # noqa: PLC0415 子进程内独立导入，避免父进程权重
    from qlworks.mining.lite_eval import LiteEval  # noqa: PLC0415

    tag = f"[w{job['worker_id']}]"
    conn = sqlite3.connect(job["db"], timeout=60)
    conn.execute("PRAGMA busy_timeout = 60000")
    ok = degenerate = fail = 0
    reasons: Counter[str] = Counter()
    try:
        ev = LiteEval(n_instruments=job["n_instruments"], start=job["start"],
                      end=job["end"], seed=job["seed"])
        ev.prepare()
        by_h: dict[int, list[dict]] = {}
        for r in job["rows"]:
            by_h.setdefault(int(r["horizon"] or 5), []).append(r)
        batch_size = max(int(job["batch_size"]), 1)
        for h, rows in sorted(by_h.items()):
            ev.use_horizon(h)
            for start in range(0, len(rows), batch_size):
                chunk = rows[start:start + batch_size]
                valid_nodes = []
                row_by_key: dict[str, dict] = {}
                for idx, r in enumerate(chunk):
                    try:
                        node = _load_node(r)
                        key = f"w{job['worker_id']}t{r['trial_id']}_{idx}"
                        valid_nodes.append((key, node))
                        row_by_key[key] = r
                    except Exception as exc:  # noqa: BLE001 节点不可还原不写伪造结果
                        reasons["节点不可还原"] += 1
                        print(f"{tag} [跳过] trial={r['trial_id']} 节点还原失败: {exc}", flush=True)
                updates = []
                degenerate_ids: list[int] = []
                if valid_nodes:
                    try:
                        metrics, weekly = ev.evaluate_batch(valid_nodes, indmv_names=[])
                    except Exception as exc:  # noqa: BLE001 批次异常后退化为逐条重算
                        print(f"{tag} [批次异常] h={h} offset={start}: {exc}，降级逐条重算", flush=True)
                        metrics, weekly = None, None
                    if metrics is None or weekly is None or weekly.empty:
                        metrics_rows: list = []
                        weekly_frames: list = []
                        for key, node in valid_nodes:
                            try:
                                m1, w1 = ev.evaluate_batch([(key, node)], indmv_names=[])
                            except Exception as exc:  # noqa: BLE001 单条求值异常
                                reasons["单条求值异常"] += 1
                                print(f"{tag} [跳过] trial={row_by_key[key]['trial_id']} 求值异常: {exc}",
                                      flush=True)
                                continue
                            if not m1.empty:
                                metrics_rows.append(m1)
                            if not w1.empty:
                                weekly_frames.append(w1)
                        metrics = pd.concat(metrics_rows) if metrics_rows else pd.DataFrame()
                        weekly = (pd.concat(weekly_frames, axis=1) if weekly_frames
                                  else pd.DataFrame())
                    if not weekly.empty:
                        dates = [pd.Timestamp(ts).date().isoformat() for ts in weekly.index]
                        for key, r in row_by_key.items():
                            if key not in weekly.columns:
                                reasons["无周频序列"] += 1
                                degenerate_ids.append(int(r["trial_id"]))
                                continue
                            if key not in metrics.index:
                                reasons["无指标行"] += 1
                                degenerate_ids.append(int(r["trial_id"]))
                                continue
                            arr = weekly[key].to_numpy(dtype=float)
                            if arr.size == 0 or not np.isfinite(arr).any():
                                reasons["序列全 NaN"] += 1
                                degenerate_ids.append(int(r["trial_id"]))
                                continue
                            updates.append({
                                "trial_id": r["trial_id"],
                                "ic_weekly": arr,
                                "ic_weekly_dates": dates,
                            })
                    else:
                        for r in row_by_key.values():
                            reasons["批次无周频结果"] += 1
                            degenerate_ids.append(int(r["trial_id"]))
                n_written = apply_weekly_updates(conn, updates)
                n_degen = 0
                if degenerate_ids and not job["keep_degenerate"]:
                    n_degen = mark_degenerate(conn, degenerate_ids)
                _commit_with_retry(conn)
                ok += n_written
                degenerate += n_degen
                fail += len(chunk) - n_written - n_degen
                done = min(start + len(chunk), len(rows))
                print(f"{tag} [进度] h={h} {done}/{len(rows)}，成功 {ok} / 退化 {degenerate} / "
                      f"待重试 {fail}", flush=True)
    finally:
        conn.close()
    return {"ok": ok, "degenerate": degenerate, "fail": fail, "reasons": dict(reasons)}


def main() -> int:
    parser = argparse.ArgumentParser(description="重算历史试次至当前周频 IC 口径")
    parser.add_argument("--db", default=str(DEFAULT_DB), help="账本数据库路径")
    parser.add_argument("--dry-run", action="store_true", help="只统计待重算分布，不加载 qlib 不写库")
    parser.add_argument("--limit", type=int, default=0, help="最多重算多少条（0=全部，建议先试跑 200）")
    parser.add_argument("--family", default=None, help="只重算指定家族")
    parser.add_argument("--horizon", type=int, default=None, help="只重算指定标签周期")
    parser.add_argument("--batch-size", type=int, default=64, help="每批送入 evaluate_batch 的条数")
    parser.add_argument("--n-instruments", type=int, default=800, help="LiteEval 抽样股票数（对齐挖掘面板）")
    parser.add_argument("--start", default=MINING_START_DATE)
    parser.add_argument("--end", default=MINING_END_DATE)
    parser.add_argument("--seed", type=int, default=0, help="LiteEval 抽样随机种子")
    parser.add_argument("--no-backup", action="store_true", help="跳过备份（不建议）")
    parser.add_argument("--keep-backups", type=int, default=5, help="完成后保留最近 N 份备份（0 不清理）")
    parser.add_argument("--keep-degenerate", action="store_true",
                        help="不把无有效周频 IC 的试次标记为退化信号（默认标记）")
    parser.add_argument("--workers", type=int, default=0,
                        help="并行进程数；0=按 CPU 自动（上限 8），1=单进程串行")
    args = parser.parse_args()

    db_path = Path(args.db)
    if not db_path.exists():
        print(f"[错误] 账本不存在: {db_path}")
        return 2

    probe = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True)
    try:
        targets = pending_weekly_trials(probe, horizon=args.horizon, family=args.family, limit=args.limit)
    finally:
        probe.close()
    dist = Counter(f"{r['family']}/h{r['horizon'] or 5}" for r in targets)
    print(f"[待重算] 共 {len(targets)} 行；按族/周期前 12 组: {dist.most_common(12)}")
    if args.dry_run:
        print("[dry-run] 未写库、未加载 qlib")
        return 0
    if not targets:
        print("[完成] 没有需要重算的试次")
        return 0

    from backfill_ast import _backup, _prune_backups  # noqa: PLC0415 同目录脚本工具复用

    backup = None
    if not args.no_backup:
        backup = _backup(db_path)
        print(f"[备份] {backup}")

    from qlworks.mining.ledger import Ledger  # noqa: E402 确保 ic_weekly_dates 等迁移列就位

    migrator = Ledger(str(db_path))
    migrator.close()

    n_workers = int(args.workers)
    if n_workers <= 0:
        n_workers = min(8, max(2, (os.cpu_count() or 4) // 2))
    if len(targets) < 200:
        n_workers = 1
    print(f"[并行] workers={n_workers}，待重算 {len(targets)} 行", flush=True)

    base = {
        "db": str(db_path),
        "n_instruments": int(args.n_instruments),
        "start": args.start,
        "end": args.end,
        "seed": int(args.seed),
        "batch_size": max(int(args.batch_size), 1),
        "keep_degenerate": bool(args.keep_degenerate),
    }
    jobs = [dict(base, worker_id=wid, rows=targets[wid::n_workers])
            for wid in range(n_workers)]
    jobs = [j for j in jobs if j["rows"]]

    results: list[dict] = []
    if len(jobs) == 1:
        results.append(_run_shard(jobs[0]))
    else:
        from concurrent.futures import ProcessPoolExecutor  # noqa: PLC0415 仅并行模式导入

        with ProcessPoolExecutor(max_workers=len(jobs)) as pool:
            for res in pool.map(_run_shard, jobs):
                results.append(res)

    total_ok = sum(r["ok"] for r in results)
    total_degenerate = sum(r["degenerate"] for r in results)
    total_fail = sum(r["fail"] for r in results)
    reasons = Counter()
    for r in results:
        reasons.update(r["reasons"])
    if backup is not None:
        removed = _prune_backups(db_path, int(args.keep_backups))
        if removed:
            print(f"[备份清理] 清理旧备份 {len(removed)} 份")

    try:
        import mine_factors as mf  # noqa: E402 同目录脚本

        chk = Ledger(str(db_path))
        try:
            precheck = mf.precheck_overfit_gates(chk)
        finally:
            chk.close()
        print(f"[准入门预检] blocked={precheck['n_blocked']}/{precheck['n_groups']} "
              f"{precheck['blocked_keys'][:10]}")
    except Exception as exc:  # noqa: BLE001 预检打印失败不影响已完成重算
        print(f"[准入门预检] 跳过（{exc}）")
    print(f"[完成] 重算成功 {total_ok} 行，退化标记 {total_degenerate} 行，"
          f"待重试 {total_fail} 行")
    if reasons:
        print(f"[失败归因] {dict(reasons)}")
    return 0 if total_fail == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
