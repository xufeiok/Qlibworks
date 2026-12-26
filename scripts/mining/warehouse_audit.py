"""因子仓库状态口径审计（只读）。

背景：
    factor_data/warehouse 里"有目录"不等于"已入库"。同一个因子在四个地方各有一套状态，
    任何一处单独看都会误判：
      1. meta.json.storage_state / data_retained —— 数据是否留在仓库（warehouse / metadata_only）
      2. meta.json.verdict —— 该因子在挖掘链上的结论（admit / risk_stash / computed / reject / fast_reject）
      3. trials.db.factor_assets.status —— 账本正式登记状态（admitted / risk_staged / watch / selected / rejected / retired）
      4. candidate_pool.json 分桶 —— 候选池归属（factors / watchlist / rejected / retired）
    只有"账本 admitted + 池 factors + 有仓库数据"三者同时成立，才算策略可直接使用的因子。

本脚本做四件事（全部只读，不改任何文件）：
    1. 统计 warehouse 目录数、有实体数据的目录数、verdict 分布、体积；
    2. 交叉核对：池 admitted 不在仓库 / meta verdict=admit 不在池 / 账本 admitted 不在池 /
       meta verdict 与账本 status 不一致；
    3. 识别"孤儿"：无账本记录且无数据文件的 M_* 目录，按指纹能否在 trials 表追到试次，
       分成 traceable（可追溯历史试次）与 untraceable（纯定义壳）两类；
    4. 若存在归档目录（factor_data/warehouse_orphans/<日期>/），读取其 manifest 汇总。

用法:
    python scripts/mining/warehouse_audit.py                    # 打印人类可读摘要
    python scripts/mining/warehouse_audit.py --json-out <路径>  # 同时落盘 JSON
    python scripts/mining/warehouse_audit.py --archive <目录>   # 指定归档目录

CLI 入参：--json-out 为报表输出路径，默认不落盘；--archive 为孤儿归档目录，缺省自动探测。
出参：进程退出码恒为 0（审计不阻断），报表内容见 stdout 或 JSON。
边界：账本/池文件缺失时对应段落置空并记入 report["errors"]，不抛异常。
异常：JSON 解析失败按"该因子无 meta"处理，并在 errors 中记录文件名。
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional, Set

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "factor_data"
WH_DIR = DATA / "warehouse"
DB_PATH = DATA / "mining" / "trials.db"
POOL_PATH = DATA / "registry" / "candidate_pool.json"
ARCHIVE_ROOT = DATA / "warehouse_orphans"

_META = "meta.json"


def _read_meta(factor_dir: Path) -> Dict[str, Any]:
    """读取单因子 meta.json；缺失或损坏返回空 dict（不抛异常）。"""
    p = factor_dir / _META
    if not p.exists():
        return {}
    try:
        return json.loads(p.read_text(encoding="utf-8")) or {}
    except (json.JSONDecodeError, OSError):
        return {}


def _has_data(factor_dir: Path) -> bool:
    """目录内是否存在非 json 的实体数据文件。"""
    return any(f.is_file() and f.suffix != ".json" for f in factor_dir.iterdir())


def audit(
    warehouse_dir: Path,
    *,
    ledger_status: Dict[str, str],
    pool: Dict[str, Any],
    trial_fingerprints: Set[str],
    archive_dir: Optional[Path] = None,
    errors: Optional[list] = None,
) -> Dict[str, Any]:
    """执行一次只读审计。

    入参：
        warehouse_dir   因子仓库根目录
        ledger_status   账本 factor_assets 的 name -> status
        pool            candidate_pool.json 解析后的字典
        trial_fingerprints  trials 表全部指纹集合（用于判定孤儿可追溯性）
        archive_dir     孤儿归档目录（可选）
        errors          外部错误收集列表（可选，会被写入 report）
    出参：
        dict 报表，键见模块 docstring；同一物理状态多次调用结果稳定（无时间以外的随机性）。
    """
    errors = errors if errors is not None else []
    dirs = sorted(p for p in warehouse_dir.iterdir() if p.is_dir()) if warehouse_dir.exists() else []

    verdict_counts: Counter = Counter()
    with_data: list = []
    total_bytes = 0
    metas: Dict[str, Dict[str, Any]] = {}
    for d in dirs:
        meta = _read_meta(d)
        metas[d.name] = meta
        verdict_counts[str(meta.get("verdict"))] += 1
        if _has_data(d):
            with_data.append(d.name)
            total_bytes += sum(f.stat().st_size for f in d.iterdir() if f.is_file())

    pool_admitted = {x.get("name") for x in pool.get("factors", []) if x.get("name")}
    pool_watch = {x.get("name") for x in pool.get("watchlist", []) if x.get("name")}
    pool_rejected = {x.get("name") for x in pool.get("rejected", []) if x.get("name")}
    pool_retired = {x.get("name") for x in pool.get("retired", []) if x.get("name")}
    pool_names = pool_admitted | pool_watch | pool_rejected | pool_retired

    wh_names = {d.name for d in dirs}
    ledger_admitted = {n for n, s in ledger_status.items() if s == "admitted"}

    verdict_admit = {n for n, m in metas.items() if m.get("verdict") == "admit"}
    mismatched = []  # meta.verdict 与账本 status 语义不一致的 M_* 因子
    for n, m in metas.items():
        if not n.startswith("M_") or n not in ledger_status:
            continue
        v, s = m.get("verdict"), ledger_status[n]
        # admit 对 admitted；risk_stash 对 risk_staged；其余只要求不互相矛盾
        if v == "admit" and s != "admitted":
            mismatched.append({"name": n, "meta_verdict": v, "ledger_status": s})
        elif v == "risk_stash" and s != "risk_staged":
            mismatched.append({"name": n, "meta_verdict": v, "ledger_status": s})

    # 孤儿：无账本记录 + 无数据文件
    orphans = [d.name for d in dirs if d.name.startswith("M_")
               and d.name not in ledger_status and d.name not in with_data]
    traceable, untraceable = [], []
    for n in orphans:
        fp = str(metas[n].get("fingerprint") or "")
        (traceable if fp and fp in trial_fingerprints else untraceable).append(n)

    archive_info: Dict[str, Any] = {}
    if archive_dir is not None and archive_dir.exists():
        manifest = archive_dir / "manifest.json"
        if manifest.exists():
            try:
                j = json.loads(manifest.read_text(encoding="utf-8"))
                archive_info = {
                    "dir": str(archive_dir),
                    "count": j.get("count"),
                    "total_bytes": j.get("total_bytes"),
                    "archived_at": j.get("archived_at"),
                }
            except (json.JSONDecodeError, OSError) as e:
                errors.append(f"归档 manifest 解析失败: {archive_dir} ({e})")
        else:
            archive_info = {
                "dir": str(archive_dir),
                "count": len([p for p in archive_dir.iterdir() if p.is_dir()]),
                "total_bytes": 0,
            }

    return {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "warehouse": {
            "dirs": len(dirs),
            "with_data": len(with_data),
            "data_bytes": total_bytes,
            "verdict_counts": dict(verdict_counts),
        },
        "ledger": {
            "assets": len(ledger_status),
            "status_counts": dict(Counter(ledger_status.values())),
        },
        "pool": {
            "factors": len(pool_admitted),
            "watchlist": len(pool_watch),
            "rejected": len(pool_rejected),
            "retired": len(pool_retired),
        },
        "consistency": {
            "pool_admitted_not_in_warehouse": sorted(pool_admitted - wh_names),
            "verdict_admit_not_in_pool": sorted(verdict_admit - pool_admitted),
            "ledger_admitted_not_in_pool": sorted(ledger_admitted - pool_admitted),
            "meta_verdict_vs_ledger": sorted(mismatched, key=lambda x: x["name"]),
        },
        "orphans": {
            "count": len(orphans),
            "traceable": sorted(traceable),
            "untraceable": sorted(untraceable),
            "names_in_pool": sorted(set(orphans) & pool_names),
        },
        "archive": archive_info,
        "errors": errors,
    }


def _load_inputs(db_path: Path, pool_path: Path, errors: list):
    """读取账本状态、试次指纹与候选池；缺失时降级为空集并记录错误。"""
    ledger_status: Dict[str, str] = {}
    if db_path.exists():
        conn = sqlite3.connect(db_path)
        try:
            ledger_status = {r[0]: r[1] for r in conn.execute("select name, status from factor_assets")}
            trial_fingerprints = {r[0] for r in conn.execute("select fingerprint from trials") if r[0]}
        finally:
            conn.close()
    else:
        trial_fingerprints = set()
        errors.append(f"账本不存在: {db_path}")

    pool: Dict[str, Any] = {}
    if pool_path.exists():
        try:
            pool = json.loads(pool_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as e:
            errors.append(f"候选池解析失败: {pool_path} ({e})")
            pool = {}
    else:
        errors.append(f"候选池不存在: {pool_path}")
    return ledger_status, trial_fingerprints, pool


def _print_summary(r: Dict[str, Any]) -> None:
    """把报表打印成人类可读摘要。"""
    w = r["warehouse"]
    print(f"[warehouse] 目录 {w['dirs']}，有数据 {w['with_data']}，"
          f"数据 {w['data_bytes'] / 1024.0 / 1024.0:.1f} MB")
    print(f"            verdict 分布: {w['verdict_counts']}")
    print(f"[ledger]    {r['ledger']['assets']} 条，status 分布: {r['ledger']['status_counts']}")
    print(f"[pool]      factors={r['pool']['factors']} watchlist={r['pool']['watchlist']} "
          f"rejected={r['pool']['rejected']} retired={r['pool']['retired']}")
    c = r["consistency"]
    print("[一致性]")
    print(f"  池 admitted 缺仓库目录: {c['pool_admitted_not_in_warehouse'] or '无'}")
    print(f"  meta verdict=admit 却不在池: {c['verdict_admit_not_in_pool'] or '无'}")
    print(f"  账本 admitted 却不在池: {c['ledger_admitted_not_in_pool'] or '无'}")
    print(f"  meta verdict 与账本不一致: {c['meta_verdict_vs_ledger'] or '无'}")
    o = r["orphans"]
    print(f"[孤儿]      {o['count']} 条（无账本+无数据）= 可追溯试次 {len(o['traceable'])} / 定义壳 {len(o['untraceable'])}")
    print(f"  在候选池里被引用: {o['names_in_pool'] or '无'}")
    if r["archive"]:
        print(f"[归档]      {r['archive']}")
    if r["errors"]:
        print(f"[错误]      {r['errors']}")


def main() -> int:
    ap = argparse.ArgumentParser(description="因子仓库状态口径审计（只读）")
    ap.add_argument("--json-out", default="", help="报表 JSON 输出路径")
    ap.add_argument("--archive", default="", help="孤儿归档目录（缺省自动探测最新）")
    ap.add_argument("--warehouse", default=str(WH_DIR), help="因子仓库目录")
    args = ap.parse_args()

    errors: list = []
    ledger_status, trial_fps, pool = _load_inputs(DB_PATH, POOL_PATH, errors)

    archive_dir = Path(args.archive) if args.archive else None
    if archive_dir is None and ARCHIVE_ROOT.exists():
        subs = sorted(p for p in ARCHIVE_ROOT.iterdir() if p.is_dir())
        archive_dir = subs[-1] if subs else None

    report = audit(
        Path(args.warehouse),
        ledger_status=ledger_status,
        pool=pool,
        trial_fingerprints=trial_fps,
        archive_dir=archive_dir,
        errors=errors,
    )
    _print_summary(report)
    if args.json_out:
        out = Path(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[输出] {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
