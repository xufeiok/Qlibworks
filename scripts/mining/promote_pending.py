"""promote_pending.py — 账本 to_warehouse 队列 → 因子库队列 YAML → 深评(factor_screen) 衔接脚本。

[为什么需要 P1-3]
    快筛把因子判成 to_warehouse 后，只写当批的 mining_pending.yaml / pending_factors.json；
    下一批整批覆盖，旧批 to_warehouse 因子在因子库里找不到定义 → 深评入口
    (`factor_screen.py --factor-list ... --deep-eval --admit`) 根本消费不到，账本里
    累积 126 条放行积压、computed 仅 21 条。本脚本把"放行队列 → 深评"接成一步：

      1) 读账本 verdict='to_warehouse' 的试次（先进先出，按 trial_id 升序），
         重建定义（expr_qlib → grammar.parse → bridge.build_entries）；
      2) 写入 factor_data/mining/mining_queue.yaml（独立文件名，不覆盖
         mining_pending.yaml / mining_admitted.yaml，供 --factor-list 深评消费）；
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
import math
import os
import sqlite3
import subprocess
import sys
import time
from datetime import date, timedelta
from pathlib import Path
from typing import Dict, List

import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from qlworks.mining import bridge  # noqa: E402
from qlworks.mining import grammar as G  # noqa: E402
from qlworks.mining.ledger import Ledger  # noqa: E402
from qlworks.evaluation.factor_stats import _factor_direction_metadata  # noqa: E402
from qlworks.pipeline_config import (  # noqa: E402
    ADMISSION_CUTOFF_DATE,
    START_TIME,
)

FIVE_FAMS = ("quality", "value", "momentum_price", "sentiment", "risk")
# 积压按当前正式资产薄弱程度处理：先补质量/价值/情绪/风险，最后再处理量价。
BACKLOG_FAMILY_ORDER = ("quality", "value", "sentiment", "risk", "momentum_price", "other")
_BACKLOG_FAMILY_RANK = {name: idx for idx, name in enumerate(BACKLOG_FAMILY_ORDER)}
_DONE_ASSET_STATUSES = ("selected", "admitted", "risk_staged", "watch", "retired")
QUEUE_YAML = ROOT / "factor_data" / "mining" / "mining_queue.yaml"
QUEUE_JSON = ROOT / "factor_data" / "mining" / "deep_eval_queue.json"
WAREHOUSE_DIR = ROOT / "factor_data" / "warehouse"


def _in_warehouse(fp: str) -> bool:
    """该指纹对应的因子在 factor_data/warehouse/<M_XXXXXXXX>/data.parquet 是否已存在。

    [P0-1 2026-12-17] 早期批次遗留：个别因子已全量算过落库，账本状态却停在
    to_warehouse（实测 M_40D6505F、M_86C9AB56）。若不再过滤，会被重复送去
    深评（每条约 3–8 分钟）。
    """
    factor_dir = WAREHOUSE_DIR / bridge.name_for(fp)
    data_path = factor_dir / "data.parquet"
    meta_path = factor_dir / "meta.json"
    if not data_path.exists() or data_path.stat().st_size < 1024 or not meta_path.exists():
        return False
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        dr = meta.get("data_range") or {}
        first = str(dr.get("first_date") or meta.get("first_date") or "")[:10]
        last = str(dr.get("last_date") or meta.get("last_date") or "")[:10]
    except Exception:
        return False
    if not first or not last:
        return False
    required_end = (date.fromisoformat(ADMISSION_CUTOFF_DATE) - timedelta(days=1)).isoformat()
    return first <= str(START_TIME)[:10] and last >= required_end


def _admitted_fps() -> set:
    """已在 mining_admitted.yaml 里的 fingerprint（避免重复送深评）。"""
    try:
        data = bridge.load_admitted()
        return {str((f.get("mining_meta") or {}).get("fingerprint"))
                for f in data.get("factors", []) if (f.get("mining_meta") or {}).get("fingerprint")}
    except Exception:
        return set()


def _done_asset_fps(led: Ledger) -> set:
    """返回统一资产目录里已经完成过深评的指纹，避免重复送入深评。

    入参:
        led: 已打开的挖掘账本。
    出参:
        已在 selected/admitted/risk_staged/watch/retired 状态的指纹集合。
    边界:
        测试账本没有 factor_assets 表时返回空集合。
    """
    try:
        placeholders = ",".join("?" for _ in _DONE_ASSET_STATUSES)
        rows = led.conn.execute(
            f"SELECT fingerprint FROM factor_assets WHERE status IN ({placeholders})",
            _DONE_ASSET_STATUSES,
        ).fetchall()
        return {str(row[0]) for row in rows if row and row[0]}
    except sqlite3.Error:
        return set()


def _as_float(value, default: float = 0.0) -> float:
    """把账本指标安全转换为有限浮点数。"""
    try:
        result = float(value)
        return result if math.isfinite(result) else default
    except (TypeError, ValueError):
        return default


def _parse_gate(row: dict) -> dict:
    """解析 gate_json；损坏时按空字典处理，保证排序不中断。"""
    try:
        parsed = json.loads(row.get("gate_json") or "{}")
        return parsed if isinstance(parsed, dict) else {}
    except Exception:
        return {}


def _backlog_score(row: dict) -> float:
    """计算单条积压候选的预处理质量分。

    口径:
        以快筛 |ICIR| 和 |IC| 为主，覆盖率、胜率和批内 quota_rank 为辅。
        该分数只用于同一家族内的积压排序，不替代后续深评门槛。
    """
    gate = _parse_gate(row)
    ic_abs = abs(_as_float(row.get("ic_mean")))
    icir_abs = abs(_as_float(row.get("icir")))
    coverage = min(max(_as_float(row.get("coverage")), 0.0), 1.0)
    win_rate = min(max(_as_float(row.get("win_rate")), 0.0), 1.0)
    quota_rank = _as_float(gate.get("quota_rank"), default=0.0)
    quota_bonus = 1.0 / (1.0 + max(quota_rank, 0.0)) if quota_rank > 0 else 0.0
    return (
        0.55 * icir_abs
        + 0.25 * ic_abs
        + 0.12 * coverage
        + 0.08 * win_rate
        + 0.05 * quota_bonus
    )


def _backlog_sort_key(row: dict) -> tuple:
    """确定积压候选排序：家族优先级 → 质量分 → 先入队顺序。"""
    family = str(row.get("family") or "other")
    try:
        trial_id = int(row.get("trial_id") or 0)
    except (TypeError, ValueError):
        trial_id = 0
    return (
        _BACKLOG_FAMILY_RANK.get(family, len(BACKLOG_FAMILY_ORDER)),
        -_backlog_score(row),
        trial_id,
    )


def _rank_queue_rows(rows: list[dict]) -> list[dict]:
    """对积压候选做家族轮转排序，并在同家族内按周期轮询、质量分排序。

    说明:
        轮转顺序为 quality → value → sentiment → risk → momentum_price → other；
        每轮各家族最多取 1 条。这样 limit=2 也会同时补两个薄弱家族，
        避免 quality 全部吃光深评名额或量价积压挤占其他家族。
        家族内部按标签周期（horizon）轮询，避免一个家族的高周期候选吃满整批；
        同周期内仍按 _backlog_sort_key（质量分 → 先入队）排序。
    """
    grouped: dict[str, dict[int, list[dict]]] = {}
    for row in rows:
        family = str(row.get("family") or "other")
        try:
            horizon = int(row.get("horizon") or 0)
        except (TypeError, ValueError):
            horizon = 0
        grouped.setdefault(family, {}).setdefault(horizon, []).append(row)
    for family_buckets in grouped.values():
        for bucket in family_buckets.values():
            bucket.sort(key=_backlog_sort_key)

    ordered: list[dict] = []
    families = list(BACKLOG_FAMILY_ORDER)
    families.extend(sorted(f for f in grouped if f not in _BACKLOG_FAMILY_RANK))
    # 每个家族维护周期轮询游标，保证同族不同周期均匀出队
    cursors: dict[str, int] = {f: 0 for f in families}
    while any(grouped.get(f) for f in families):
        for family in families:
            buckets = grouped.get(family)
            if not buckets:
                continue
            horizons = sorted(buckets)
            # 从游标位置开始找第一个非空周期，取一条后游标前移，实现轮询
            for offset in range(len(horizons)):
                horizon = horizons[(cursors[family] + offset) % len(horizons)]
                bucket = buckets.get(horizon)
                if bucket:
                    ordered.append(bucket.pop(0))
                    if not bucket:
                        del buckets[horizon]
                    cursors[family] = (horizons.index(horizon) + 1) % max(len(horizons), 1)
                    break
    return ordered


def _queue_family_counts(led: Ledger, family: str | None = None) -> Dict[str, int]:
    """统计 to_warehouse 积压的家族分布，供运行日志展示。"""
    sql = (
        "SELECT COALESCE(NULLIF(family, ''), 'other') AS family, COUNT(*) AS c "
        "FROM trials WHERE verdict = 'to_warehouse'"
    )
    args: list = []
    if family:
        sql += " AND family = ?"
        args.append(family)
    sql += " GROUP BY 1 ORDER BY c DESC"
    return {
        str(row[0]): int(row[1])
        for row in led.conn.execute(sql, args).fetchall()
    }


def _effective_horizon(row: dict, gate: dict) -> int:
    """优先使用账本列记录的真实标签周期，旧数据回退 gate_json 与 5 日。"""
    for value in (row.get("horizon"), (gate or {}).get("horizon")):
        if value is None:
            continue
        try:
            horizon = int(value)
        except (TypeError, ValueError):
            continue
        if horizon > 0:
            return horizon
    return 5


def _pre_evaluation_direction_from_gate(gate: dict) -> str | None:
    """从账本 gate_json 提取经过校验的预评估方向。"""
    gate = gate if isinstance(gate, dict) else {}
    direction_meta = {
        "expected_direction": gate.get("expected_direction"),
        "logic": gate.get("logic"),
        "mining_meta": gate.get("mining_meta"),
    }
    if gate.get("direction_source") in (
        "pre_evaluation_hypothesis", "pre_evaluation_metadata"
    ):
        direction_meta["direction"] = gate.get("direction")
    return _factor_direction_metadata(direction_meta)


def _node_from_row(row: dict):
    """优先按账本的 ast_json 权威快照还原节点，缺失/损坏时回退 expr_qlib 文本解析。"""
    raw_ast = row.get("ast_json")
    if raw_ast:
        try:
            return G.ast_from_json(raw_ast)
        except Exception:  # noqa: BLE001 快照不可读时回退文本解析
            pass
    return G.parse(str(row.get("expr_qlib") or ""))


def build_queue_entries(rows: list[dict]) -> tuple[list[dict], list[str]]:
    """把账本待深评行转换为带预评估方向的队列条目。

    入参:
        rows: 账本 to_warehouse 行字典列表，含 fingerprint/expr_qlib/gate_json。
    出参:
        (队列条目列表, 跳过原因列表)。
    边界:
        方向只取 gate_json 中的预评估元数据；IC/ICIR/胜率等评估结果不参与
        方向判断。缺失、非法或冲突方向的记录跳过，不产出可消费队列条目。
    异常:
        单条表达式解析异常记入跳过原因，不中断整批。
    注意:
        本函数不读写文件，供生产队列构造与离线反例测试共用。
    """
    entries: list[dict] = []
    skipped: list[str] = []
    for r in rows:
        fp = str(r.get("fingerprint") or "")
        try:
            node = _node_from_row(r)
        except Exception as exc:
            skipped.append(f"{fp}(表达式非法:{exc})")
            continue
        gate = _parse_gate(r)
        expected_direction = _pre_evaluation_direction_from_gate(gate)
        if expected_direction not in ("positive", "negative"):
            skipped.append(f"{fp}(缺少或冲突的预评估方向)")
            continue
        direction_source = (
            str(gate.get("direction_source") or "").strip()
            if gate.get("direction_source") in (
                "pre_evaluation_hypothesis", "pre_evaluation_metadata"
            )
            else ""
        )
        fam = r.get("family") if r.get("family") in FIVE_FAMS else None
        entry = bridge.build_entries([{
            "fingerprint": fp,
            "node": node,
            "ic": r.get("ic_mean"),
            "icir": r.get("icir"),
            "win_rate": r.get("win_rate"),
            "coverage": r.get("coverage"),
            "horizon": _effective_horizon(r, gate),
            "ic_5d": None,
            "expected_direction": expected_direction,
            "direction_source": direction_source,
        }], family=fam, engine="promote")[0]
        entries.append(entry)
    return entries, skipped


def _queue_rows(led: Ledger, family: str | None, limit: int):
    """取 to_warehouse 队列。

    出参: (run_rows, stale_rows, done_rows)
        run_rows:   当前 grammar 合法、可送深评的行，按家族优先级和质量分排序
        stale_rows: [(fingerprint, 原因), ...] 现行 grammar 复核不合法的旧口径放行条目
                    （旧语法曾放行的裸 Gt/Lt、量纲错配等，本次不送深评）
        done_rows:  warehouse 或统一资产目录已有记录、无需重复深评的指纹列表
    """
    cols = {r[1] for r in led.conn.execute("PRAGMA table_info(trials)").fetchall()}
    ast_col = ", ast_json" if "ast_json" in cols else ""
    sql = ("SELECT trial_id, fingerprint, expr_qlib, family, horizon, ic_mean, icir, "
           f"win_rate, coverage, gate_json{ast_col} FROM trials WHERE verdict = 'to_warehouse'")
    args: list = []
    if family:
        sql += " AND family = ?"
        args.append(family)
    sql += " ORDER BY trial_id ASC"
    rows = [dict(r) for r in led.conn.execute(sql, args).fetchall()]
    skip = _admitted_fps() | _done_asset_fps(led)
    out, stale, done = [], [], []
    for r in rows:
        if r["fingerprint"] in skip:
            done.append(r["fingerprint"])
            continue
        if _in_warehouse(r["fingerprint"]):
            done.append(r["fingerprint"])
            continue
        try:
            node = _node_from_row(r)
        except Exception as exc:
            stale.append((r["fingerprint"], f"parse: {exc}"))
            continue
        errs = G.validate(node)
        if errs:
            stale.append((r["fingerprint"], "; ".join(errs)[:180]))
            continue
        gate = _parse_gate(r)
        if _pre_evaluation_direction_from_gate(gate) not in ("positive", "negative"):
            stale.append((
                r["fingerprint"],
                "direction:missing_or_invalid_pre_evaluation_direction",
            ))
            continue
        out.append(r)
    ranked = _rank_queue_rows(out)
    return (ranked[:limit] if limit > 0 else ranked), stale, done


def _build_factor_screen_cmd(args) -> List[str]:
    """构造 factor_screen 命令，确保 --deep-eval 与 --admit 不同时出现。

    入参:
        args: 含 admit、walk_forward 属性的参数对象。
    出参:
        可直接交给 subprocess.run 的参数列表。
    """
    cmd = [
        sys.executable,
        str(ROOT / "scripts" / "training" / "factor_screen.py"),
        "--factor-list",
        str(QUEUE_JSON),
    ]
    cmd.append("--admit" if getattr(args, "admit", False) else "--deep-eval")
    if getattr(args, "walk_forward", False):
        cmd.append("--walk-forward")
    return cmd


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
    backlog_counts = _queue_family_counts(led, args.family)
    if backlog_counts:
        print(
            "[积压分布] "
            + " / ".join(f"{fam}:{cnt}" for fam, cnt in backlog_counts.items())
        )
    rows, stale, done_wh = _queue_rows(led, args.family, args.limit)
    if done_wh:
        print(f"  [资产去重] {len(done_wh)} 条 to_warehouse 已有正式资产或 warehouse 产物"
              f"（{', '.join(bridge.name_for(fp) for fp in done_wh[:6])}"
              f"{' ...' if len(done_wh) > 6 else ''}），已跳过不送深评")
    if stale:
        print(
            f"  [过期队列] to_warehouse 中 {len(stale)} 条按现行 grammar/方向门不合格"
            "（不会占用本次 quota）"
        )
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

    entries, skipped_direction = build_queue_entries(rows)
    if skipped_direction:
        print(
            f"  [方向门] 跳过 {len(skipped_direction)} 条："
            + ", ".join(skipped_direction[:6])
        )
    if not entries:
        print("[方向门] 无可消费队列条目；未覆盖现有队列文件")
        led.close()
        return 0

    # 1) 队列 YAML（落在 factor_data/mining/，刻意不放 factor_library：
    #    该目录每个 *.yaml 都会被 FactorLibraryManager.list_strategies() 当正式家族扫描，
    #    队列文件混进去会被误当正式因子；本文件仅供 --factor-list 查定义）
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
    bridge.atomic_write_text(
        QUEUE_YAML, yaml.safe_dump(header, allow_unicode=True, sort_keys=False)
    )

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
    print(
        "[积压预处理] 家族轮转优先级 "
        + " → ".join(BACKLOG_FAMILY_ORDER)
        + "；同家族按快筛质量分排序"
    )
    for e in entries:
        print(f"    {e['name']}  {e['category']}  h={e['mining_meta']['label_horizon']}d"
              f"  {e['expression']['qlib']}")
    print(f"  YAML: {QUEUE_YAML}")
    print(f"  名单: {QUEUE_JSON}")

    cmd = _build_factor_screen_cmd(args)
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
