"""bench_lite_eval.py — 快筛基准与 qlib 口径对齐（阶段 0 第 3、4 步）。

[用途]
    1) 测：面板加载耗时、单表达式耗时、内存峰值、按日预算的外推吞吐。
    2) 校验：本地向量化求值器与 qlib 的 D.features 是否逐位一致。
       这是整个系统唯一不可妥协的验收项——本地求值与 qlib 不一致，
       快筛的 IC 与 A 段/深评的 IC 就是两个东西，排序失去意义。

[用法]
    python scripts/mining/bench_lite_eval.py --n 120 --exprs 20
    python scripts/mining/bench_lite_eval.py --n 500 --exprs 50 --force-rebuild

[产出]
    factor_data/mining/bench_report.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from qlworks.mining import grammar as G              # noqa: E402
from qlworks.mining.generator import Generator      # noqa: E402
from qlworks.mining.lite_eval import LiteEval       # noqa: E402

PARITY_EXPRS = [
    "Mean($close, 20)",
    "Std($close, 20)",
    "Corr($close, $volume, 20)",
    "Slope($close, 20)",
    "($close / Ref($close, 20) - 1)",
    "If(Gt($close, Mean($close, 20)), $volume, 0)",
    "Greater($close, Mean($close, 20))",
    "If(Gt($close, Mean($volume, 20)), $amount, $volume)",
    # 2026-12-14 新增：时序排名算子 + 财务字段（PIT 物化后首次对齐）
    "Rank($close, 20)",
    "Rank($netprofit_yoy, 60)",
    "$roe",
    "Mean($roe, 20)",
]


def _panel_memory_mb(panel) -> float:
    return sum(df.memory_usage(deep=True).sum() for df in panel.values()) / 1024 / 1024


def check_parity(lite: LiteEval, exprs, n_instruments: int = 60) -> list:
    """逐表达式比较本地求值与 qlib D.features 的最大绝对误差。"""
    from qlworks.mining.lite_eval import _init_qlib
    from qlib.data import D

    _init_qlib()  # 面板缓存命中时 prepare 不会初始化 qlib，这里单独补上

    insts = lite.instruments[:n_instruments]  # 小写，用于本地结果过滤
    insts_q = [c.upper() for c in insts]      # qlib 查询需大写
    results = []
    for expr in exprs:
        try:
            node = G.parse(expr)
        except Exception as exc:
            results.append({"expr": expr, "status": f"解析失败: {exc}", "max_abs_diff": None})
            continue
        errs = G.validate(node)
        if errs:
            results.append({"expr": expr, "status": f"校验未通过: {errs[0]}", "max_abs_diff": None})
            continue
        try:
            local = lite.evaluate_node(node)
            local = local[local.index.get_level_values("instrument").isin(insts)]
            raw = D.features(insts_q, [expr], lite.start, lite.end)
            if raw.empty:
                results.append({"expr": expr, "status": "qlib 返回空", "max_abs_diff": None})
                continue
            if getattr(raw.columns, "nlevels", 1) > 1:
                raw.columns = raw.columns.droplevel(1)
            s_q = raw.iloc[:, 0].rename("q")
            # qlib 返回大写代码（000008.SZ），本地面板统一小写，必须对齐后再比较
            s_q.index = s_q.index.set_levels(
                [lv.str.lower() if lv.name == "instrument" else lv for lv in s_q.index.levels]
            )
            s_l = local.rename("l")
            both = s_q.to_frame().join(s_l, how="inner")
            # 覆盖率一致性：一侧有值、另一侧 NaN 的行数（口径不一致的直接证据）
            qv, lv = both["q"].notna(), both["l"].notna()
            mask_mismatch = int((qv ^ lv).sum())
            joined = both.dropna()
            if not len(joined):
                results.append({"expr": expr, "status": "无重叠样本", "max_abs_diff": None,
                                "mask_mismatch": mask_mismatch})
                continue
            diff = float((joined["q"] - joined["l"]).abs().max())
            # qlib 特征以 float32 存储，绝对一致不可能；用相对误差判定
            scale = float(np.abs(joined["q"]).max()) or 1.0
            rel = diff / scale
            ok = rel < 1e-5 and mask_mismatch == 0
            results.append({
                "expr": expr,
                "status": "ok" if ok else "不一致",
                "max_abs_diff": diff,
                "rel_diff": rel,
                "mask_mismatch": mask_mismatch,
                "n_compared": int(len(joined)),
            })
        except Exception as exc:
            results.append({"expr": expr, "status": f"异常: {exc}", "max_abs_diff": None})
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description="快筛基准与口径对齐")
    ap.add_argument("--n", type=int, default=500, help="抽样股票数")
    ap.add_argument("--start", default="2010-01-01")
    ap.add_argument("--end", default="2022-12-31")
    ap.add_argument("--exprs", type=int, default=20, help="计时用的随机表达式条数")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--force-rebuild", action="store_true", help="忽略 parquet 缓存重建面板")
    ap.add_argument("--skip-parity", action="store_true")
    ap.add_argument("--out", default=str(ROOT / "factor_data" / "mining" / "bench_report.json"))
    args = ap.parse_args()

    lite = LiteEval(n_instruments=args.n, start=args.start, end=args.end, seed=args.seed)

    print("=" * 66)
    print("快筛基准")
    print("=" * 66)
    t0 = time.time()
    lite.prepare(force=args.force_rebuild)
    prepare_s = time.time() - t0
    mem = _panel_memory_mb(lite.panel)
    print(f"  面板: {len(lite.instruments)} 只 × {len(lite._dates)} 日 × {len(lite.panel)} 字段")
    print(f"  准备耗时: {prepare_s:.1f}s   常驻内存: {mem:.0f} MB")
    print(f"  标签样本: {len(lite.label):,}")

    # 计时：随机表达式逐条求值
    gen = Generator(fields=G.numeric_fields())
    nodes = gen.sample(max(args.exprs, 5), seed=args.seed)
    t0 = time.time()
    ok = 0
    for node in nodes:
        try:
            lite.evaluate_node(node)
            ok += 1
        except Exception:
            pass
    eval_s = time.time() - t0
    per_expr = eval_s / max(ok, 1)
    print(f"\n  求值+to_series: {ok}/{len(nodes)} 条成功，{eval_s:.1f}s，单条 {per_expr * 1000:.0f} ms")
    print(f"  单进程吞吐: {3600 / max(per_expr, 1e-6):,.0f} 条/小时 "
          f"（8 进程线性外推 {8 * 3600 / max(per_expr, 1e-6):,.0f} 条/小时）")
    print(f"  1 万条单进程预计: {10000 * per_expr / 60:.1f} 分钟")

    # 生产主路径：批量求值 + metrics_from_wide（mine_factors._eval_payload 走的就是这条）
    items = [(f"B{i}", n) for i, n in enumerate(nodes)]
    t0 = time.time()
    try:
        lite.evaluate_batch(items, indmv_names=None)
        batch_ok = len(items)
    except Exception as exc:
        batch_ok = 0
        print(f"  [告警] evaluate_batch 失败: {exc}")
    batch_s = time.time() - t0
    per_batch_expr = batch_s / max(batch_ok, 1)
    print(f"  批量求值+快筛指标(含indmv): {batch_ok} 条，{batch_s:.1f}s，单条 {per_batch_expr * 1000:.0f} ms")
    print(f"  生产路径单进程吞吐: {3600 / max(per_batch_expr, 1e-6):,.0f} 条/小时 "
          f"（8 进程线性外推 {8 * 3600 / max(per_batch_expr, 1e-6):,.0f} 条/小时）")
    sc = lite._sub_cache
    print(f"  子树缓存: hits={sc.hits} misses={sc.misses} nbytes={sc.nbytes / 1048576:.1f}MB")

    parity = []
    if not args.skip_parity:
        print("\n  口径对齐（本地求值 vs qlib D.features，前 60 只股票）:")
        parity = check_parity(lite, PARITY_EXPRS)
        for r in parity:
            d = r["max_abs_diff"]
            rel = r.get("rel_diff")
            mm = r.get("mask_mismatch")
            flag = "OK " if r["status"] == "ok" else "!! "
            dstr = f"{d:.3e}" if isinstance(d, float) and np.isfinite(d) else "—"
            rstr = f"{rel:.2e}" if isinstance(rel, float) and np.isfinite(rel) else "—"
            mstr = "—" if mm is None else str(mm)
            print(f"    {flag}{r['expr'][:44]:<46} max|diff|={dstr}  相对={rstr}  缺失错位={mstr}  {r['status']}")

    payload = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "n_instruments": args.n,
        "start": args.start,
        "end": args.end,
        "n_dates": int(len(lite._dates)),
        "n_fields": len(lite.panel),
        "panel_memory_mb": round(mem, 1),
        "prepare_seconds": round(prepare_s, 2),
        "eval_seconds": round(eval_s, 2),
        "n_evaluated": ok,
        "per_expr_seconds": round(per_expr, 4),
        "per_hour_single": int(3600 / max(per_expr, 1e-6)),
        "per_hour_8proc_estimate": int(8 * 3600 / max(per_expr, 1e-6)),
        "minutes_for_10k_single": round(10000 * per_expr / 60, 2),
        "batch_eval_seconds": round(batch_s, 2),
        "batch_per_expr_seconds": round(per_batch_expr, 4),
        "batch_per_hour_single": int(3600 / max(per_batch_expr, 1e-6)),
        "batch_per_hour_8proc_estimate": int(8 * 3600 / max(per_batch_expr, 1e-6)),
        "batch_minutes_for_10k_single": round(10000 * per_batch_expr / 60, 2),
        "subtree_cache_hits": int(sc.hits),
        "subtree_cache_misses": int(sc.misses),
        "subtree_cache_nbytes": int(sc.nbytes),
        "parity": parity,
        "parity_pass": all(r["status"] == "ok" for r in parity) if parity else None,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n  报告已写入: {out}")

    if parity:
        bad = [r for r in parity if r["status"] != "ok"]
        print("\n  [验收] " + ("口径对齐全部通过" if not bad else f"{len(bad)} 条不一致，需修求值器"))


if __name__ == "__main__":
    main()