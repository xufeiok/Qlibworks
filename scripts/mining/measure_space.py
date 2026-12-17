"""measure_space.py — 语法空间测量（阶段 0 第 2 步）。

[用途]
    回答"这套 grammar 一共能枚举出多少条互不相同的因子"。
    这个数字决定每天 1 万条的吞吐能维持多久：总量 / 日预算 = 见底天数。
    若总量 < 2 万，说明字段太少，应先扩字段（field_registry + 物化），
    而不是加大生成预算。

[用法]
    python scripts/mining/measure_space.py --max-exprs 200000
    python scripts/mining/measure_space.py --with-level3 --max-exprs 500000

[产出]
    factor_data/mining/space_report.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from qlworks.mining import grammar as G            # noqa: E402
from qlworks.mining.generator import Generator    # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description="语法空间测量")
    ap.add_argument("--max-exprs", type=int, default=200000, help="唯一表达式上限")
    ap.add_argument("--with-level3", action="store_true", help="是否枚举三阶（更慢，覆盖更广）")
    ap.add_argument("--daily-budget", type=int, default=10000, help="用于估算见底天数的日试次预算")
    ap.add_argument("--out", default=str(ROOT / "factor_data" / "mining" / "space_report.json"))
    args = ap.parse_args()

    registry = G.load_registry()
    fields = G.numeric_fields(registry)
    avail = sorted(k for k, v in registry.items() if v.available)
    blocked = sorted(k for k, v in registry.items() if not v.available)

    print("=" * 66)
    print("语法空间测量")
    print("=" * 66)
    print(f"  可用数值字段({len(fields)}): {', '.join(fields)}")
    print(f"  已登记字段({len(avail)} 可用 / {len(blocked)} 未物化)")
    print(f"  窗口集合: {list(G.DEFAULT_WINDOWS)}   深度上限: {G.MAX_DEPTH}   节点上限: {G.MAX_NODES}")

    gen = Generator(fields=fields)
    est = gen.estimate_universe_size()
    t0 = time.time()
    nodes = gen.enumerate_universe(args.max_exprs, with_level3=args.with_level3)
    elapsed = time.time() - t0

    by_depth = Counter(G.complexity(n)[0] for n in nodes)
    by_root = Counter(n.op or ("FIELD" if n.field else "CONST") for n in nodes)
    by_field_cnt = Counter(G.count_fields(n) for n in nodes)
    reached_cap = len(nodes) >= args.max_exprs
    days = est["total"] / max(args.daily_budget, 1)

    capped = len(nodes) < est["total"]
    state = "已达上限" if reached_cap else ("家族配额截断，仅覆盖前段" if capped else "已穷尽")
    print(f"\n  本次枚举: {len(nodes):,} 条（{elapsed:.1f}s，{state}）")
    print(f"  解析法估算（level<=2 全量）: {est['total']:,} 条"
          f"  [一阶 {est['level1']} / 四则 {est['arith']} / 比较 {est['cmp']}"
          f" / Corr {est['corr']} / Slope {est['slope']}]")
    print(f"  按深度: {dict(sorted(by_depth.items()))}")
    print(f"  按根算子: {dict(by_root.most_common(8))}")
    print(f"  按字段数: {dict(sorted(by_field_cnt.items()))}")
    print(f"\n  按日预算 {args.daily_budget:,}（level<=2 全量）估算见底天数: {days:.1f} 天")
    if days < 30:
        print("  [结论] 空间不足 1 个月，优先扩字段而不是加算力")
    else:
        print("  [结论] 空间可支撑 1 个月以上，可先进阶段 1 搭闭环")

    payload = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "fields": fields,
        "fields_unavailable": blocked,
        "windows": list(G.DEFAULT_WINDOWS),
        "max_depth": G.MAX_DEPTH,
        "max_nodes": G.MAX_NODES,
        "with_level3": args.with_level3,
        "total": len(nodes),
        "estimate_level2": est,
        "reached_cap": reached_cap,
        "by_depth": dict(sorted(by_depth.items())),
        "by_root_op": dict(by_root.most_common()),
        "by_field_count": dict(sorted(by_field_cnt.items())),
        "daily_budget": args.daily_budget,
        "exhaust_days": round(days, 2),
        "elapsed_seconds": round(elapsed, 2),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n  报告已写入: {out}")


if __name__ == "__main__":
    main()