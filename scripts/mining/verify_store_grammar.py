"""FactorStore grammar 直通验证：值与 qlib 逐点一致？耗时差多少？

背景：factor_store 新增第 2.5 层 _try_grammar，让含 Corr/IdxMax/Slope 这类
DuckDB 翻不了的挖掘表达式直接走 mining.grammar 的宽表引擎。这一层是否可信，
不看代码看数据：同一条表达式分别用 grammar 与 qlib 各算一遍，比截面秩相关。

运行：
    python scripts/mining/verify_store_grammar.py            # 默认 300 只
    python scripts/mining/verify_store_grammar.py --n 100    # 更快
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from qlworks.evaluation.factor_store import FactorStore          # noqa: E402
from qlworks.pipeline_config import resolve_instrument_codes, INSTRUMENTS  # noqa: E402

# 三条各含一个 DuckDB 翻不了的算子（Corr / IdxMax / Slope），
# 且都是挖掘器真实会产出的形态（见 mine_factors.py 的算子白名单）。
CASES = [
    ("Corr($amount, $total_mv, 10)", "Corr"),
    ("IdxMax($close, 20) / 20", "IdxMax"),
    ("Slope($close, 20)", "Slope"),
]

START, END = "2023-01-01", "2024-12-31"


def _rank_corr(a: pd.Series, b: pd.Series) -> float:
    """逐日截面秩相关的中位数（两边先按 (instrument, datetime) 对齐）。"""
    if a.empty or b.empty:
        return float("nan")
    da = a.iloc[:, 0].unstack("instrument") if a.index.nlevels == 2 else None
    db = b.iloc[:, 0].unstack("instrument") if b.index.nlevels == 2 else None
    if da is None or db is None:
        return float("nan")
    ia = da.index.intersection(db.index)
    ca = da.columns.intersection(db.columns)
    if len(ia) == 0 or len(ca) == 0:
        return float("nan")
    ra = da.loc[ia, ca].rank(axis=1)
    rb = db.loc[ia, ca].rank(axis=1)
    m = ra.notna() & rb.notna()
    valid = m.sum(axis=1) >= 20
    if not valid.any():
        return float("nan")
    corrs = ra[valid].corrwith(rb[valid], axis=1)
    return float(np.nanmedian(corrs.to_numpy()))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300, help="股票池只数（越小越快）")
    args = ap.parse_args()

    pool = resolve_instrument_codes(INSTRUMENTS)[: args.n]
    store = FactorStore()
    print("=" * 74)
    print(f"  FactorStore grammar 直通验证  股票池 {len(pool)} 只  {START} ~ {END}")
    print("=" * 74)

    rows = []
    for expr, tag in CASES:
        t0 = time.monotonic()
        g = store._try_grammar("probe", expr, START, END, pool)
        t_g = time.monotonic() - t0
        t0 = time.monotonic()
        q = store._try_qlib("probe", expr, START, END, pool)
        t_q = time.monotonic() - t0
        if g is None or q is None:
            print(f"  [跳过] {tag:<8} grammar={'空' if g is None else 'ok'} "
                  f"qlib={'空' if q is None else 'ok'}")
            continue
        rho = _rank_corr(g, q)
        speed = (t_q / t_g) if t_g > 0 else float("nan")
        print(f"  {tag:<8} grammar {t_g:5.1f}s / {len(g):>8,} 行   "
              f"qlib {t_q:5.1f}s / {len(q):>8,} 行   "
              f"秩相关 {rho:.4f}   加速 {speed:.2f}×")
        rows.append({"expr": expr, "tag": tag, "rank_corr": rho,
                     "t_grammar": round(t_g, 2), "t_qlib": round(t_q, 2),
                     "rows_grammar": len(g), "rows_qlib": len(q)})

    print("-" * 74)
    if not rows:
        print("  ❌ 没有任何一条case跑通")
        return 1
    ok = [r for r in rows if r["rank_corr"] >= 0.99]
    print(f"  一致性: {len(ok)}/{len(rows)} 条秩相关 ≥ 0.99")

    # ── 批量对照：单条慢不代表批量慢，这里量出摊薄效果 ──
    batch_exprs = [
        (f"B{i:02d}", e) for i, e in enumerate([
            "Corr($close, $volume, 10)", "Corr($amount, $total_mv, 20)",
            "IdxMax($high, 20) / 20", "IdxMin($low, 20) / 20",
            "Slope($close, 20)", "Slope($amount, 10)",
            "Mean($close, 5) / Std($close, 20)", "EMA($close, 12)",
            "Corr($close, $circ_mv, 5)", "Rank($volume, 20)",
        ])
    ]
    t0 = time.monotonic()
    got = store.batch_via_grammar(batch_exprs, START, END, pool)
    t_batch = time.monotonic() - t0
    t0 = time.monotonic()
    for nm, ex in batch_exprs:
        store._try_qlib(nm, ex, START, END, pool)
    t_serial = time.monotonic() - t0
    print(f"  批量({len(batch_exprs)}条): grammar 共享面板 {t_batch:5.1f}s / "
          f"{len(got)} 条成功   vs    qlib 逐条 {t_serial:5.1f}s   "
          f"加速 {t_serial / t_batch if t_batch > 0 else float('nan'):.2f}×")
    rows_batch = {"n_expr": len(batch_exprs), "n_ok": len(got),
                  "t_batch": round(t_batch, 2), "t_serial": round(t_serial, 2),
                  "speedup": round(t_serial / t_batch, 2) if t_batch > 0 else None}
    print("-" * 74)
    out = ROOT / "factor_data" / "mining" / "store_grammar_verify.json"
    import json
    out.write_text(json.dumps({"generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                               "n_instruments": len(pool), "period": [START, END],
                               "cases": rows, "batch": rows_batch},
                              ensure_ascii=False, indent=2),
                   encoding="utf-8")
    print(f"  明细: {out}")
    return 0 if len(ok) == len(rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())