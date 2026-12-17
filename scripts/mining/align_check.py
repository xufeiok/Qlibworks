"""align_check.py — 快筛口径与既有评测的秩相关校验（阶段 0 第 4 步）。

[用途]
    取已在库的因子，在抽样面板上重算周频 IC，与 registry.json 中记录的
    ic_mean 比较"跨因子秩相关"。验收线：≥0.7（只看排序，不看绝对值）。

[为什么只看排序]
    抽样面板 500 只、窗口 2010-2022、不做因子侧 Ridge 中性化，绝对值必然
    系统性偏离正式口径（正式口径是 3489 只、2020-2025、含中性化）。
    快筛只负责把有希望的排到前面，所以排序一致就够用。

[用法]
    python scripts/mining/align_check.py --n 120
    python scripts/mining/align_check.py --start 2020-01-01 --end 2022-12-31

[产出]
    factor_data/mining/align_report.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from qlworks.mining import grammar as G          # noqa: E402
from qlworks.mining.lite_eval import LiteEval   # noqa: E402


def load_registry_ic() -> dict:
    """读取 registry.json 中的 ic_mean（键=因子名）。

    registry.json 的 factors 是**列表**，每条含 name 与 ic_mean（或 version_history[-1]）。
    """
    p = ROOT / "factor_data" / "registry" / "registry.json"
    if not p.exists():
        return {}
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return {}
    items = data.get("factors") or []
    if isinstance(items, dict):
        items = [dict(v, name=k) for k, v in items.items() if isinstance(v, dict)]
    out = {}
    for meta in items:
        if not isinstance(meta, dict):
            continue
        name = meta.get("name")
        if not name:
            continue
        cands = [meta.get(k) for k in ("ic_mean", "ic", "fast_ic")]
        hist = meta.get("version_history") or []
        if isinstance(hist, list) and hist and isinstance(hist[-1], dict):
            cands.append(hist[-1].get("ic_mean"))
        for v in cands:
            if isinstance(v, (int, float)) and np.isfinite(v):
                out[str(name)] = float(v)
                break
    return out


def load_library_exprs() -> dict:
    """扫描因子库 YAML，返回 {因子名: qlib 表达式}。"""
    import yaml

    lib = ROOT / "factor_data" / "factor_library"
    out = {}
    for p in sorted(lib.glob("*.yaml")):
        try:
            cfg = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        except Exception:
            continue
        for fd in cfg.get("factors", []) or []:
            name = fd.get("name")
            expr = fd.get("expression")
            if isinstance(expr, dict):
                expr = expr.get("qlib", "")
            if name and expr:
                out[str(name)] = str(expr)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="快筛口径对齐校验")
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--start", default="2010-01-01")
    ap.add_argument("--end", default="2022-12-31")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--force-rebuild", action="store_true")
    ap.add_argument("--out", default=str(ROOT / "factor_data" / "mining" / "align_report.json"))
    args = ap.parse_args()

    reg_ic = load_registry_ic()
    exprs = load_library_exprs()
    common = [n for n in reg_ic if n in exprs]

    print("=" * 66)
    print("口径对齐校验")
    print("=" * 66)
    print(f"  registry 有 IC 记录: {len(reg_ic)} 个；因子库可解析表达式: {len(exprs)} 个；交集: {len(common)} 个")
    if len(common) < 5:
        print("  [跳过] 交集不足 5 个，无法计算秩相关")
        return

    lite = LiteEval(n_instruments=args.n, start=args.start, end=args.end, seed=args.seed)
    t0 = time.time()
    lite.prepare(force=args.force_rebuild)
    print(f"  面板就绪: {len(lite.instruments)} 只 × {len(lite._dates)} 日（{time.time() - t0:.1f}s）")

    items = []
    fallback = []      # 语法层不支持的因子，退回 qlib 求值（只用于校验快筛管线口径）
    rows = []
    for name in common:
        try:
            node = G.parse(exprs[name])
        except Exception:
            fallback.append(name)
            continue
        errs = G.validate(node)
        if errs:
            fallback.append(name)
            continue
        items.append((name, node))

    if not items and not fallback:
        print("  [中断] 没有可求值的因子")
        return

    frames = {}
    if items:
        metrics, _ = lite.evaluate_batch(items, progress=True)
        for name, _node in items:
            frames[name] = metrics.loc[name] if name in metrics.index else None
    if fallback:
        # 这些因子的表达式用了语法层/qlib 不支持的形式（如 duckdb 专属 Rank），
        # 但 warehouse 里已有全量物化值，直接读来算同一套周频 IC 即可完成对照。
        wh = ROOT / "factor_data" / "warehouse"
        done = []
        for name in list(fallback):
            p = wh / name / "data.parquet"
            if not p.exists():
                rows.append({"name": name, "status": "仓库无物化值"})
                continue
            s = pd.read_parquet(p, columns=["value"])["value"]
            s.index = s.index.set_levels(
                [lv.str.lower() if lv.name == "instrument" else lv for lv in s.index.levels]
            )
            s = s[s.index.get_level_values("instrument").isin(lite.instruments)]
            s = s[(s.index.get_level_values("datetime") >= pd.Timestamp(lite.start))
                  & (s.index.get_level_values("datetime") <= pd.Timestamp(lite.end))]
            m, _ = lite.metrics_from_frame(s.rename(name).to_frame())
            frames[name] = m.loc[name] if name in m.index else None
            done.append(name)
        fallback = done
        print(f"  [回退] {len(done)} 个因子语法层不支持，改用 warehouse 物化值对照")

    for name, m in frames.items():
        if m is None or not np.isfinite(float(m.get("ic", np.nan))):
            rows.append({"name": name, "status": "求值无效"})
            continue
        rows.append({
            "name": name,
            "status": "ok",
            "lite_ic": float(m["ic"]),
            "lite_icir": float(m.get("icir", np.nan)),
            "registry_ic": reg_ic[name],
            "coverage": float(m.get("coverage", np.nan)),
        })

    ok = [r for r in rows if r["status"] == "ok" and np.isfinite(r.get("lite_ic", np.nan))]
    print(f"\n  可比较因子: {len(ok)}")
    print(f"  {'因子':<28}{'快筛IC':>10}{'注册表IC':>11}{'差':>10}")
    for r in sorted(ok, key=lambda x: -abs(x["lite_ic"]))[:20]:
        print(f"  {r['name'][:26]:<28}{r['lite_ic']:>10.4f}{r['registry_ic']:>11.4f}"
              f"{r['lite_ic'] - r['registry_ic']:>10.4f}")

    rank_corr = rank_corr_abs = None
    if len(ok) >= 3:
        from scipy.stats import spearmanr

        a = np.array([r["lite_ic"] for r in ok])
        b = np.array([r["registry_ic"] for r in ok])
        rank_corr = float(spearmanr(a, b).correlation)
        rank_corr_abs = float(spearmanr(np.abs(a), np.abs(b)).correlation)
        print(f"\n  跨因子秩相关（IC 符号敏感）: {rank_corr:.3f}")
        print(f"  跨因子秩相关（|IC| 幅度）  : {rank_corr_abs:.3f}")
        print("  [验收] " + ("通过（≥0.7）" if max(rank_corr, rank_corr_abs) >= 0.7
                              else "未达标（<0.7），需检查抽样/口径"))

    payload = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "n_instruments": args.n,
        "start": args.start,
        "end": args.end,
        "n_common": len(common),
        "n_compared": len(ok),
        "rank_corr": rank_corr,
        "rank_corr_abs": rank_corr_abs,
        "rows": rows,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n  报告已写入: {out}")


if __name__ == "__main__":
    main()