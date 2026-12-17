"""量化快筛缺口：因子暴露行业/市值后，IC 里有多少是"伪 alpha"。

背景：lite_eval 的 _exposure_metrics_wide 只对 log($close) 做正交，
但面板里已经加载了 $sw_l1 和 $circ_mv（prepare 走 G.numeric_fields() 全字段），
也就是说行业+市值联合正交只差几行矩阵运算却一直没做。
专家文档把这条列为快筛与深评"排序失真"的根因，这里用数据给出量级。

口径：
    原 IC       = 因子宽表与标签的逐日截面 Spearman IC 均值
    纯化 IC     = 因子先按 $sw_l1 做行业内去均值，再对 log($circ_mv) 做偏相关，
                  然后与标签算逐日 IC（标签本身已是行业+市值中性化的 DK_L）
    保留率      = 纯化 IC / 原 IC（同号时才有意义；反号记为负）
判读：
    保留率低 → 该因子的 IC 主要来自行业/市值暴露，快筛按原 IC 排序会高估它。

运行：
    python scripts/mining/audit_fast_orthogonality.py
    python scripts/mining/audit_fast_orthogonality.py --per-family 8
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from qlworks.mining import grammar as G          # noqa: E402
from qlworks.mining.lite_eval import LiteEval   # noqa: E402

LIB = ROOT / "factor_data" / "factor_library"
FAMILIES = ["quality", "value", "momentum_price", "sentiment", "risk"]


def load_exprs(fam: str, limit: int) -> list[tuple[str, str]]:
    """取某家族里 grammar 能解析的表达式（CH:/duckdb 语法跳过）。"""
    p = LIB / f"{fam}_factors.yaml"
    if not p.exists():
        return []
    data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    out = []
    for f in data.get("factors") or []:
        expr = (f.get("expression") or {})
        q = expr.get("qlib") if isinstance(expr, dict) else str(expr)
        if not q or not isinstance(q, str) or q.startswith("CH:"):
            continue
        try:
            G.parse(q)
        except Exception:
            continue
        out.append((f.get("name"), q))
        if len(out) >= limit:
            break
    return out


def industry_demean(x: pd.DataFrame, ind: pd.DataFrame) -> pd.DataFrame:
    """按 $sw_l1 行业内去均值（宽表逐日广播），等价于 IndNeutralize 的向量化实现。

    入参:
        x:   (date × instrument) 因子宽表
        ind: (date × instrument) 行业编码宽表（数值）
    出参:
        同形状宽表，每个交易日内减去所属行业的均值。
    注意:
        行业编码缺失的样本保持 NaN（不参与后续 IC），不要用全市场均值兜底，
        否则会凭空制造一份"市场中性化"，与深评的行业中性化口径不一致。
    """
    out = pd.DataFrame(np.nan, index=x.index, columns=x.columns, dtype="float64")
    codes = np.unique(ind.to_numpy()[np.isfinite(ind.to_numpy())])
    ind_np = ind.reindex(index=x.index, columns=x.columns).to_numpy()
    x_np = x.to_numpy(dtype="float64")
    res = np.full_like(x_np, np.nan)
    for c in codes:
        mask = ind_np == c
        if not mask.any():
            continue
        sub = np.where(mask, x_np, np.nan)
        with np.errstate(invalid="ignore"):
            mu = np.nanmean(sub, axis=1, keepdims=True)
        res = np.where(mask, sub - mu, res)
    out.iloc[:, :] = res
    return out


def _load_industry(ev: LiteEval) -> pd.DataFrame | None:
    """取申万一级行业编码宽表。

    [为什么单独拉] $sw_l1 在 registry 里 is_categorical=True，numeric_fields() 会把它
        排除，所以 LiteEval 面板天然没有行业列——这正是"快筛无法做行业中性化"的
        物理原因，不是忘了写代码。这里按需补拉一次并缓存，不改变主流程。
    出参: (date × instrument) 行业编码宽表；失败返回 None。
    """
    if "$sw_l1" in ev.panel:
        return ev.panel["$sw_l1"]
    cache = ROOT / "factor_data" / "mining" / f"_ind_sw1_{len(ev.instruments)}.parquet"
    if cache.exists():
        long = pd.read_parquet(cache)
    else:
        from qlworks.mining.lite_eval import _init_qlib
        _init_qlib()
        from qlib.data import D
        frames = []
        q = pd.Index(ev.instruments)
        for i in range(0, len(q), 250):
            raw = D.features(q[i:i + 250], ["$sw_l1"], ev.start, ev.end)
            if not raw.empty:
                if isinstance(raw.columns, pd.MultiIndex):
                    raw.columns = [c[0] for c in raw.columns]
                frames.append(raw)
        if not frames:
            return None
        long = pd.concat(frames).sort_index()
        long.index = long.index.set_levels(
            [lv.str.lower() if lv.name == "instrument" else lv for lv in long.index.levels]
        )
        long.to_parquet(cache)
    return long["$sw_l1"].unstack("instrument").sort_index()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-family", type=int, default=6, help="每族抽样条数")
    ap.add_argument("--n", type=int, default=800, help="面板股票数")
    args = ap.parse_args()

    t0 = time.monotonic()
    ev = LiteEval(n_instruments=args.n, start="2010-01-01", end="2022-12-31", seed=7)
    ev.prepare()
    print(f"面板就绪 {time.monotonic() - t0:.1f}s：{len(ev.instruments)} 只 × {len(ev._dates)} 日")

    ind = _load_industry(ev)
    mv = ev.panel.get("$circ_mv")
    if ind is None or mv is None:
        print("❌ 缺少 $sw_l1 或 $circ_mv，无法做联合正交")
        return 1
    ev.use_horizon(5)

    rows = []
    for fam in FAMILIES:
        seg = load_exprs(fam, args.per_family)
        if not seg:
            continue
        wides = {}
        for nm, ex in seg:
            try:
                wides[nm] = G.evaluate(G.parse(ex), ev.panel)
            except Exception:
                continue
        if not wides:
            continue
        # 原 IC 与纯化后 IC 都用同一套标签，差异只来自因子侧是否正交
        base_w = ev._daily_ic_wide(wides)
        neu_w = {}
        for nm, w in wides.items():
            dm = industry_demean(w, ind)
            # 对 log(市值) 再做一次偏相关（FWL 的相关系数形式，与深评同源思路）
            y = ev._label_wide.reindex(index=w.index, columns=w.columns)
            mv_np = np.log(np.where(mv.reindex(index=w.index, columns=w.columns).to_numpy() > 0,
                                    mv.reindex(index=w.index, columns=w.columns).to_numpy(), np.nan))
            x_np = dm.to_numpy(dtype="float64")
            y_np = y.to_numpy(dtype="float64")
            r_xy = ev._rowwise_corr(x_np, y_np)
            r_xp = ev._rowwise_corr(x_np, mv_np)
            r_py = ev._rowwise_corr(mv_np, y_np)
            den = np.sqrt(np.maximum((1.0 - r_xp ** 2) * (1.0 - r_py ** 2), 1e-12))
            with np.errstate(divide="ignore", invalid="ignore"):
                neu_w[nm] = pd.Series((r_xy - r_xp * r_py) / den, index=w.index)
        neu_df = pd.DataFrame(neu_w)

        for nm in wides:
            if nm not in base_w.columns or nm not in neu_df.columns:
                continue
            b = float(base_w[nm].dropna().mean()) if base_w[nm].notna().any() else np.nan
            n = float(neu_df[nm].dropna().mean()) if neu_df[nm].notna().any() else np.nan
            keep = (n / b) if (np.isfinite(b) and abs(b) > 1e-9 and np.isfinite(n)) else np.nan
            rows.append({"family": fam, "name": nm, "ic_raw": b, "ic_neutral": n,
                         "keep": keep, "flip": bool(np.isfinite(b) and np.isfinite(n) and b * n < 0)})

    if not rows:
        print("没有可比对的因子")
        return 1

    d = pd.DataFrame(rows)
    print("\n" + "=" * 78)
    print("  行业+市值联合正交前后的 IC 对比（标签已是 DK_L 中性化）")
    print("=" * 78)
    print(d.to_string(index=False, float_format=lambda v: f"{v:+.4f}"))

    print("\n" + "-" * 78)
    print("  分家族汇总")
    print("-" * 78)
    g = d.groupby("family").agg(
        n=("name", "size"),
        keep_median=("keep", "median"),
        keep_min=("keep", "min"),
        flip_n=("flip", "sum"),
    )
    print(g.to_string(float_format=lambda v: f"{v:+.3f}"))
    tot = len(d)
    weak = int((d["keep"].abs() < 0.5).sum())
    flip = int(d["flip"].sum())
    print(f"\n  合计 {tot} 条：|保留率|<50% 有 {weak} 条（{weak / tot:.0%}），"
          f"纯化后方向翻转 {flip} 条")
    print(f"  保留率中位数 {d['keep'].median():+.3f}")

    out = ROOT / "factor_data" / "mining" / "fast_orthogonality_audit.json"
    out.write_text(d.to_json(orient="records", force_ascii=False, indent=2), encoding="utf-8")
    print(f"  明细: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())