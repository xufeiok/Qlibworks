"""L2 可交易门的验收：17 条深评真值 vs 快筛排序分，算 Spearman。

真值构造：档位序数（reject=0 / watch=1 / satellite=2）为主，同档内按 |deep_icir| 细分。
对比三套排序分：
  A 现状      = mean(rank|IC|, rank|ICIR|)
  B 现状+L2   = mean(rank|IC|, rank|ICIR|, rank ls_net_oos, rank(1/turnover))
  C 纯可交易  = ls_net_oos 单独
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = str(Path(__file__).resolve().parents[2])
sys.path.insert(0, str(Path(ROOT) / "src"))
from qlworks.mining import grammar as G
from qlworks.mining.lite_eval import LiteEval

N_INST = int(sys.argv[1]) if len(sys.argv) > 1 else 120
ROOT = str(Path(__file__).resolve().parents[2])
TRUTH = json.load(open(rf"{ROOT}\factor_data\mining\truth_collect.json", encoding="utf-8"))

# 档位与 |deep_icir|（来自账本 gate_json，已知的 17 条）
TIER_ICIR = {
    "52ecee132d7a0937": ("satellite", 5.70), "d9d1045c1b83f266": ("satellite", 5.70),
    "f9961419fcbc8bb7": ("reject", 0.80), "6dc2e2a84c70f2fe": ("watch", 3.50),
    "9ff65e982d847d14": ("watch", 3.30), "021dd3dba72f050a": ("watch", 3.60),
    "0cde32e311f7b8ab": ("watch", 3.20), "f35c8526ea08c838": ("watch", 3.53),
    "dccf18e94ceafaaa": ("watch", 3.40), "f0c85b85d1601e09": ("watch", 3.10),
    "b9aaece9a2a8718a": ("watch", 3.90), "71a5e938e7260cd9": ("watch", 2.24),
    "00eb4bf3a7213b1c": ("watch", 2.71), "beab8f978f118b6d": ("watch", 3.19),
    "2858500e71077f6a": ("watch", 5.26), "db818198e471e69a": ("reject", 0.04),
    "a9f3cc9853b9b089": ("watch", 2.92),
}

items = []
for k, v in TRUTH.items():
    fp = k[3:] if k.startswith("fp:") else None
    if not fp or fp not in TIER_ICIR or not v.get("expr"):
        continue
    tier, dicir = TIER_ICIR[fp]
    items.append({"fp": fp, "expr": v["expr"], "tier": tier, "deep_icir": dicir})
print(f"可用样本 {len(items)} 条")

lite = LiteEval(n_instruments=N_INST, start="2010-01-01", end="2022-12-31")
lite.prepare()
print(f"样本 {N_INST} 只，面板就绪")

wides, ok = {}, []
for it in items:
    try:
        wides[it["fp"]] = G.evaluate(G.parse(it["expr"]), lite.panel)
        ok.append(it)
    except Exception as exc:
        print(f"  [跳过] {it['fp']} {exc}")
m, _ = lite.metrics_from_wide(wides, progress=True)
m["expr"] = [it["expr"] for it in ok]
m["tier"] = [it["tier"] for it in ok]
m["deep_icir"] = [it["deep_icir"] for it in ok]
tord = {"reject": 0, "watch": 1, "satellite": 2}
m["truth"] = [tord[t] * 100 + abs(d) for t, d in zip(m["tier"], m["deep_icir"])]

print("\n=== 明细 ===")
show = ["ic", "icir_nw", "ls_net_annual", "ls_net_oos", "turnover", "size_r2", "tier"]
print(m.sort_values("truth")[show].round(4).to_string())

def rk(s):
    return pd.Series(np.abs(s)).rank(pct=True)

a = (rk(m["ic"]) + rk(m["icir_nw"])) / 2
b = (rk(m["ic"]) + rk(m["icir_nw"]) + m["ls_net_oos"].rank(pct=True)
     + (-m["turnover"]).rank(pct=True)) / 4
b2 = (rk(m["ic"]) + rk(m["icir_nw"]) + m["ls_net_oos"].rank(pct=True)) / 3
b3 = (2 * rk(m["ic"]) + 2 * rk(m["icir_nw"]) + m["ls_net_oos"].rank(pct=True)) / 5
c = m["ls_net_oos"]
d_ = m["ls_net_annual"]

print("\n=== Spearman（vs 深评真值，全部 17 条）===")
combos = [("A 现状 |IC|/|ICIR|", a), ("B 现状+L2(含换手)", b),
          ("B' |IC|/|ICIR|/净OOS 等权", b2), ("B'' 同上但 IC/ICIR 双权", b3),
          ("C 纯 ls_net_oos", c), ("D ls_net_annual", d_),
          ("E 市值R²(反向)", -m["size_r2"])]
for nm, s in combos:
    v = s.fillna(s.min() - 1)
    rho, p = spearmanr(v, m["truth"])
    print(f"  {nm:26s} rho={rho:+.3f}  p={p:.4f}")

# 子集检验：只留 watch+satellite（排除 2 条 reject，看同档内判别力）
sub = m[m["tier"] != "reject"]
print(f"\n=== 子集 Spearman（仅 {len(sub)} 条 watch/satellite，检验档内细分辨别）===")
for nm, s in combos:
    s2 = s.loc[sub.index]
    v = s2.fillna(s2.min() - 1)
    rho, p = spearmanr(v, sub["truth"])
    print(f"  {nm:26s} rho={rho:+.3f}  p={p:.4f}")

m.round(6).to_csv(rf"{ROOT}\factor_data\mining\l2_validation.csv", encoding="utf-8-sig")
print(f"\n明细已写 {ROOT}\\factor_data\\mining\\l2_validation.csv")