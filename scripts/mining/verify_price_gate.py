"""P0-4 定点验证：价格暴露门在"能通过语法门"的因子上是否真的拦得住。

语法门（P0-3）已拦掉 `比率/价格` 这类源头，所以挖掘批次里"价格伪装"计数为 0；
本脚本用能通过语法门的表达式，单独验证第二道防线（price_r2 + resid_keep）的判别力。
判定条件与 mine_factors.py 完全一致。
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from qlworks.mining import grammar as G
from qlworks.mining.lite_eval import LiteEval

MAX_PRICE_R2 = 0.30
MIN_RESID_KEEP = 0.5

lite = LiteEval(n_instruments=800, start="2010-01-01", end="2022-12-31")
lite.prepare()

cases = {
    # 通过语法门、但价格暴露（值钱的是价格水平，不是表达式想表达的波动/相关）
    "Std($close, 20)": "价格波动（绝对值随股价放大）",
    "Corr($close, $volume, 60)": "量价相关（受价格水平影响）",
    "Mean($close, 20)": "价格均值（纯价格水平）",
    # 通过语法门、且干净
    "Std(Log($amount), 5)": "成交额波动",
    "Rank($total_mv, 20)": "市值排名",
    "($amount / $volume)": "均价（VWAP）",
    "($total_mv / $amount)": "换手率",
    "Mean($roe, 20)": "ROE 水平",
    "$grossprofit_margin": "毛利率水平",
    "Std(($close / Ref($close, 5)), 20)": "价格比率波动",
}

wides, keep = {}, []
for e in cases:
    node = G.parse(e)
    if G.validate(node):
        print(f"  跳过（语法门已拒）: {e}")
        continue
    wides[e] = G.evaluate(node, lite.panel)
    keep.append(e)

m, _weekly = lite.metrics_from_wide(wides)
print("\n" + "=" * 96)
print(f"{'表达式':38s} {'IC':>8s} {'price_r2':>9s} {'resid_keep':>11s} {'判定':>6s}")
print("=" * 96)
verdicts = {}
for e in keep:
    r = m.loc[e]
    ic = r.get("ic")
    pr2 = r.get("price_r2")
    rk = r.get("resid_keep")
    hit = False
    if pd.notna(pr2) and pr2 > MAX_PRICE_R2:
        hit = True
    if pd.notna(rk) and (0 < rk < MIN_RESID_KEEP or rk <= 0):
        hit = True
    verdicts[e] = "拦截" if hit else "放行"
    print(f"{e:38s} {ic:>+8.4f} {pr2:>9.3f} {rk:>11.3f} {verdicts[e]:>6s}")

print("\n判定口径：price_r2 > %.2f 或 resid_keep 落在 (0, %.2f) ∪ (-inf, 0] → 拦截"
      % (MAX_PRICE_R2, MIN_RESID_KEEP))

# 注意：Mean($close,20) 等纯价格水平因子已被语法门/量纲体系部分拦下，
# 这里只检验价格门自身的判别力，不评价是否该进池。