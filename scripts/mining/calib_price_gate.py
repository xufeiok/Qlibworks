"""P0-4 标定：用已知因子验证价格暴露指标，并定门槛。

对照组：
  价格伪装  ($grossprofit_margin / $low)   —— 已证 91% ICIR 来自价格
  干净因子  Std(Log($amount), 5) / Rank($total_mv, 20) / ($amount/$volume) 等
指标：price_r2、resid_keep、resid_icir
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from qlworks.mining import grammar as G
from qlworks.mining.lite_eval import LiteEval

t0 = time.time()
lite = LiteEval(n_instruments=800, start="2010-01-01", end="2022-12-31")
lite.prepare()
print(f"面板就绪 {time.time() - t0:.1f}s")

cases = {
    # —— 价格伪装对照组 ——
    "伪装_毛利率除股价": "($grossprofit_margin / $low)",
    "伪装_负债率乘收盘": "($debt_to_assets * $close)",
    "伪装_1除价格": "(1 / $close)",
    # —— 干净对照 ——
    "干净_成交额波动": "Std(Log($amount), 5)",
    "干净_市值排名": "Rank($total_mv, 20)",
    "干净_均价": "($amount / $volume)",
    "干净_换手": "($total_mv / $amount)",
    "干净_量价相关": "Corr($close, $volume, 20)",
    "干净_20日反转": "($close / Ref($close, 20) - 1)",
    "干净_ROE水平": "Mean($roe, 20)",
    "干净_毛利率水平": "$grossprofit_margin",
    "干净_波动率": "Std($close, 20)",
}

wides = {k: G.evaluate(G.parse(v), lite.panel) for k, v in cases.items()}
t1 = time.time()
expo = lite._exposure_metrics_wide(wides)
dt = time.time() - t1
print(f"暴露指标 {len(cases)} 条耗时 {dt:.2f}s（{dt / len(cases) * 1000:.0f}ms/条）\n")

pd.set_option("display.width", 160, "display.max_columns", 20)
show = expo[["px_corr", "price_r2", "resid_keep", "resid_ic", "resid_icir"]].copy()
show = show.round(4)
show.insert(0, "表达式", [cases[i] for i in show.index])
print(show.to_string())

print("\n=== 阈值建议 ===")
mask = show.index.str.startswith("伪装")
clean = show.index.str.startswith("干净")
print(f"伪装组 price_r2  : {sorted(show.loc[mask, 'price_r2'].round(3).tolist())}")
print(f"干净组 price_r2  : {sorted(show.loc[clean, 'price_r2'].round(3).tolist())}")
print(f"伪装组 |resid_keep|: {sorted(show.loc[mask, 'resid_keep'].abs().round(3).tolist())}")
print(f"干净组 |resid_keep|: {sorted(show.loc[clean, 'resid_keep'].abs().round(3).tolist())}")