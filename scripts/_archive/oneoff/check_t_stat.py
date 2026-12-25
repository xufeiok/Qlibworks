"""确认年化 ICIR 与 t 值的严格换算关系（由 ic_analysis.calc_ic_stats 的定义直接推出）。

ic_stats 内：
    icir_nw = ic_mean / nw_std_series * sqrt(252)      # nw_std_series 为序列标准差
    t_nw    = ic_mean / nw_se                          # nw_se 为均值标准误
    nw_std_series = nw_se * sqrt(n)
两个式子联立可得：t_nw = icir_nw * sqrt(n/252)。
本脚本只数交易日，不做重计算。
"""
import numpy as np
from pathlib import Path

import qlib
from qlib.data import D

qlib.init(provider_uri=str(Path(__file__).resolve().parents[2] / "qlib_data"), region="cn")

cal = D.calendar(start_time="2020-01-01", end_time="2025-12-31", freq="day")
n = len(cal)
print(f"深评区间交易日数 n = {n}")

for name, icir_nw in [("M_1F34B8C3", 2.9592), ("M_D9D1045C", -5.7018)]:
    t = icir_nw * np.sqrt(n / 252)
    print(f"{name}: icir_nw={icir_nw:+.4f} → t_nw={t:+.2f}  "
          f"({'过' if abs(t) >= 3.27 else '未过'} Bonferroni 3.27)")

print("\n若把年化 ICIR 误当 t 值直接比 3.27，会把 t≈7 的强因子判成不合格——"
      "这正是修复 _MINING_T_CRIT 时必须先统一口径的原因。")