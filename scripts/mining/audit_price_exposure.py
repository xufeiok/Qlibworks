"""核实 M_1F34B8C3 的 Alpha 来源：是毛利率信号，还是"低价股"分母带来的暴露？

思路：逐日横截面回归剔除 log(收盘价) 与 log(流通市值) 后，看残差 IC 还剩多少。
如果残差 IC 塌到 0，说明这条入池因子本质是价格/市值伪装。
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from qlworks.mining import grammar as G
from qlworks.mining.lite_eval import LiteEval

lite = LiteEval(n_instruments=800, start="2010-01-01", end="2022-12-31")
lite.prepare()
lite._ensure_label_wide()
idx, cols = lite._label_wide.index, lite._label_wide.columns
Y = lite._label_wide.to_numpy(dtype="float64")

def wide(expr):
    return G.evaluate(G.parse(expr), lite.panel).reindex(index=idx, columns=cols).to_numpy("float64")

X_fac = wide("($grossprofit_margin / $low)")   # 入池的完整表达式
X_num = wide("$grossprofit_margin")            # 只留分子
cl = wide("$close")
cm = wide("$circ_mv")
with np.errstate(divide="ignore", invalid="ignore"):
    L_low = np.log(np.where(cl > 0, cl, np.nan))
    L_mv = np.log(np.where(cm > 0, cm, np.nan))

def resid(X, controls):
    """逐日横截面 OLS 残差（抽样日期以控制耗时，估计暴露比例足够）。"""
    out = np.full_like(X, np.nan)
    rows = list(range(X.shape[0]))[::7]     # 每 7 个交易日取一个，约 460 期
    for t in rows:
        y = X[t]
        m = np.isfinite(y)
        for c in controls:
            m &= np.isfinite(c[t])
        if m.sum() < 30:
            continue
        A = np.column_stack([np.ones(m.sum())] + [c[t][m] for c in controls])
        try:
            beta, *_ = np.linalg.lstsq(A, y[m], rcond=None)
        except np.linalg.LinAlgError:
            continue
        out[t, m] = y[m] - A @ beta
    return out

def ic(X):
    v = []
    step = 7 if np.isfinite(X[::7]).sum() > 0 else 1
    for t in range(0, X.shape[0]):
        a, b = X[t], Y[t]
        m = np.isfinite(a) & np.isfinite(b)
        if m.sum() < 30:
            continue
        r = spearmanr(a[m], b[m]).statistic
        if np.isfinite(r):
            v.append(r)
    v = np.array(v)
    if v.size < 20:
        return np.nan, np.nan, int(v.size)
    return float(v.mean()), float(v.mean() / v.std(ddof=1) * np.sqrt(len(v) / 5)), len(v)

print("检验对象：M_1F34B8C3 = ($grossprofit_margin / $low)\n")
print(f"{'口径':32s} {'IC':>9s} {'ICIR':>8s} {'期数':>6s} {'|IC| 保留':>10s}")
base = None
for nm, arr in [
    ("① 完整表达式（入池的这条）", X_fac),
    ("② 只留分子 $grossprofit_margin", X_num),
    ("③ 完整式剔除 log(价格)", resid(X_fac, [L_low])),
    ("④ 完整式剔除 log(市值)", resid(X_fac, [L_mv])),
    ("⑤ 完整式同时剔除 价格+市值", resid(X_fac, [L_low, L_mv])),
    ("⑥ 分子式同时剔除 价格+市值", resid(X_num, [L_low, L_mv])),
]:
    m, s, n = ic(arr)
    if base is None:
        base = abs(m)
    print(f"{nm:32s} {m:>+9.4f} {s:>+8.2f} {n:>6d} {abs(m)/base:>9.1%}")

# 因子与价格的横截面相关（判断是不是价格的单调变换）
c = lite._rowwise_corr(X_fac, L_low)
c = c[np.isfinite(c)]
print(f"\n完整式与 log(价格) 的日横截面相关中位数: {np.median(c):+.3f}")
c2 = lite._rowwise_corr(X_fac, L_mv)
c2 = c2[np.isfinite(c2)]
print(f"完整式与 log(市值) 的日横截面相关中位数: {np.median(c2):+.3f}")