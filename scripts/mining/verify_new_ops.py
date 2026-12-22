"""verify_new_ops.py — P0 算子本地求值与 qlib 的对齐验证。

[为什么必须验]
    快筛走本地 numpy 求值，深评走 qlib 表达式。两者口径不一致时，快筛通过的因子
    在深评里会得到另一个 IC，导致"快筛-深评秩相关"崩塌，且错因极难定位。

[口径]
    EMA: qlib 用 ewm(span=w, min_periods=1).mean()，adjust 取 pandas 默认 True
    IdxMax/IdxMin: 窗口内极值的位置（位置从 1 起：1=窗口最早那天）；min_periods=1
    Delta: x - x.shift(N)
    WMA: 权重 1..len(x) 归一化后取 np.nanmean(w*x)
    Med: rolling median，min_periods=1
    Resi/Rsquare: 对齐 qlib rolling_resi/rolling_rsquare；Rsquare 在滚动标准差≈0 时置 NaN

[用法]
    python scripts/mining/verify_new_ops.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np                                 # noqa: E402
import pandas as pd                                # noqa: E402

import qlib                                        # noqa: E402
from qlib.constant import REG_CN                   # noqa: E402

qlib.init(provider_uri=str(ROOT / "qlib_data"), region=REG_CN, logging_level="ERROR")
from qlib.data import D                            # noqa: E402

from qlworks.mining import grammar as G            # noqa: E402

INSTR = ["000001.sz", "600000.sh", "600519.sh", "000651.sz"]
# 拉取起点提前一年、只比较 CMP_START 之后：qlib 的 Rolling 会额外加载前置窗口数据预热，
# 若两边都从同一首日开始算，区间前 N 天必然不一致（不是实现错误，是预热差异）。
FETCH_START, CMP_START, END = "2022-01-01", "2023-01-01", "2023-12-31"
CASES = [
    "EMA($close, 20)", "IdxMax($close, 20)", "IdxMin($close, 20)",
    "EMA($volume, 60)", "IdxMax($high, 60)",
    "Delta($close, 5)", "Delta($volume, 20)",
    "WMA($close, 20)", "WMA($volume, 60)",
    "Med($close, 20)", "Med($volume, 20)",
    "Resi($close, 20)", "Rsquare($close, 20)",
    "Power($close, 2)", "Power($volume, 2)",
    "Greater($close, Mean($close, 20))",
    "Less($close, Mean($close, 20))",
]


def _panel() -> dict:
    """从 qlib 拉原始字段，转成 grammar 需要的宽表字典。"""
    fields = ["$close", "$high", "$low", "$open", "$volume"]
    raw = D.features(INSTR, fields, FETCH_START, END)
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = [c[0] for c in raw.columns]
    panel = {}
    for f in fields:
        panel[f] = raw[f].unstack("instrument").sort_index()
    return panel


def main() -> int:
    panel = _panel()
    ok = True
    for expr in CASES:
        node = G.parse(expr)
        local = G.evaluate(node, panel)
        ref = D.features(INSTR, [expr], FETCH_START, END)
        if isinstance(ref.columns, pd.MultiIndex):
            ref.columns = [c[0] for c in ref.columns]
        ref_wide = ref[expr].unstack("instrument").sort_index()
        # 只比 CMP_START 之后：此前是预热区，不构成口径差异
        local = local[local.index >= pd.Timestamp(CMP_START)]
        ref_wide = ref_wide[ref_wide.index >= pd.Timestamp(CMP_START)]
        common_idx = local.index.intersection(ref_wide.index)
        common_col = local.columns.intersection(ref_wide.columns)
        a = local.loc[common_idx, common_col].to_numpy(float)
        b = ref_wide.loc[common_idx, common_col].to_numpy(float)
        both = np.isfinite(a) & np.isfinite(b)
        if both.sum() == 0:
            print(f"[FAIL] {expr:<34} 无重叠有效样本")
            ok = False
            continue
        diff = np.abs(a[both] - b[both])
        max_diff = float(diff.max())
        mean_diff = float(diff.mean())
        # 判据用相对误差：EMA 是无限记忆算子，预热再长也有 1e-5 量级残留，
        # 绝对差随量级（价格 vs 成交量）变化，不能用一个绝对阈值衡量。
        scale = float(np.nanmedian(np.abs(b[both]))) or 1.0
        rel = max_diff / scale
        n_only_local = int((np.isfinite(a) & ~np.isfinite(b)).sum())
        n_only_ref = int((~np.isfinite(a) & np.isfinite(b)).sum())
        flag = "OK  " if rel < 1e-4 else ("WARN" if rel < 1e-2 else "FAIL")
        if rel >= 1e-2:
            ok = False
        print(f"[{flag}] {expr:<34} 重叠={int(both.sum()):<6} 最大差={max_diff:.2e} "
              f"相对误差={rel:.2e} 仅本地有={n_only_local} 仅qlib有={n_only_ref}")
    print("\n结论:", "全部对齐" if ok else "存在口径差异，需修正本地实现")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
