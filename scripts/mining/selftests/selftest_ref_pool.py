"""selftest_ref_pool.py — P1-1 冗余对照池自检。

验证三件事：
1) 新向量化 reference_weekly_ic 与旧实现（per-name metrics_from_frame）逐值一致；
2) 对照池扩到 warehouse 全库（应为 444）；
3) max_corr_with_refs 向量化与旧逐列 corr 一致；
4) 5 日与 20 日两份对照池分别落到独立的缓存文件。

运行：$env:PYTHONPATH="src"; python scripts/mining/selftest_ref_pool.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from qlworks.mining.lite_eval import LiteEval  # noqa: E402
from scripts.mining.mine_factors import load_ref_names  # noqa: E402


def _old_corr(ic_weekly, weekly_index, ref):
    s = pd.Series(np.asarray(ic_weekly, dtype=float), index=weekly_index)
    best, best_name = float("nan"), ""
    for name in ref.columns:
        j = pd.concat([s, ref[name]], axis=1, join="inner").dropna()
        if len(j) < 30:
            continue
        c = float(j.iloc[:, 0].corr(j.iloc[:, 1]))
        if np.isfinite(c) and (not np.isfinite(best) or abs(c) > abs(best)):
            best, best_name = c, name
    return best, best_name


def main() -> None:
    names = load_ref_names()
    print(f"[1] load_ref_names = {len(names)} 个（warehouse 全库）")
    assert len(names) >= 400, "对照池未扩到全库"

    lite = LiteEval(n_instruments=800, seed=7)
    lite.prepare()
    sample = names[:3]
    ref = lite.reference_weekly_ic(sample)
    print(f"[2] 新实现 3 个因子列: {list(ref.columns)}")

    # 旧实现逐值对照
    wh = ROOT / "factor_data" / "warehouse"
    inst_set = set(lite.instruments)
    t0, t1 = pd.Timestamp(lite.start), pd.Timestamp(lite.end)
    max_diff = 0.0
    for n in sample:
        s = pd.read_parquet(wh / n / "data.parquet", columns=["value"])["value"]
        s.index = s.index.set_levels(
            [lv.str.lower() if lv.name == "instrument" else lv for lv in s.index.levels])
        mask = (s.index.get_level_values("instrument").isin(inst_set)
                & (s.index.get_level_values("datetime") >= t0)
                & (s.index.get_level_values("datetime") <= t1))
        s = s[mask]
        _, weekly = lite.metrics_from_frame(s.rename(n).to_frame())
        a = ref[n].dropna().to_numpy()
        b = weekly[n].dropna().to_numpy()
        assert len(a) == len(b), (n, len(a), len(b))
        d = float(np.nanmax(np.abs(a - b)))
        max_diff = max(max_diff, d)
        print(f"    {n}: n_weeks={len(a)} max|diff|={d:.3e}")
    assert max_diff < 1e-9, f"新旧周频 IC 不一致: {max_diff}"

    # max_corr 对照
    rng = np.random.default_rng(0)
    ic = rng.standard_normal(len(ref))
    ic[:5] = np.nan
    nb, nn = LiteEval.max_corr_with_refs(ic, ref.index, ref)
    ob, on = _old_corr(ic, ref.index, ref)
    print(f"[3] max_corr 新=({nb:.8f}, {nn}) 旧=({ob:.8f}, {on})")
    assert (np.isnan(nb) and np.isnan(ob)) or (abs(nb - ob) < 1e-12 and nn == on)

    # 全库构建耗时（含落盘缓存）
    t = time.time()
    ref_all = lite.reference_weekly_ic(names)
    print(f"[4] horizon=5 全库 {len(ref_all.columns)} 列，构建+缓存 {time.time() - t:.1f}s")

    lite.use_horizon(20)
    t = time.time()
    ref20 = lite.reference_weekly_ic(names)
    print(f"[5] horizon=20 全库 {len(ref20.columns)} 列，构建+缓存 {time.time() - t:.1f}s")
    assert not ref20.equals(ref_all), "5 日与 20 日对照池相同（horizon 分桶失效）"
    caches = sorted(lite.cache_dir.glob("ref_weekly_h*_800_*_s7*.parquet"))
    print(f"[6] 独立缓存文件: {[p.name for p in caches]}")
    assert any("_h5_" in p.name for p in caches) and any("_h20_" in p.name for p in caches)
    assert len(ref_all.columns) >= 400 and len(ref20.columns) >= 400, "全库对照池列数不足"
    print("PASS: ref pool 自检全部通过")


if __name__ == "__main__":
    main()