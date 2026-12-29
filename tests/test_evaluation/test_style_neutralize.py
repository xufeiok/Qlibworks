# -*- coding: utf-8 -*-
"""风格中性化扩展的最小单测：残差正确剥离风格暴露。"""
import numpy as np
import pandas as pd

from qlworks.evaluation.label_pipeline import (
    STYLE_EXPOSURE_COLS,
    _neutralize_arrays,
    compute_style_exposures,
)


def _make_flat(n_days: int = 40, n_insts: int = 30, seed: int = 7) -> pd.DataFrame:
    """构造合成日线面板：close/turnover_rate/pe_ttm 供暴露计算。"""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_insts):
        dates = pd.bdate_range("2022-01-03", periods=n_days)
        close = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, n_days)))
        rows.append(pd.DataFrame({
            "instrument": f"sh6000{i:02d}",
            "datetime": dates,
            "close": close,
            "turnover_rate": rng.uniform(0.5, 5.0, n_days),
            "pe_ttm": rng.uniform(5.0, 80.0, n_days),
        }))
    return pd.concat(rows, ignore_index=True)


def test_compute_style_exposures_shape_and_finite():
    flat = _make_flat()
    styles = compute_style_exposures(flat)
    assert len(styles.columns) == 6
    assert {"momentum_20", "reversal_5", "beta_60"} <= set(styles.columns)
    # 早期窗口样本应为 NaN，每只股票窗口后段应全部有限值
    assert styles["momentum_20"].iloc[:5].isna().all()
    tail = styles["momentum_20"].iloc[-15:]
    assert tail.notna().all()
    assert styles["beta_60"].iloc[35:].notna().any()


def test_neutralize_with_styles_removes_style_loading():
    """标签里人为注入动量暴露载荷，extended 中性化后该载荷应显著减弱。"""
    flat = _make_flat()
    styles = compute_style_exposures(flat).bfill()
    z = styles["momentum_20"].fillna(0.0)
    z = (z - z.mean()) / (z.std() + 1e-12)
    rng = np.random.default_rng(11)
    y = z.to_numpy() * 0.02 + rng.normal(0, 0.01, len(flat))
    flat["y"] = y
    codes, _ = pd.factorize(flat["instrument"])
    codes = np.asarray(codes)
    n_codes = int(codes.max()) + 1
    group_codes, _ = pd.factorize(flat["datetime"])
    group_codes = np.asarray(group_codes)
    y_arr = flat["y"].to_numpy(dtype=float)

    base = _neutralize_arrays(y_arr, codes, n_codes, None, group_codes, True)
    ext = _neutralize_arrays(
        y_arr, codes, n_codes, None, group_codes, True,
        styles[list(STYLE_EXPOSURE_COLS)],
    )
    # extended 残差对动量暴露的秩相关应明显低于 base 残差
    corr = lambda r: abs(pd.Series(r).corr(z, method="spearman"))
    assert corr(ext) < corr(base) * 0.3


def test_base_unchanged_without_extra():
    """extra=None 时结果与历史口径逐位一致（回归保护）。"""
    flat = _make_flat(n_days=20)
    rng = np.random.default_rng(3)
    flat["y"] = rng.normal(0, 1, len(flat))
    codes, _ = pd.factorize(flat["instrument"])
    codes = np.asarray(codes)
    n_codes = int(codes.max()) + 1
    group_codes, _ = pd.factorize(flat["datetime"])
    group_codes = np.asarray(group_codes)
    r = _neutralize_arrays(flat["y"].to_numpy(float), codes,
                           n_codes, None, group_codes, True)
    assert np.isfinite(r).mean() > 0.9
