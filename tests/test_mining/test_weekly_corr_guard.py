"""周频 IC 索引长度不一致的护栏（2026-12-26）。

背景：
    快筛按批切分求值，某些批会丢掉没有信号的周，周频 IC 行数因此少于首片
    （实测候选 501 行、索引 512 行），`max_corr_with_refs` 会在建 Series 时抛
    `Length of values (501) does not match length of index (512)`，把整批挖掘打断
    （run_daily 里表现为 mine 阶段 rc=1）。

要求：
    1. 长度不一致必须返回 NaN（放弃冗余判定），不得抛异常、不得按位置硬拼；
    2. 长度一致时口径不变（|corr| 取最大，样本 <30 不参评）。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("qlworks.mining.lite_eval")
from qlworks.mining.lite_eval import LiteEval  # noqa: E402


def _ref_frame(n_rows: int, n_cols: int = 3) -> pd.DataFrame:
    rng = np.random.default_rng(11)
    idx = pd.date_range("2012-01-06", periods=n_rows, freq="W-FRI")
    return pd.DataFrame(rng.normal(size=(n_rows, n_cols)),
                        index=idx, columns=[f"REF{j}" for j in range(n_cols)])


def test_length_mismatch_returns_nan_not_raise():
    """索引长度不一致：返回 NaN，绝不抛异常。"""
    ref = _ref_frame(512)
    ic = np.random.default_rng(12).normal(size=501)
    corr, name = LiteEval.max_corr_with_refs(ic, ref.index, ref)
    assert np.isnan(corr)
    assert name == ""


def test_index_missing_returns_nan():
    """索引缺失同样返回 NaN，不静默按位置对齐。"""
    ref = _ref_frame(120)
    ic = np.random.default_rng(13).normal(size=120)
    corr, _ = LiteEval.max_corr_with_refs(ic, None, ref)
    assert np.isnan(corr)


def test_aligned_matches_columnwise_pearson():
    """长度一致时与逐列 Pearson 结果一致（含 |corr| 取最大与 n≥30 门）。"""
    ref = _ref_frame(120)
    ic = ref["REF1"].to_numpy() * 2.0 + 0.05
    corr, name = LiteEval.max_corr_with_refs(ic, ref.index, ref)
    expect = ref.corrwith(pd.Series(ic, index=ref.index)).abs()
    assert name == str(expect.idxmax())
    assert corr == pytest.approx(float(expect.max()), abs=1e-10)
    assert abs(corr) > 0.99


def test_short_overlap_is_not_judged():
    """成对重叠样本不足 30 个周时不参评（保持原口径）。"""
    ref = _ref_frame(120)
    ic = ref["REF0"].to_numpy().copy()
    ic[:] = np.nan
    ic[10:20] = 1.0  # 只剩 10 周有效
    corr, name = LiteEval.max_corr_with_refs(ic, ref.index, ref)
    assert np.isnan(corr)
    assert name == ""
