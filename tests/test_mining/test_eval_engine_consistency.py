"""P0–P2 引擎一致性回归：缓存/memo、to_series 快路径、极值位置口径、随机算子对拍。

[背景] P0 引入 parse lru_cache、子树缓存 memo、同轴快路径与 to_series 快路径，
      必须保证与原实现逐位一致；P1 补齐随机对拍，固化 IdxMax/IdxMin 的 qlib 真实口径
      （NaN 参与极值比较、预热区窗口为实际长度）。
"""

import numpy as np
import pandas as pd
import pytest

from qlworks.mining import grammar as G
from qlworks.mining.generator import Generator


# ───────────────────────────── 辅助 ─────────────────────────────

def _panel(seed: int = 0, t: int = 80, n: int = 3, nan_rate: float = 0.06):
    """构造含随机缺失的小面板（index=日期，columns=标的）。"""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2020-01-01", periods=t, freq="B")
    cols = [chr(65 + i) for i in range(n)]
    close = rng.normal(10.0, 2.0, size=(t, n))
    close[rng.random(close.shape) < nan_rate] = np.nan
    open_ = rng.normal(10.0, 2.0, size=(t, n))
    open_[rng.random(open_.shape) < nan_rate] = np.nan
    return {
        "$close": pd.DataFrame(close, index=idx, columns=cols),
        "$open": pd.DataFrame(open_, index=idx, columns=cols),
    }


def _legacy_to_series(wide: pd.DataFrame) -> pd.Series:
    """旧版 to_series 实现（stack + 全量排序），作为快路径的逐位对照。"""
    try:
        s = wide.stack(future_stack=True)
    except TypeError:  # 兼容旧版本
        s = wide.stack(dropna=False)
    s.index = s.index.set_names(["datetime", "instrument"])
    s = s.swaplevel().sort_index()
    return s.rename("value")


def _allclose_frame(a: pd.DataFrame, b: pd.DataFrame, atol: float = 1e-12) -> bool:
    return np.allclose(a.to_numpy(dtype=float), b.to_numpy(dtype=float),
                       rtol=0, atol=atol, equal_nan=True)


# ───────────────────────────── IdxMax / IdxMin 口径 ─────────────────────────────

@pytest.mark.parametrize("w", [2, 4, 7, 30])
def test_idx_extreme_matches_qlib_nan_and_warmup_rules(w: int):
    """与 qlib 的 rolling.apply(argmax+1, raw=True) 逐位一致（含 NaN、预热区、全缺失列）。"""
    panel = _panel(seed=w, t=50, n=3, nan_rate=0.10)
    df = panel["$close"]
    arr = df.to_numpy(dtype=float).copy()
    arr[5:10, 0] = np.nan     # 整段缺失
    arr[:, 2] = np.nan        # 整列缺失
    df = pd.DataFrame(arr, index=df.index, columns=df.columns)

    for op, fn in (("IdxMax", lambda x: x.argmax() + 1),
                   ("IdxMin", lambda x: x.argmin() + 1)):
        ours = G._rolling_idx_extreme(df, w, is_max=(op == "IdxMax"))
        ref = df.rolling(w, min_periods=1).apply(fn, raw=True)
        assert _allclose_frame(ours, ref), f"{op} w={w} 与 qlib 语义不一致"


def test_idx_extreme_documented_examples():
    """固化 qlib 语义：预热区位置相对实际窗口；窗口内存在 NaN → 首个 NaN 位置 +1。"""
    idx = pd.date_range("2020-01-01", periods=10, freq="B")
    vals = np.array([[1.0], [2.0], [3.0], [2.0], [5.0],
                     [4.0], [7.0], [6.0], [8.0], [9.0]])
    df = pd.DataFrame(vals, index=idx, columns=["A"])
    got = G._rolling_idx_extreme(df, 4, is_max=True)["A"].to_numpy(dtype=float)
    np.testing.assert_array_equal(got, [1, 2, 3, 3, 4, 3, 4, 3, 4, 4])

    vals2 = vals.copy()
    vals2[1, 0] = np.nan
    df2 = pd.DataFrame(vals2, index=idx, columns=["A"])
    got2 = G._rolling_idx_extreme(df2, 4, is_max=True)["A"].to_numpy(dtype=float)
    np.testing.assert_array_equal(got2, [1, 2, 2, 2, 1, 3, 4, 3, 4, 4])


# ───────────────────────────── to_series 快路径 ─────────────────────────────

def test_to_series_fastpath_equals_legacy():
    """单调 float64 宽表走快路径，与旧版 stack+sort 结果逐位一致（含 NaN）。"""
    idx = pd.date_range("2020-01-01", periods=40, freq="B")
    rng = np.random.default_rng(1)
    wide = pd.DataFrame(rng.normal(size=(40, 4)), index=idx,
                        columns=list("ABCD"), dtype="float64")
    wide.iloc[3, 1] = np.nan
    wide.iloc[7, :] = np.nan

    fast = G.to_series(wide)
    legacy = _legacy_to_series(wide)
    pd.testing.assert_series_equal(fast, legacy)


@pytest.mark.parametrize("variant", ["reversed_index", "unsorted_columns", "mixed_dtype"])
def test_to_series_fallback_equals_legacy(variant: str):
    """轴非单调/列乱序/非全 float64 时回退原实现，结果仍与旧实现一致。"""
    idx = pd.date_range("2020-01-01", periods=20, freq="B")
    rng = np.random.default_rng(2)
    wide = pd.DataFrame(rng.normal(size=(20, 3)), index=idx, columns=["C", "A", "B"])
    if variant == "reversed_index":
        wide = wide.iloc[::-1]
    elif variant == "unsorted_columns":
        wide = wide[["C", "A", "B"]]
    else:
        wide["A"] = wide["A"].round().astype("int64")

    fast = G.to_series(wide)
    legacy = _legacy_to_series(wide)
    pd.testing.assert_series_equal(fast, legacy)


# ───────────────────────────── 子树缓存 / memo ─────────────────────────────

def test_parse_lru_cache_returns_identical_immutable_node():
    """parse 结果被 lru_cache 复用；Node 只读可哈希，共享安全。"""
    expr = "Std(Mean($close, 10), 5) / Mean($open, 20)"
    a = G.parse(expr)
    b = G.parse(expr)
    assert a is b
    assert hash(a) == hash(G.parse(expr))
    assert G.to_qlib(a) == G.to_qlib(G.parse(expr))


def test_evaluate_memo_matches_plain_and_reuses_shared_subtrees():
    """带 memo 的求值与无 memo 逐位一致；共享子树命中缓存且只算一次。"""
    panel = _panel(seed=3)
    gen = Generator(fields=["$close", "$open"])
    nodes = gen.sample(12, seed=5)

    cache = G.SubtreeCache(max_bytes=64 * 1024 * 1024)
    for node in nodes:
        plain = G.evaluate(node, panel)
        with_memo = G.evaluate(node, panel, memo=cache)
        pd.testing.assert_frame_equal(plain, with_memo, obj=f"{G.to_qlib(node)}")
        again = G.evaluate(node, panel, memo=cache)
        pd.testing.assert_frame_equal(plain, again, obj=f"重复求值 {G.to_qlib(node)}")
    assert cache.hits > 0, "随机样本中重复子树未命中，memo 未生效"


def test_subtree_cache_lru_eviction_oversize_and_clear():
    """有界 LRU：超上限淘汰最久未用；单条超半上限不缓存；clear 清空。"""
    frame = pd.DataFrame(np.zeros((20, 10), dtype="float64"))
    nbytes = int(frame.memory_usage(deep=False).sum())
    cache = G.SubtreeCache(max_bytes=nbytes * 2 + 64)

    cache.put("a", frame.copy())
    cache.put("b", frame.copy())
    assert cache.get("a") is not None          # 命中并移到最近
    cache.put("c", frame.copy())               # 超限 → 淘汰最久未用的 b
    assert cache.get("b") is None
    assert cache.get("a") is not None and cache.get("c") is not None

    huge = pd.DataFrame(np.zeros((nbytes * 2, 2), dtype="float64"))
    before = cache.nbytes
    cache.put("huge", huge)                    # 单条超半上限 → 跳过
    assert cache.nbytes == before

    cache.clear()
    assert cache.nbytes == 0
    assert cache.get("a") is None               # 清空后必不命中

    disabled = G.SubtreeCache(max_bytes=0)
    disabled.put("x", frame.copy())
    assert disabled.nbytes == 0


# ───────────────────────────── 随机算子对拍 ─────────────────────────────

@pytest.mark.parametrize("seed", [11, 23])
@pytest.mark.parametrize("w", [3, 7, 12])
def test_ts_window_ops_randomized_match_pandas_reference(seed: int, w: int):
    """随机缺失面板上，窗口算子与 pandas 参考实现逐位一致（防止优化改口径）。"""
    panel = _panel(seed=seed, t=70, n=2, nan_rate=0.08)
    df = panel["$close"]
    refs = {
        "Mean": df.rolling(w, min_periods=1).mean(),
        "Sum": df.rolling(w, min_periods=1).sum(),
        "Std": df.rolling(w, min_periods=1).std(ddof=1),
        "Max": df.rolling(w, min_periods=1).max(),
        "Min": df.rolling(w, min_periods=1).min(),
        "EMA": df.ewm(span=w, adjust=True, min_periods=1).mean(),
        "Med": df.rolling(w, min_periods=1).median(),
        "Rank": df.rolling(w, min_periods=1).rank(pct=True),
        "Delta": df - df.shift(w),
    }
    for op, ref in refs.items():
        got = G.evaluate(G.parse(f"{op}($close, {w})"), panel)
        assert _allclose_frame(got, ref), f"{op} w={w} 与 pandas 参考不一致"


@pytest.mark.parametrize("seed", [4, 9])
@pytest.mark.parametrize("w", [3, 10])
def test_resi_rsquare_randomized_match_qlib_reference(seed: int, w: int):
    """Resi/Rsquare 在随机序列（含 NaN 与常数列）上与 qlib 实现一致。"""
    from qlib.data._libs.rolling import rolling_resi, rolling_rsquare

    rng = np.random.default_rng(seed)
    t = 60
    arr = rng.normal(10.0, 2.0, size=(t, 2))
    arr[rng.random(arr.shape) < 0.05] = np.nan
    arr[:, 1] = 5.0  # 常数列 → Rsquare 应为 NaN（std≈0）
    idx = pd.date_range("2020-01-01", periods=t, freq="B")
    df = pd.DataFrame(arr, index=idx, columns=["A", "B"])

    ours_resi = G._rolling_resi(df, w)
    ours_rsq = G._rolling_rsquare(df, w)
    for j in range(df.shape[1]):
        vals = df.iloc[:, j].to_numpy(dtype=float)
        exp_resi = rolling_resi(vals, w)
        exp_rsq = rolling_rsquare(vals, w)
        std = df.iloc[:, j].rolling(w, min_periods=1).std().to_numpy(dtype=float)
        exp_rsq = np.where(np.abs(std) <= 2e-5, np.nan, exp_rsq)
        np.testing.assert_allclose(
            ours_resi.iloc[:, j].to_numpy(dtype=float), exp_resi,
            rtol=1e-10, atol=1e-10, equal_nan=True)
        np.testing.assert_allclose(
            ours_rsq.iloc[:, j].to_numpy(dtype=float), exp_rsq,
            rtol=1e-10, atol=1e-10, equal_nan=True)


def test_binary_and_const_fastpaths_match_pandas_reference():
    """常量广播、同轴快路径与算术/逻辑算子语义与 pandas 逐元素参考一致。"""
    panel = _panel(seed=7, t=40, n=2, nan_rate=0.0)
    close, open_ = panel["$close"], panel["$open"]

    got = G.evaluate(G.parse("1 + $close"), panel)
    assert _allclose_frame(got, close + 1.0)
    got = G.evaluate(G.parse("$open / $close"), panel)
    assert _allclose_frame(got, open_ / close)
    got = G.evaluate(G.parse("If(Gt($close, $open), $close, $open)"), panel)
    ref = pd.DataFrame(
        np.where(close.to_numpy() > open_.to_numpy(), close.to_numpy(), open_.to_numpy()),
        index=close.index, columns=close.columns)
    assert _allclose_frame(got, ref)

    # 除零产生 inf：统一置 NaN，不向指标层泄漏 inf
    zero_panel = {k: v.copy() for k, v in panel.items()}
    zero_panel["$open"].iloc[0, 0] = 0.0
    div = G.evaluate(G.parse("$close / $open"), zero_panel)
    assert not np.isinf(div.to_numpy(dtype=float)).any()
