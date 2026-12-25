"""第三批算子（Eq/Quantile + P0/P1 缺口）回归测试。

覆盖五件事：
① 注册表：70 个算子全部 supported，无"登记但未实现"；
② 逐算子求值语义：与独立 pandas/numpy 参照实现逐点对拍（含缺失样本）；
③ 数值参数与结构校验门（Quantile 分位点、Hump 阈值、CSWinsorize 倍数、
   SumIf/Sequence 布尔前置、Eq 的两档离散门）；
④ 量纲推导与后端路由（哪种算子能编译到 Qlib / DuckDB 明确拒绝）；
⑤ 回看窗口推断（SumIf 窗口在第三位、Sequence/Hump/TsBackfill 无越界）。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from qlworks.mining import expression_adapters as EA  # noqa: E402
from qlworks.mining import grammar as G  # noqa: E402
from qlworks.mining import operator_spec as OS  # noqa: E402
from qlworks.mining.generator import Generator  # noqa: E402


BATCH3 = (
    "Product", "Mad", "ZScore", "TsScale", "AvgDiff", "SumIf", "Sequence",
    "TsBackfill", "Hump", "CSScale", "CSGroupZScore", "CSMedian",
    "CSGroupBackfill", "CSWinsorize", "Quantile", "Eq",
)


def _panel(rows: int = 40, cols: int = 12, seed: int = 5) -> dict[str, pd.DataFrame]:
    """构造宽表面板：价格、成交量、四组行业；价格每列随机 8% 缺失。"""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2023-01-02", periods=rows)
    names = [f"S{i:02d}" for i in range(cols)]
    close = pd.DataFrame(
        10.0 + np.cumsum(rng.normal(0, 0.4, (rows, cols)), axis=0),
        index=idx, columns=names)
    close = close.mask(rng.random((rows, cols)) < 0.08)
    vol = pd.DataFrame(np.abs(rng.normal(1e6, 2e5, (rows, cols))), index=idx, columns=names)
    grp = pd.DataFrame(np.tile((np.arange(cols) % 4 + 1).astype(float), (rows, 1)),
                       index=idx, columns=names)
    return {"$close": close, "$volume": vol, "$sw_l1": grp}


PANEL = _panel()
CLOSE = PANEL["$close"]


def _assert_close(name: str, got: pd.DataFrame, want, atol: float = 1e-9) -> None:
    """逐点对拍：NaN 位置必须完全一致，其余按绝对误差。"""
    a = np.asarray(got, dtype=float)
    b = np.asarray(want, dtype=float)
    assert a.shape == b.shape, f"{name}: 形状不一致 {a.shape} != {b.shape}"
    assert np.array_equal(np.isnan(a), np.isnan(b)), f"{name}: NaN 位置不一致"
    both = ~np.isnan(a)
    if both.any():
        assert np.max(np.abs(a[both] - b[both])) <= atol, f"{name}: 数值超出容差"


# ─────────────────────── 1. 注册表 ───────────────────────


def test_batch3_all_ops_supported_and_registered():
    """第三批算子全部登记且 supported=True；全库不再有未实现算子。"""
    for op in BATCH3:
        spec = OS.get_operator_spec(op)
        assert spec is not None, f"{op} 未登记"
        assert spec.supported, f"{op} 仍标记为未实现"
    assert G.UNSUPPORTED_OPS == ()
    # 2026-12-25：新增研究态 CSSizeNeutral（独立规模中性），算子总数 70 → 71
    assert len(list(OS.list_operator_specs())) == 71


def test_batch3_generator_pool_membership_is_intentional():
    """只有带来新横截面排序信息的算子进采样池，预处理类一律不进。"""
    in_pool = {"Product", "Mad", "TsScale", "Quantile", "CSScale", "CSGroupZScore", "CSMedian"}
    not_in_pool = {"ZScore", "AvgDiff", "SumIf", "Sequence", "TsBackfill", "Hump",
                   "CSGroupBackfill", "CSWinsorize", "Eq"}
    for op in in_pool:
        assert OS.get_operator_spec(op).generator_group, f"{op} 应进采样池"
    for op in not_in_pool:
        assert OS.get_operator_spec(op).generator_group is None, f"{op} 不应进采样池"


# ─────────────────────── 2. 逐算子求值语义 ───────────────────────


def test_product_matches_naive_window_product():
    """Product 必须等于窗口内非缺失值的连乘（含 0 参与、符号奇偶）。"""
    arr = CLOSE.to_numpy(dtype=float)
    want = np.full(arr.shape, np.nan)
    for t in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            v = arr[max(0, t - 4):t + 1, j]
            v = v[np.isfinite(v)]
            if v.size:
                want[t, j] = 0.0 if np.any(v == 0) else float(np.prod(v))
    got = G.evaluate(G.parse("Product($close, 5)"), PANEL)
    # 连乘走 log/exp 前缀和，绝对误差按量级放宽（相对误差 ~1e-15）
    _assert_close("Product", got, want, atol=1e-6)


def test_product_sign_and_zero_semantics():
    """负号按奇偶决定符号；窗口内出现 0 则结果 0（不做平滑替代）。"""
    idx = pd.date_range("2022-01-03", periods=3, freq="B")
    panel = {"$x": pd.DataFrame({"A": [-2.0, 3.0, 4.0], "B": [1.0, 0.0, 5.0]}, index=idx)}
    out = G.evaluate(G.parse("Product($x, 3)"), panel)
    assert out["A"].iloc[-1] == pytest.approx(-24.0)
    assert out["B"].iloc[-1] == pytest.approx(0.0)


def test_mad_matches_qlib_mean_absolute_deviation():
    """Mad 是"每个窗口用该窗口自身均值"的平均绝对偏差，不是中位数 MAD。"""
    arr = CLOSE.to_numpy(dtype=float)
    want = np.full(arr.shape, np.nan)
    for t in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            v = arr[max(0, t - 4):t + 1, j]
            v = v[np.isfinite(v)]
            want[t, j] = float(np.mean(np.abs(v - v.mean()))) if v.size else np.nan
    _assert_close("Mad", G.evaluate(G.parse("Mad($close, 5)"), PANEL), want)


def test_quantile_matches_pandas_rolling_quantile():
    """Quantile 与 qlib 同口径：rolling(w, min_periods=1).quantile(q)。"""
    want = CLOSE.rolling(5, min_periods=1).quantile(0.3)
    got = G.evaluate(G.parse("Quantile($close, 5, 0.3)"), PANEL)
    _assert_close("Quantile", got, want)


def test_zscore_and_tsscale_normalisation():
    """ZScore=(x-Mean)/Std(ddof=1)；TsScale=(x-Min)/(Max-Min)，退化时 NaN。"""
    roll = CLOSE.rolling(5, min_periods=1)
    std = roll.std(ddof=1)
    want_z = (CLOSE - roll.mean()) / std.where(std > 0)
    _assert_close("ZScore", G.evaluate(G.parse("ZScore($close, 5)"), PANEL), want_z)

    span = (roll.max() - roll.min()).where(roll.max() > roll.min())
    want_s = (CLOSE - roll.min()) / span
    _assert_close("TsScale", G.evaluate(G.parse("TsScale($close, 5)"), PANEL), want_s)


def test_avgdiff_is_close_minus_rolling_mean():
    """AvgDiff(x, w) = x - Mean(x, w)。"""
    want = CLOSE - CLOSE.rolling(5, min_periods=1).mean()
    _assert_close("AvgDiff", G.evaluate(G.parse("AvgDiff($close, 5)"), PANEL), want)


def test_csscale_and_csmedian():
    """CSScale = x/Σ|x|（分母 0 → NaN）；CSMedian = x - 截面中位数。"""
    den = CLOSE.abs().sum(axis=1)
    _assert_close("CSScale", G.evaluate(G.parse("CSScale($close)"), PANEL),
                  CLOSE.div(den.where(den > 0), axis=0))

    cnt = CLOSE.notna().sum(axis=1)
    want = CLOSE.sub(CLOSE.median(axis=1), axis=0).mask(cnt < 2)
    _assert_close("CSMedian", G.evaluate(G.parse("CSMedian($close)"), PANEL), want)


def test_cswinsorize_clips_to_median_plus_minus_n_mad():
    """缩尾：median ± n·1.4826·MAD；MAD=0 时不截断。"""
    cnt = CLOSE.notna().sum(axis=1)
    med = CLOSE.median(axis=1)
    mad = CLOSE.sub(med, axis=0).abs().median(axis=1) * 1.4826
    want = CLOSE.clip(lower=med - 3 * mad, upper=med + 3 * mad, axis=0).mask(cnt < 2)
    _assert_close("CSWinsorize", G.evaluate(G.parse("CSWinsorize($close, 3)"), PANEL), want)


def test_cs_group_zscore_and_backfill():
    """CSGroupZScore=组内 zscore(ddof=1)；CSGroupBackfill 只补 NaN 不动已有值。"""
    grp = PANEL["$sw_l1"]
    want_z = pd.DataFrame(np.nan, index=CLOSE.index, columns=CLOSE.columns)
    want_fill = CLOSE.copy()
    for code in sorted(pd.unique(grp.to_numpy(dtype=float).ravel())):
        mask = grp.eq(code)
        blk = CLOSE.where(mask)
        gstd = blk.std(axis=1, ddof=1)
        v = (blk.sub(blk.mean(axis=1), axis=0).div(gstd.where(gstd > 0), axis=0)
             .mask(blk.notna().sum(axis=1) < 2))
        want_z = want_z.mask(mask, v)
        fill = pd.DataFrame(np.repeat(blk.median(axis=1).to_numpy()[:, None],
                                      CLOSE.shape[1], axis=1),
                            index=CLOSE.index, columns=CLOSE.columns)
        want_fill = want_fill.mask(mask & want_fill.isna(), fill)
    _assert_close("CSGroupZScore", G.evaluate(G.parse("CSGroupZScore($close, $sw_l1)"), PANEL), want_z)
    _assert_close("CSGroupBackfill", G.evaluate(G.parse("CSGroupBackfill($close, $sw_l1)"), PANEL),
                  want_fill)


def test_sumif_sums_only_when_condition_holds():
    """SumIf(cond, x, w)：条件不成立处不计入，缺失条件视为不成立。"""
    cond = G.evaluate(G.parse("Gt($close, Mean($close, 5))"), PANEL)
    want = PANEL["$volume"].where(cond.fillna(0) != 0).rolling(5, min_periods=1).sum()
    _assert_close("SumIf", G.evaluate(G.parse("SumIf(Gt($close, Mean($close, 5)), $volume, 5)"), PANEL),
                  want)


def test_sequence_counts_consecutive_true_days_capped():
    """Sequence：连续成立天数，超过窗口上限被截断，断档归零。"""
    cond = G.evaluate(G.parse("Gt($close, Mean($close, 5))"), PANEL)
    flag = (cond.fillna(0).to_numpy() != 0)
    rows = []
    run = np.zeros(flag.shape[1])
    for t in range(flag.shape[0]):
        run = np.where(flag[t], run + 1, 0)
        rows.append(np.minimum(run, 5))
    want = np.vstack(rows)
    got = G.evaluate(G.parse("Sequence(Gt($close, Mean($close, 5)), 5)"), PANEL)
    _assert_close("Sequence", got, want)
    assert np.nanmax(np.asarray(got, dtype=float)) <= 5.0


def test_hump_smooths_relative_change():
    """Hump：变化幅度 < th·|上一保留值| 时沿用上一保留值（WQ 口径，按保留值递推）。"""
    arr = CLOSE.to_numpy(dtype=float)
    want = np.full(arr.shape, np.nan)
    prev = np.full(arr.shape[1], np.nan)
    for t in range(arr.shape[0]):
        row = arr[t]
        valid = np.isfinite(row)
        has_prev = np.isfinite(prev)
        seed = valid & ~has_prev
        prev[seed] = row[seed]
        moved = valid & has_prev & (np.abs(row - prev) >= 0.1 * np.abs(prev))
        prev[moved] = row[moved]
        want[t] = np.where(np.isfinite(prev), prev, np.nan)
    _assert_close("Hump", G.evaluate(G.parse("Hump($close, 0.1)"), PANEL), want)


def test_tsbackfill_fills_only_within_window():
    """TsBackfill：只用最近 w 天内有效值回填，更早的空洞保持 NaN。"""
    want = CLOSE.ffill(limit=5)
    _assert_close("TsBackfill", G.evaluate(G.parse("TsBackfill($close, 5)"), PANEL), want)


def test_eq_returns_indicator_with_nan_as_false():
    """Eq：两侧均有限且相等 → 1，否则 0（缺失视为不成立）。"""
    a = G.evaluate(G.parse("Mean($close, 5)"), PANEL).to_numpy(dtype=float)
    b = G.evaluate(G.parse("Mean($close, 10)"), PANEL).to_numpy(dtype=float)
    want = ((a == b) & np.isfinite(a) & np.isfinite(b)).astype(float)
    got = G.evaluate(G.parse("Eq(Mean($close, 5), Mean($close, 10))"), PANEL)
    _assert_close("Eq", got, want, atol=0.0)
    assert set(np.unique(np.asarray(got, dtype=float))) <= {0.0, 1.0}


# ─────────────────────── 3. 校验门 ───────────────────────


def test_quantile_q_must_be_inside_open_interval():
    """分位点端点退化为 Min/Max，必须拒绝。"""
    assert G.validate(G.parse("Quantile($close, 5, 0.5)")) == []
    for bad in ("0", "1", "1.5"):
        assert G.validate(G.parse(f"Quantile($close, 5, {bad})"))


def test_hump_and_cswinsorize_param_gates():
    """Hump 阈值 ∈ (0,1]；CSWinsorize 倍数 ∈ [1,10]。"""
    assert G.validate(G.parse("Hump($close, 0.2)")) == []
    for bad in ("0", "2"):
        assert G.validate(G.parse(f"Hump($close, {bad})"))
    assert G.validate(G.parse("CSWinsorize($close, 2)")) == []
    for bad in ("0", "12"):
        assert G.validate(G.parse(f"CSWinsorize($close, {bad})"))


def test_sumif_and_sequence_require_boolean_head():
    """条件参数的第一个参数必须是比较/逻辑算子，否则退化为 Sum/常数。"""
    assert G.validate(G.parse("SumIf(Gt($close, Mean($close, 5)), $volume, 5)")) == []
    assert G.validate(G.parse("Sequence(Gt($close, Mean($close, 5)), 5)")) == []
    assert G.validate(G.parse("SumIf($volume, $close, 5)"))
    assert G.validate(G.parse("Sequence($close, 5)"))


def test_eq_alone_is_rejected_by_discreteness_gate_but_long_accum_passes():
    """Eq 只有两档，单独使用被拦；套长窗累加后放行（与既有比较算子口径一致）。"""
    errs = G.validate(G.parse("Eq($close, $open)"))
    assert any("0/1 两档" in e for e in errs)
    assert G.validate(G.parse("Sum(Eq($close, $open), 60)")) == []


# ─────────────────────── 4. 量纲与后端路由 ───────────────────────


def test_batch3_dimensions():
    """量纲：归一化类为 ratio，计数类为 count，其余透传输入量纲。"""
    reg = G.load_registry()
    price = G.parse("$close")
    cases = {
        "Product($close, 5)": "ratio",
        "ZScore($close, 5)": "ratio",
        "TsScale($close, 5)": "ratio",
        "CSScale($close)": "ratio",
        "CSGroupZScore($close, $sw_l1)": "ratio",
        "Sequence(Gt($close, Mean($close, 5)), 5)": "count",
        "Mad($close, 5)": G._dim_of(price, reg),
        "AvgDiff($close, 5)": G._dim_of(price, reg),
        "TsBackfill($close, 5)": G._dim_of(price, reg),
        "Hump($close, 0.1)": G._dim_of(price, reg),
        "CSMedian($close)": G._dim_of(price, reg),
    }
    for expr, dim in cases.items():
        assert G._dim_of(G.parse(expr), reg) == dim, expr
    # SumIf 的量纲由被加权序列（第二参数）决定，与布尔条件无关
    vol = G.parse("$volume")
    assert G._dim_of(G.parse("SumIf(Gt($close, Mean($close, 5)), $volume, 5)"), reg) == G._dim_of(vol, reg)


def test_batch3_backend_routing():
    """只有 Mad/Quantile 可编译到 Qlib；其余新算子 Qlib 与 DuckDB 都明确拒绝。"""
    qlib_ok = {"Mad": True, "Quantile": True}
    for op in BATCH3:
        spec = OS.get_operator_spec(op)
        expect_qlib = qlib_ok.get(op, False)
        assert spec.qlib_supported is expect_qlib, op
    # Mad/Quantile 的 qlib 文本渲染合法（qlib 内部有同名算子）
    assert G.to_qlib(G.parse("Mad($close, 5)")) == "Mad($close, 5)"
    assert G.to_qlib(G.parse("Quantile($close, 5, 0.3)")) == "Quantile($close, 5, 0.3)"
    # 其余算子即使渲染出文本，也必须被适配层拒绝，不能悄悄编译过去
    for expr in ("Product($close, 5)", "ZScore($close, 5)", "CSScale($close)",
                 "Hump($close, 0.1)", "Sequence(Gt($close, Mean($close, 5)), 5)"):
        with pytest.raises(EA.BackendUnsupportedError):
            EA.QlibAdapter().compile(G.parse(expr))


def test_batch3_duckdb_policy():
    """Mad/Quantile 交给 qlib 兜底，其余显式 reject，避免静默落到错误语义。"""
    for op in BATCH3:
        spec = OS.get_operator_spec(op)
        expect = "fallback_qlib" if op in ("Mad", "Quantile") else "reject"
        assert spec.duckdb_support == expect, op


def test_batch3_qlib_accepts_mad_and_quantile(tmp_path):
    """Mad/Quantile 的 qlib 文本形式能被 qlib 自身的算子类直接构造（无 qlib 环境跳过）。

    qlib 0.9.7 的表达式解析入口不在 ops.py 顶层导出，这里用"同名算子类 + 相同参数
    顺序"构造来验证语义契约：Mad(feature, N)、Quantile(feature, N, q)。
    """
    pytest.importorskip("qlib")
    from qlib.data.base import Feature
    from qlib.data.ops import Mad, Quantile

    # Feature 的名字不带前置 $（qlib 渲染时会自己补上）
    feat = Feature("close")
    assert str(Mad(feat, 5)) == "Mad($close,5)"
    assert str(Quantile(feat, 5, 0.3)) == "Quantile($close,5,0.3)"


# ─────────────────────── 5. 回看窗口推断 ───────────────────────


def test_sumif_lookback_window_is_third_argument():
    """SumIf 的窗口在第三位：回看 = max(子节点回看) + w - 1。

    子节点回看已含各自窗口（Mean(...,10) 的回看是 9），所以 SumIf 窗口 20 时
    总回看 = 9 + 19 = 28。
    """
    node = G.parse("SumIf(Gt($close, Mean($close, 5)), Mean($volume, 10), 20)")
    assert G.longest_back_rolling(node) == (10 - 1) + (20 - 1)


def test_sequence_hump_tsbackfill_lookback_no_overflow():
    """Sequence 截断到窗口；Hump/TsBackfill 的日级回看不超过窗口本身。"""
    seq = G.parse("Sequence(Gt($close, Mean($close, 5)), 5)")
    # 条件里 Mean(...,5) 回看 4，Sequence 窗口 5 再叠 4 天
    assert G.longest_back_rolling(seq) == (5 - 1) + (5 - 1)
    hump = G.parse("Hump($close, 0.1)")
    assert G.longest_back_rolling(hump) == 0
    assert G.longest_back_rolling(G.parse("TsBackfill($close, 5)")) == 5 - 1


def test_abs_and_sign_allow_signed_level_ops():
    """Abs/Sign 对"量纲是 price 但可负"的算子放行，对恒正字段仍拦截。"""
    assert G.validate(G.parse("Abs(Delta($close, 5))")) == []
    assert G.validate(G.parse("Sign(Delta($close, 5))")) == []
    assert G.validate(G.parse("Abs(CSDemean($close))")) == []
    for bad in ("Abs($close)", "Sign($close)", "Abs($volume)"):
        errs = G.validate(G.parse(bad))
        assert any("恒正量纲" in e for e in errs), bad


def test_group_stats_vectorisation_matches_loop_reference():
    """分组均值/标准差向量化实现必须与逐组循环参照逐点一致（含组码缺失）。"""
    grp = PANEL["$sw_l1"].mask(CLOSE.isna() & (CLOSE.shift(1).isna()))
    want = pd.DataFrame(np.nan, index=CLOSE.index, columns=CLOSE.columns)
    for code in sorted(pd.unique(grp.to_numpy(dtype=float).ravel())):
        if not np.isfinite(code):
            continue
        mask = grp.eq(code)
        blk = CLOSE.where(mask)
        vals = blk.sub(blk.mean(axis=1), axis=0).mask(blk.notna().sum(axis=1) < 2)
        want = want.mask(mask, vals)
    got = G.evaluate(G.parse("CSGroupDemean($close, $sw_l1)"), PANEL)
    want = want.reindex(index=got.index, columns=got.columns)
    _assert_close("CSGroupDemean", got, want)


def test_group_rank_vectorised_matches_loop_with_ties():
    """分组百分位排名向量化版必须与逐组 rank(pct=True) 逐点一致，含并列与单成员组。"""
    idx = pd.bdate_range("2023-01-02", periods=30)
    names = [f"S{i:02d}" for i in range(18)]
    rng = np.random.default_rng(9)
    # 制造并列：取值只有 0/1/2 三档
    x = pd.DataFrame(rng.integers(0, 3, (30, 18)).astype(float), index=idx, columns=names)
    x = x.mask(rng.random((30, 18)) < 0.1)
    grp = pd.DataFrame(np.tile((np.arange(18) % 6 + 1).astype(float), (30, 1)),
                       index=idx, columns=names)
    grp.iloc[:, -1] = 99.0  # 单成员组 → 应整列为 NaN

    want = pd.DataFrame(np.nan, index=x.index, columns=x.columns)
    for code in sorted(pd.unique(grp.to_numpy(dtype=float).ravel())):
        if not np.isfinite(code):
            continue
        mask = grp.eq(code)
        blk = x.where(mask)
        vals = blk.rank(axis=1, pct=True).mask(blk.notna().sum(axis=1) < 2, np.nan)
        want = want.mask(mask, vals)
    got = G.evaluate(G.parse("CSGroupRank($x, $sw_l1)"), {"$x": x, "$sw_l1": grp})
    _assert_close("CSGroupRank", got, want)
    # 单成员组整列 NaN（不是退化的恒 1）
    assert got[names[-1]].isna().all()


def test_estimate_universe_size_counts_cross_section():
    """开启截面时估算必须把截面族计入 total，关闭时与既有快照完全一致。

    2026-12-25 注册表补登 `$vwap`（数值字段 27 → 28），关闭截面的快照随之由
    208,683,189 调整为 224,428,204；截面族的计算关系不变。
    """
    off = Generator(fields=G.numeric_fields(), windows=G.DEFAULT_WINDOWS)
    on = Generator(fields=G.numeric_fields(), windows=G.DEFAULT_WINDOWS,
                   enable_cross_section=True)
    e_off, e_on = off.estimate_universe_size(), on.estimate_universe_size()
    assert e_off["cs"] == 0
    assert e_off["total"] == 224_428_204
    cs_ops = len(OS.generator_operators("cross_section"))
    assert e_on["cs"] == e_off["level1"] * cs_ops
    assert e_on["total"] == e_off["total"] + e_on["cs"]


def test_dimension_mismatch_still_rejected_for_new_ops():
    """新增算子不得绕过既有量纲校验：价格与成交量不能直接相加。"""
    errs = G.validate(G.parse("Product($close, 5) + $volume"))
    assert any("量纲" in e for e in errs)
