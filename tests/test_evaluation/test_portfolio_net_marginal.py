"""可实施组合净边际准入门的反例测试。

全部使用确定性合成面板，不读取真实行情、生产候选池或外部凭据。
"""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

_SRC = Path(__file__).resolve().parents[2] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))


def _market_panel(
    dates: pd.DatetimeIndex,
    stocks: list[str],
    returns: np.ndarray,
    *,
    scores: dict[str, np.ndarray] | None = None,
) -> tuple[pd.DataFrame, pd.Series]:
    """构造带显式资格状态的合成面板与零基准收益。

    入参:
        dates/stocks: 交易日与股票代码。
        returns: 形状为 (日期数, 股票数) 的收益矩阵。
        scores: 可选的因子分数矩阵，按因子名映射。
    出参:
        ((datetime, instrument) MultiIndex 面板, 日期基准收益)。
    边界:
        面板显式提供 ST、上市天数和退市状态，不依赖真实 qlib_data 目录。
    """
    idx = pd.MultiIndex.from_product(
        [dates, stocks], names=["datetime", "instrument"]
    )
    panel = pd.DataFrame(index=idx)
    panel["ret"] = np.asarray(returns, dtype=float).reshape(-1)
    panel["industry"] = "X"
    panel["amount"] = 1e9
    panel["volume"] = 1e7
    panel["change_pct"] = 0.0
    panel["entry_gap"] = 0.0
    panel["is_st"] = False
    panel["listed_days"] = 500
    panel["delisted"] = False
    for name, values in (scores or {}).items():
        panel[name] = np.asarray(values, dtype=float).reshape(-1)
    benchmark = pd.Series(0.0, index=dates, dtype=float)
    return panel, benchmark


def _to_factor_series(
    dates: pd.DatetimeIndex,
    stocks: list[str],
    values: np.ndarray,
    name: str,
) -> pd.Series:
    """把 (日期, 股票) 矩阵转为 (instrument, datetime) 因子序列。"""
    idx = pd.MultiIndex.from_product(
        [stocks, dates], names=["instrument", "datetime"]
    )
    # 输入矩阵按 (日期, 股票) 展平，需按目标索引重排。
    matrix = pd.DataFrame(values, index=dates, columns=stocks).stack()
    matrix.index = matrix.index.set_names(["datetime", "instrument"])
    return matrix.swaplevel().reindex(idx).rename(name).astype(float)


def _context_from_panel(panel: pd.DataFrame) -> pd.DataFrame:
    """从合成面板提取组合评估上下文，保持 (datetime, instrument) 索引。"""
    return panel.drop(columns=["ret"], errors="ignore").copy()


def _static_marginal_fixture():
    """候选独立为正但加入池后组合净边际为负的确定性场景。"""
    n_stocks, n_dates = 20, 60
    dates = pd.bdate_range("2020-01-02", periods=n_dates)
    stocks = [f"S{i:02d}" for i in range(n_stocks)]
    stock_returns = np.linspace(0.005, -0.001, n_stocks)
    returns = np.tile(stock_returns, (n_dates, 1))
    pool_values = np.tile(np.arange(n_stocks, 0, -1, dtype=float), (n_dates, 1))
    candidate = np.empty(n_stocks, dtype=float)
    candidate[0], candidate[1] = 1.0, 2.0
    candidate[2:] = np.arange(n_stocks, 2, -1, dtype=float)
    candidate_values = np.tile(candidate, (n_dates, 1))
    panel, benchmark = _market_panel(dates, stocks, returns)
    pool = _to_factor_series(dates, stocks, pool_values, "F_POOL")
    cand = _to_factor_series(dates, stocks, candidate_values, "F_CAND")
    forward = _to_factor_series(dates, stocks, returns, "ret")
    return {
        "dates": dates,
        "stocks": stocks,
        "panel": panel,
        "benchmark": benchmark,
        "context": _context_from_panel(panel),
        "pool": pool,
        "candidate": cand,
        "forward": forward,
    }


def _subperiods(dates: pd.DatetimeIndex, blocks: int = 2):
    """把交易日均匀切为指定数量的日期区间，供子区间稳定性测试使用。"""
    out = []
    for i in range(blocks):
        left = i * len(dates) // blocks
        right = (i + 1) * len(dates) // blocks
        out.append((
            f"P{i + 1}",
            str(dates[left].date()),
            str(dates[right - 1].date()),
        ))
    return out


def test_portfolio_net_marginal_rejects_positive_standalone_negative_marginal():
    """候选独立净收益为正但 pool+candidate 净边际为负时必须拒绝。"""
    from qlworks.evaluation.ashare_portfolio import evaluate_portfolio_net_marginal

    data = _static_marginal_fixture()
    report = evaluate_portfolio_net_marginal(
        {"F_POOL": data["pool"]},
        data["candidate"],
        data["forward"],
        market_panel=data["context"],
        pool_directions={"F_POOL": 1},
        candidate_direction=1,
        horizon=1,
        top_k=2,
        max_position_weight=0.5,
        max_industry_weight=1.0,
        cost_bps_scenarios=(25.0,),
        sub_periods=_subperiods(data["dates"], 3),
        min_rebalance_periods=6,
        min_subperiod_periods=2,
    )

    assert report["candidate_standalone"]["metrics"]["net_return"] > 0.0
    assert report["marginal"]["net_return"] < 0.0
    assert report["gate"]["passed"] is False
    assert report["gate"]["mode"] == "pool_vs_combined"
    assert report["gate"]["failure_class"] == "negative_marginal"
    assert any("净收益边际" in reason for reason in report["gate"]["reasons"])


def test_portfolio_net_marginal_reuses_shared_eligibility_and_limit_mask():
    """组合净边际评估须复用共享 ST 与涨跌停执行掩码。"""
    from qlworks.evaluation.ashare_portfolio import evaluate_portfolio_net_marginal

    data = _static_marginal_fixture()
    context = data["context"].copy()
    instruments = context.index.get_level_values("instrument")
    context.loc[instruments == "S02", "is_st"] = True
    context.loc[instruments == "S03", "entry_gap"] = 0.10
    report = evaluate_portfolio_net_marginal(
        {"F_POOL": data["pool"]},
        data["candidate"],
        data["forward"],
        market_panel=context,
        pool_directions={"F_POOL": 1},
        candidate_direction=1,
        horizon=1,
        top_k=2,
        max_position_weight=0.5,
        max_industry_weight=1.0,
        cost_bps_scenarios=(25.0,),
        sub_periods=_subperiods(data["dates"], 2),
        min_rebalance_periods=6,
        min_subperiod_periods=2,
    )

    summary = report["combined"]["metrics"]["eligibility_summary"]
    assert summary["st_masked"] == len(data["dates"])
    assert summary["limit_up_rows"] == len(data["dates"])


def test_admission_rejects_candidate_failing_portfolio_net_marginal(monkeypatch):
    """准入主判定必须消费组合净边际报告，而非仅看候选自身收益。"""
    from qlworks.evaluation import factor_stats as fs

    data = _static_marginal_fixture()
    series = {"F_POOL": data["pool"], "F_CAND": data["candidate"]}
    monkeypatch.setattr(
        fs,
        "_load_series_cached",
        lambda root, name, start, end, series_cache=None: series.get(name),
    )
    corr = pd.DataFrame(
        [[1.0, 0.10], [0.10, 1.0]],
        index=["F_CAND", "F_POOL"],
        columns=["F_CAND", "F_POOL"],
    )
    thresholds = {
        "cost_bps": (25.0,),
        "min_net_long_short": 0.0,
        "icir_improve_min": -10.0,
        "min_oos_icir": -1.0,
        "require_walk_forward": False,
        "portfolio_top_k": 2,
        "portfolio_max_position_weight": 0.5,
        "portfolio_max_industry_weight": 1.0,
        "min_portfolio_factor_coverage": 0.8,
        "min_portfolio_return_coverage": 0.8,
        "min_portfolio_rebalance_periods": 6,
        "min_portfolio_subperiod_periods": 2,
    }
    result = fs.admit_factor(
        "F_CAND",
        {
            "name": "F_CAND",
            "category": "quality",
            "logic": {"expected_direction": "positive"},
        },
        [{"name": "F_POOL", "label_horizon": 1, "direction": "positive"}],
        corr,
        data["forward"],
        thresholds,
        _subperiods(data["dates"], 3),
        str(data["dates"][0].date()),
        str(data["dates"][-1].date()),
        warehouse_root=Path("."),
        horizon=1,
        return_frame=data["forward"],
        portfolio_panel=data["context"],
    )

    marginal = result["marginal_check"]
    assert marginal["passed"] is False
    assert marginal["gate_mode"] == "implementable_portfolio"
    report = marginal["portfolio_net_marginal"]
    assert report["candidate_standalone"]["metrics"]["net_return"] > 0.0
    assert report["marginal"]["net_return"] < 0.0
    assert marginal["failure_class"] == "negative_marginal"
    assert result["admitted"] is False


def test_portfolio_net_marginal_penalizes_high_turnover_with_actual_trades():
    """高换手候选须按实际买卖权重计费，并体现成本后收益塌缩。"""
    from qlworks.evaluation.ashare_portfolio import evaluate_portfolio_net_marginal

    n_stocks, n_dates = 20, 20
    dates = pd.bdate_range("2020-01-02", periods=n_dates)
    stocks = [f"S{i:02d}" for i in range(n_stocks)]
    returns = np.zeros((n_dates, n_stocks), dtype=float)
    candidate = np.zeros((n_dates, n_stocks), dtype=float)
    pool_rank = pd.Series(
        np.arange(n_stocks, 0, -1, dtype=float), index=stocks
    ).rank(pct=True).to_numpy()
    pool_values = np.tile(pool_rank, (n_dates, 1))

    for di in range(n_dates):
        top = (2, 3) if (di // 2) % 2 == 0 else (4, 5)
        rest = [i for i in range(n_stocks) if i not in top and i not in (0, 1)]
        row = np.zeros(n_stocks, dtype=float)
        row[0], row[1] = 0.0, 0.01
        row[top[0]], row[top[1]] = 1.0, 0.95
        for k, i in enumerate(rest):
            row[i] = 0.1 + 0.7 * k / max(len(rest) - 1, 1)
        candidate[di] = row
        ret = np.full(n_stocks, 0.0001, dtype=float)
        ret[0] = ret[1] = 0.0004
        ret[top[0]] = ret[top[1]] = 0.0005
        returns[di] = ret

    panel, _ = _market_panel(dates, stocks, returns)
    context = _context_from_panel(panel)
    pool = _to_factor_series(dates, stocks, pool_values, "F_POOL")
    cand = _to_factor_series(dates, stocks, candidate, "F_CAND")
    forward = _to_factor_series(dates, stocks, returns, "ret")
    report = evaluate_portfolio_net_marginal(
        {"F_POOL": pool},
        cand,
        forward,
        market_panel=context,
        pool_directions={"F_POOL": 1},
        candidate_direction=1,
        horizon=1,
        top_k=2,
        max_position_weight=0.5,
        max_industry_weight=1.0,
        cost_bps_scenarios=(25.0, 0.0),
        sub_periods=_subperiods(dates, 2),
        min_rebalance_periods=6,
        min_subperiod_periods=2,
        include_periods=True,
    )

    zero = report["cost_scenarios"]["0bp"]
    base = report["cost_scenarios"]["25bp"]
    combined = base["combined"]
    periods = combined["periods"]
    period_costs = [float(row["cost"]) for row in periods]
    assert zero["candidate_standalone"]["metrics"]["net_return"] > 0.0
    assert zero["candidate_standalone"]["metrics"]["total_cost_rate"] == pytest.approx(0.0)
    assert base["candidate_standalone"]["metrics"]["gross_return"] > 0.0
    assert (
        base["candidate_standalone"]["metrics"]["net_return"]
        < base["candidate_standalone"]["metrics"]["gross_return"]
    )
    assert combined["metrics"]["turnover"] > base["pool"]["metrics"]["turnover"]
    assert combined["metrics"]["total_cost_rate"] > base["pool"]["metrics"]["total_cost_rate"]
    assert min(period_costs) < max(period_costs)
    assert combined["metrics"]["total_cost_rate"] == pytest.approx(sum(period_costs))
    assert report["gate"]["passed"] is False


def test_portfolio_net_marginal_empty_pool_missing_and_direction_fail_closed():
    """空池走独立绝对门；缺失序列/资格来源或方向不可判定必须拒绝。"""
    from qlworks.evaluation.ashare_portfolio import evaluate_portfolio_net_marginal

    data = _static_marginal_fixture()
    good_scores = data["pool"]

    empty = evaluate_portfolio_net_marginal(
        {},
        good_scores,
        data["forward"],
        market_panel=data["context"],
        candidate_direction=1,
        horizon=1,
        top_k=2,
        max_position_weight=0.5,
        max_industry_weight=1.0,
        cost_bps_scenarios=(25.0,),
        sub_periods=_subperiods(data["dates"], 2),
        min_rebalance_periods=6,
        min_subperiod_periods=2,
    )
    assert empty["gate"]["mode"] == "empty_pool_absolute"
    assert empty["pool"] is None
    assert empty["gate"]["passed"] is True

    missing_candidate = evaluate_portfolio_net_marginal(
        {},
        None,
        data["forward"],
        market_panel=data["context"],
        candidate_direction=1,
        horizon=1,
        top_k=2,
        max_position_weight=0.5,
        max_industry_weight=1.0,
    )
    assert missing_candidate["gate"]["passed"] is False
    assert "candidate_series_missing" in missing_candidate["gate"]["reasons"]

    missing_pool = evaluate_portfolio_net_marginal(
        {"F_POOL": None},
        data["candidate"],
        data["forward"],
        market_panel=data["context"],
        pool_directions={"F_POOL": 1},
        candidate_direction=1,
        horizon=1,
        top_k=2,
        max_position_weight=0.5,
        max_industry_weight=1.0,
    )
    assert missing_pool["gate"]["passed"] is False
    assert any("pool_series_missing" in reason for reason in missing_pool["gate"]["reasons"])

    no_eligibility = data["context"].drop(
        columns=["is_st", "listed_days", "delisted"]
    )
    missing_mask = evaluate_portfolio_net_marginal(
        {"F_POOL": data["pool"]},
        data["candidate"],
        data["forward"],
        market_panel=no_eligibility,
        pool_directions={"F_POOL": 1},
        candidate_direction=1,
        horizon=1,
        top_k=2,
        max_position_weight=0.5,
        max_industry_weight=1.0,
    )
    assert missing_mask["gate"]["passed"] is False
    assert "eligibility_source_missing" in missing_mask["gate"]["reasons"]

    # 原始 IC 为负，按 IC 符号翻转后仍应可评估。
    dates = data["dates"]
    stocks = data["stocks"]
    returns = np.tile(np.linspace(0.005, -0.001, len(stocks)), (len(dates), 1))
    negative = _to_factor_series(
        dates,
        stocks,
        np.tile(-np.arange(len(stocks), 0, -1, dtype=float), (len(dates), 1)),
        "F_NEG",
    )
    forward = _to_factor_series(dates, stocks, returns, "ret")
    aligned = evaluate_portfolio_net_marginal(
        {},
        negative,
        forward,
        market_panel=data["context"],
        candidate_direction=-1,
        horizon=1,
        top_k=2,
        max_position_weight=0.5,
        max_industry_weight=1.0,
        cost_bps_scenarios=(25.0,),
        sub_periods=_subperiods(dates, 2),
        min_rebalance_periods=6,
        min_subperiod_periods=2,
    )
    assert aligned["direction"]["candidate_ic_sign"] == -1
    assert aligned["direction"]["candidate_direction_multiplier"] == -1
    assert aligned["direction"]["aligned"] is True
    assert aligned["gate"]["passed"] is True

    flat = _to_factor_series(
        dates,
        stocks,
        np.ones((len(dates), len(stocks)), dtype=float),
        "F_FLAT",
    )
    ambiguous = evaluate_portfolio_net_marginal(
        {},
        flat,
        forward,
        market_panel=data["context"],
        candidate_direction=1,
        horizon=1,
        top_k=2,
        max_position_weight=0.5,
        max_industry_weight=1.0,
    )
    assert ambiguous["gate"]["passed"] is False
    assert "direction_conflict" in ambiguous["gate"]["reasons"]


def test_portfolio_net_marginal_identifies_subperiod_deterioration():
    """整体为正但某一子区间恶化时，报告须识别并拒绝。"""
    from qlworks.evaluation.ashare_portfolio import evaluate_portfolio_net_marginal

    n_stocks, n_dates = 30, 40
    dates = pd.bdate_range("2020-01-02", periods=n_dates)
    stocks = [f"S{i:02d}" for i in range(n_stocks)]
    pool_values = np.tile(np.arange(n_stocks, 0, -1, dtype=float), (n_dates, 1))
    candidate = np.zeros(n_stocks, dtype=float)
    rest = list(range(4, n_stocks))
    for k, i in enumerate(rest):
        candidate[i] = 0.1 + 0.7 * k / max(len(rest) - 1, 1)
    candidate[0], candidate[1] = 0.0, 0.01
    candidate[2], candidate[3] = 1.0, 0.95
    candidate_values = np.tile(candidate, (n_dates, 1))

    base_returns = np.linspace(-0.002, -0.0001, n_stocks)
    returns = np.tile(base_returns, (n_dates, 1))
    returns[:20, 0:2] = 0.0005
    returns[:20, 2:4] = 0.0045
    returns[20:, 0:2] = 0.0030
    returns[20:, 2:4] = 0.0002

    panel, _ = _market_panel(dates, stocks, returns)
    context = _context_from_panel(panel)
    pool = _to_factor_series(dates, stocks, pool_values, "F_POOL")
    cand = _to_factor_series(dates, stocks, candidate_values, "F_CAND")
    forward = _to_factor_series(dates, stocks, returns, "ret")
    sub_periods = [
        ("P1", str(dates[0].date()), str(dates[19].date())),
        ("P2", str(dates[20].date()), str(dates[39].date())),
    ]
    report = evaluate_portfolio_net_marginal(
        {"F_POOL": pool},
        cand,
        forward,
        market_panel=context,
        horizon=1,
        top_k=2,
        max_position_weight=0.5,
        max_industry_weight=1.0,
        cost_bps_scenarios=(25.0,),
        sub_periods=sub_periods,
        min_rebalance_periods=6,
        min_subperiod_periods=2,
        pool_directions={"F_POOL": 1},
        candidate_direction=1,
    )

    assert report["marginal"]["net_return"] > 0.0
    p1, p2 = report["subperiods"]
    assert p1["net_return_marginal"] > 0.0
    assert p2["net_return_marginal"] < 0.0
    assert p2["degraded"] is True
    assert report["worst_subperiod"]["label"] == "P2"
    assert report["gate"]["passed"] is False
    assert any("子区间" in reason for reason in report["gate"]["reasons"])


def test_marginal_contribution_keeps_legacy_path_without_portfolio_panel(monkeypatch):
    """未提供市场上下文时保留旧成本门，并在报告中显式标注兼容路径。"""
    from qlworks.evaluation import factor_stats as fs

    data = _static_marginal_fixture()
    series = {"F_POOL": data["pool"], "F_CAND": data["candidate"]}
    monkeypatch.setattr(
        fs,
        "_load_series_cached",
        lambda root, name, start, end, series_cache=None: series.get(name),
    )
    report_out: dict = {}
    passed, detail = fs.check_marginal_contribution(
        "F_CAND",
        [{"name": "F_POOL", "label_horizon": 1, "direction": "positive"}],
        data["forward"],
        None,
        start=str(data["dates"][0].date()),
        end=str(data["dates"][-1].date()),
        sub_periods=_subperiods(data["dates"], 3),
        warehouse_root=Path("."),
        horizon=1,
        cost_bps=(25.0,),
        min_net_long_short=0.0,
        return_frame=data["forward"],
        report_out=report_out,
        allow_legacy_compatibility=True,
    )

    assert isinstance(passed, bool)
    assert isinstance(detail, str)
    assert report_out["gate_mode"] == "legacy_compatibility"
    assert report_out["portfolio_net_marginal"] is None


def test_direction_requires_pre_evaluation_metadata_and_not_future_returns():
    """方向只能来自预评估元数据/显式传入，不能用评估区间收益选符号。"""
    from qlworks.evaluation.ashare_portfolio import evaluate_portfolio_net_marginal

    data = _static_marginal_fixture()
    flipped_forward = data["forward"] * -1.0
    common = {
        "market_panel": data["context"],
        "pool_directions": {"F_POOL": 1},
        "horizon": 1,
        "top_k": 2,
        "max_position_weight": 0.5,
        "max_industry_weight": 1.0,
        "cost_bps_scenarios": (25.0,),
        "sub_periods": _subperiods(data["dates"], 2),
        "min_rebalance_periods": 6,
        "min_subperiod_periods": 2,
    }

    missing_normal = evaluate_portfolio_net_marginal(
        {"F_POOL": data["pool"]}, data["candidate"], data["forward"], **common
    )
    missing_flipped = evaluate_portfolio_net_marginal(
        {"F_POOL": data["pool"]}, data["candidate"], flipped_forward, **common
    )
    assert missing_normal["gate"]["passed"] is False
    assert "candidate_direction_missing" in missing_normal["gate"]["reasons"]
    assert missing_normal["direction"]["candidate_direction_multiplier"] is None
    assert missing_flipped["direction"]["candidate_direction_multiplier"] is None
    assert missing_normal["direction"]["evaluation_interval_used_for_sign"] is False

    explicit_normal = evaluate_portfolio_net_marginal(
        {"F_POOL": data["pool"]},
        data["candidate"],
        data["forward"],
        candidate_direction=1,
        **common,
    )
    explicit_flipped = evaluate_portfolio_net_marginal(
        {"F_POOL": data["pool"]},
        data["candidate"],
        flipped_forward,
        candidate_direction=1,
        **common,
    )
    assert explicit_normal["direction"]["candidate_direction_multiplier"] == 1
    assert explicit_flipped["direction"]["candidate_direction_multiplier"] == 1
    assert explicit_normal["direction"]["evaluation_interval_used_for_sign"] is False


def test_load_aux_frame_daily_change_sign_and_limit_classification(
    monkeypatch, tmp_path
):
    """日涨跌幅必须为 T/T-1-1，并正确驱动主板/ST 涨跌停掩码。"""
    from qlworks.evaluation import deep_eval
    from qlworks.factors.filter_utils import build_ashare_mask

    dates = pd.to_datetime(["2020-01-02", "2020-01-03", "2020-01-06"])
    index = pd.MultiIndex.from_tuples(
        [
            ("000001.SZ", dates[0]),
            ("000001.SZ", dates[1]),
            ("000001.SZ", dates[2]),
            ("600001.SH", dates[0]),
        ],
        names=["instrument", "datetime"],
    )
    values = [0.0255, 0.10, -0.10, 0.051]
    requested: list[list[str]] = []

    class _FakeD:
        @staticmethod
        def features(instruments, fields, start_time, end_time, freq="day"):
            requested.append(list(fields))
            if "$close / Ref($close, 1) - 1" in fields:
                return pd.DataFrame({
                    "$volume": np.full(len(index), 1e6),
                    "$amount": np.full(len(index), 5e7),
                    "$close / Ref($close, 1) - 1": values,
                }, index=index)
            return pd.DataFrame({
                "$volume": np.full(len(index), 1e6),
                "Ref($close, 1) / $close - 1": [-0.0249, -0.0909, 0.1111, -0.0486],
            }, index=index)

    qlib_mod = types.ModuleType("qlib")
    qlib_mod.__path__ = []
    qlib_mod.init = lambda **_kwargs: None
    qlib_config = types.ModuleType("qlib.config")
    qlib_config.REG_CN = "cn"
    qlib_config.C = SimpleNamespace(dataloader_workers=0)
    qlib_data = types.ModuleType("qlib.data")
    qlib_data.D = _FakeD
    monkeypatch.setitem(sys.modules, "qlib", qlib_mod)
    monkeypatch.setitem(sys.modules, "qlib.config", qlib_config)
    monkeypatch.setitem(sys.modules, "qlib.data", qlib_data)
    monkeypatch.setattr(
        deep_eval,
        "enrich_with_extra_fields",
        lambda frame, *_a, **_k: frame.assign(
            sw_l1="银行", circ_mv=1e10
        ),
    )

    aux = deep_eval._load_aux_frame(index, dates[0], dates[-1], tmp_path)
    context = deep_eval.load_portfolio_context(
        index, dates[0], dates[-1], tmp_path
    )
    assert any("$close / Ref($close, 1) - 1" in fields for fields in requested)
    assert all("Ref($close, 1) / $close - 1" not in fields for fields in requested)
    np.testing.assert_allclose(
        pd.to_numeric(aux["change_pct"], errors="coerce").to_numpy(dtype=float),
        values,
        atol=1e-12,
    )
    assert context is not None
    assert pd.to_numeric(context["amount"], errors="coerce").notna().all()

    panel = context.copy()
    panel["is_st"] = [False, False, False, True]
    panel["listed_days"] = 500
    panel["delisted"] = False
    mask = build_ashare_mask(
        panel, filter_st=True, filter_new_stocks=True, data_dir=None
    )
    assert not bool(mask.loc[("000001.SZ", dates[0]), "limit_up"])
    assert bool(mask.loc[("000001.SZ", dates[1]), "limit_up"])
    assert not bool(mask.loc[("000001.SZ", dates[1]), "limit_down"])
    assert bool(mask.loc[("000001.SZ", dates[2]), "limit_down"])
    assert not bool(mask.loc[("000001.SZ", dates[2]), "limit_up"])
    assert bool(mask.loc[("600001.SH", dates[0]), "limit_up"])
    assert not bool(mask.loc[("600001.SH", dates[0]), "research_eligible"])


def test_simulate_long_only_excludes_missing_return_and_aligns_t_plus_one_cost():
    """缺失 forward return 不得按 0 收益买入，入场成本须符合 T+1 开盘执行。"""
    from qlworks.evaluation.ashare_portfolio import simulate_long_only
    from qlworks.pipeline_config import TransactionCostModel

    dt = pd.Timestamp("2020-01-02")
    index = pd.MultiIndex.from_tuples(
        [(dt, "A"), (dt, "B")], names=["datetime", "instrument"]
    )
    panel = pd.DataFrame({
        "score": [2.0, 1.0],
        "ret": [np.nan, 0.02],
        "industry": ["X", "X"],
        "amount": [1e9, 1e9],
        "volume": [1e7, 1e7],
        "change_pct": [0.0, 0.0],
        "is_st": [False, False],
        "listed_days": [500, 500],
        "delisted": [False, False],
    }, index=index)
    result = simulate_long_only(
        panel,
        pd.Series(0.0, index=[dt]),
        top_k=1,
        max_position_weight=1.0,
        max_industry_weight=1.0,
        rebalance_days=1,
        cost_model=TransactionCostModel.from_round_trip_cost_bps(25.0),
        include_period_details=True,
    )

    assert result["final_holdings"] == ["B"]
    period = result["periods"][0]
    assert period["gross_return"] == pytest.approx(0.02)
    assert period["cost"] == pytest.approx(0.00125)
    assert period["net_return"] == pytest.approx(0.01875)
    assert result["signal_timing"] == "T_close"
    assert result["execution_timing"] == "T+1_open"
    assert result["return_alignment"] == "LABEL_EXPR"


def test_portfolio_net_marginal_fails_closed_on_low_return_coverage():
    """forward return 覆盖率不足时组合净边际门必须拒绝。"""
    from qlworks.evaluation.ashare_portfolio import evaluate_portfolio_net_marginal

    data = _static_marginal_fixture()
    forward = data["forward"].copy()
    instruments = forward.index.get_level_values("instrument")
    forward.loc[instruments.isin(data["stocks"][:10])] = np.nan
    report = evaluate_portfolio_net_marginal(
        {"F_POOL": data["pool"]},
        data["candidate"],
        forward,
        market_panel=data["context"],
        pool_directions={"F_POOL": 1},
        candidate_direction=1,
        horizon=1,
        top_k=2,
        max_position_weight=0.5,
        max_industry_weight=1.0,
        min_return_coverage=0.8,
    )
    assert report["gate"]["passed"] is False
    assert report["gate"]["failure_class"] == "data_unavailable"
    assert "return_coverage_low" in report["gate"]["reasons"]


def test_production_admission_requires_portfolio_context_and_explicit_legacy(
    tmp_path, monkeypatch
):
    """生产准入默认必须提供组合上下文，旧门禁只能显式兼容开启。"""
    from qlworks.evaluation import factor_stats as fs

    data = _static_marginal_fixture()
    good = data["pool"]
    forward = data["forward"]
    monkeypatch.setattr(
        fs,
        "_load_series_cached",
        lambda root, name, start, end, series_cache=None: good,
    )
    sub_periods = _subperiods(data["dates"], 3)
    start, end = str(data["dates"][0].date()), str(data["dates"][-1].date())
    thresholds = {
        "max_correlation_existing": 0.70,
        "min_oos_icir": -1.0,
        "direction_consistency_required": True,
        "icir_improve_min": -1.0,
        "cost_bps": (25.0,),
        "min_net_long_short": 0.0,
        "require_walk_forward": False,
        "admission_cutoff_date": "2023-01-01",
        "admission_window_years": 1,
        "require_portfolio_net_marginal": True,
    }
    factor_info = {
        "name": "F_GOOD",
        "category": "quality",
        "logic": {"expected_direction": "positive"},
    }
    strict = fs.admit_factor(
        "F_GOOD",
        factor_info,
        [],
        pd.DataFrame(),
        forward,
        thresholds,
        sub_periods,
        start,
        end,
        warehouse_root=Path("."),
        horizon=1,
        return_frame=forward,
    )
    assert strict["admitted"] is False
    assert strict["marginal_check"]["gate_mode"] == "portfolio_context_missing"
    assert "缺少市场上下文" in strict["marginal_check"]["detail"]

    legacy = fs.admit_factor(
        "F_GOOD",
        factor_info,
        [],
        pd.DataFrame(),
        forward,
        {**thresholds, "require_portfolio_net_marginal": False},
        sub_periods,
        start,
        end,
        warehouse_root=Path("."),
        horizon=1,
        return_frame=forward,
        allow_legacy_cost_gate=True,
    )
    assert legacy["admitted"] is True
    assert legacy["marginal_check"]["gate_mode"] == "legacy_compatibility"

    pool_path = tmp_path / "candidate_pool.json"
    window = {"sub_periods": sub_periods, "corr_start": start, "corr_end": end}
    admitted = fs.run_admit_decision(
        pool_path,
        thresholds,
        Path("."),
        "F_GOOD",
        factor_info,
        "satellite",
        0.03,
        1.0,
        label_frame=forward,
        return_frame=forward,
        label_horizon=1,
        admission_window=window,
    )
    assert admitted is False
    saved = json.loads(pool_path.read_text(encoding="utf-8"))
    assert saved["factors"] == []
    assert saved["rejected"][0]["marginal_check"]["gate_mode"] == "portfolio_context_missing"

    bypass_path = tmp_path / "candidate_pool_bypass.json"
    bypass = fs.run_admit_decision(
        bypass_path,
        thresholds,
        Path("."),
        "F_GOOD",
        factor_info,
        "satellite",
        0.03,
        1.0,
        label_frame=forward,
        return_frame=forward,
        label_horizon=1,
        admission_window=window,
        allow_legacy_cost_gate=True,
    )
    assert bypass is False
    bypass_saved = json.loads(bypass_path.read_text(encoding="utf-8"))
    assert bypass_saved["factors"] == []
    assert bypass_saved["watchlist"] == []
    assert (
        bypass_saved["rejected"][0]["marginal_check"]["gate_mode"]
        == "portfolio_context_missing"
    )


def test_portfolio_net_marginal_precomputes_ashare_mask_once(monkeypatch):
    """三条组合臂必须共享一次资格/执行掩码计算。"""
    from qlworks.evaluation import ashare_portfolio as ap

    data = _static_marginal_fixture()
    original = ap.build_ashare_mask
    calls: list[int] = []

    def _wrapped(frame, **kwargs):
        calls.append(len(frame))
        return original(frame, **kwargs)

    monkeypatch.setattr(ap, "build_ashare_mask", _wrapped)
    ap.evaluate_portfolio_net_marginal(
        {"F_POOL": data["pool"]},
        data["candidate"],
        data["forward"],
        market_panel=data["context"],
        pool_directions={"F_POOL": 1},
        candidate_direction=1,
        horizon=1,
        top_k=2,
        max_position_weight=0.5,
        max_industry_weight=1.0,
        cost_bps_scenarios=(25.0,),
        sub_periods=_subperiods(data["dates"], 2),
        min_rebalance_periods=6,
        min_subperiod_periods=2,
    )
    assert len(calls) == 1


def test_factor_stats_uses_pre_evaluation_metadata_and_rejects_conflicts(monkeypatch):
    """集合方向必须读取预评估元数据，冲突或非法方向不得静默择一。"""
    from qlworks.evaluation import ashare_portfolio as ap
    from qlworks.evaluation import factor_stats as fs

    data = _static_marginal_fixture()
    series = {"F_POOL": data["pool"], "F_CAND": data["candidate"]}
    monkeypatch.setattr(
        fs,
        "_load_series_cached",
        lambda root, name, start, end, series_cache=None: series.get(name),
    )
    captured: dict = {}

    def _fake_evaluate(*_args, **kwargs):
        captured["pool_directions"] = dict(kwargs.get("pool_directions") or {})
        return {
            "gate": {"passed": True, "detail": "方向与组合门通过"},
            "candidate_standalone": {"metrics": {}},
            "marginal": {
                "net_return": 0.0,
                "net_sharpe": 0.0,
                "baseline": "pool",
            },
        }

    monkeypatch.setattr(ap, "evaluate_portfolio_net_marginal", _fake_evaluate)
    passed, _ = fs.check_marginal_contribution(
        "F_CAND",
        [
            {
                "name": "F_POOL",
                "label_horizon": 1,
                "logic": {"expected_direction": "negative"},
            }
        ],
        data["forward"],
        None,
        start=str(data["dates"][0].date()),
        end=str(data["dates"][-1].date()),
        sub_periods=_subperiods(data["dates"], 3),
        improve_min=-10.0,
        warehouse_root=Path("."),
        horizon=1,
        return_frame=data["forward"],
        portfolio_config={"require_portfolio_net_marginal": True},
        portfolio_panel=data["context"],
        candidate_direction="positive",
    )
    assert passed is True
    assert captured["pool_directions"] == {"F_POOL": "negative"}
    assert fs._factor_direction_metadata({
        "direction": "positive",
        "logic": {"expected_direction": "negative"},
    }) is None
    assert fs._factor_direction_metadata({
        "logic": {"expected_direction": "sideways"},
    }) is None


def test_admit_entry_preserves_metadata_direction_and_fails_closed_on_missing():
    """准入条目不得用当前 IC 覆盖预评估方向，组合门缺元数据时拒绝入池。"""
    from qlworks.evaluation.factor_stats import admit_entry

    implementable = {"marginal_check": {"gate_mode": "implementable_portfolio"}}
    entry = admit_entry(
        "F_META",
        {"category": "quality", "logic": {"expected_direction": "negative"}},
        implementable,
        "satellite",
        0.03,
        1.0,
    )
    assert entry is not None
    assert entry["direction"] == "negative"

    missing = admit_entry(
        "F_MISSING",
        {"category": "quality"},
        {"marginal_check": {"gate_mode": "implementable_portfolio"}},
        "satellite",
        0.03,
        1.0,
    )
    assert missing is None

    legacy = admit_entry(
        "F_LEGACY",
        {"category": "quality"},
        {"marginal_check": {"gate_mode": "legacy_compatibility"}},
        "satellite",
        -0.02,
        1.0,
    )
    assert legacy is None


def _execution_timing_fixture():
    """构造 12 个交易日、2 只股票的确定性 T+1 执行反例面板。"""
    dates = pd.bdate_range("2020-01-02", periods=12)
    stocks = ["S0", "S1"]
    returns = np.tile(np.array([0.002, 0.001]), (len(dates), 1))
    scores = np.tile(np.array([2.0, 1.0]), (len(dates), 1))
    panel, _ = _market_panel(dates, stocks, returns)
    context = _context_from_panel(panel)
    candidate = _to_factor_series(dates, stocks, scores, "F_CAND")
    forward = _to_factor_series(dates, stocks, returns, "ret")
    return dates, stocks, context, candidate, forward


def test_portfolio_net_marginal_execution_mask_uses_next_trading_day():
    """T 日信号必须在 T+1 交易日按执行状态掩码，不得提前使用 T 日状态。"""
    from qlworks.evaluation.ashare_portfolio import evaluate_portfolio_net_marginal

    dates, _, context, candidate, forward = _execution_timing_fixture()
    context["limit_up"] = False
    context["limit_down"] = False
    context.loc[(dates[1], "S0"), "limit_up"] = True
    report = evaluate_portfolio_net_marginal(
        {},
        candidate,
        forward,
        market_panel=context,
        candidate_direction=1,
        horizon=1,
        top_k=2,
        max_position_weight=0.5,
        max_industry_weight=1.0,
        cost_bps_scenarios=(25.0,),
        sub_periods=_subperiods(dates, 2),
        min_rebalance_periods=6,
        min_subperiod_periods=2,
        min_cross_section=2,
        min_absolute_net_return=-1.0,
        include_periods=True,
    )

    first = report["cost_scenarios"]["25bp"]["combined"]["periods"][0]
    assert first["buy_weight"] == pytest.approx(0.5)
    assert first["cost"] == pytest.approx(0.000625)
    assert first["holdings_count"] == 1


def test_execution_alignment_volume_zero_cannot_be_bypassed_by_suspended_false():
    """执行日 volume=0 必须停牌，显式 suspended=False 不得绕过。"""
    from qlworks.evaluation.ashare_portfolio import evaluate_portfolio_net_marginal

    dates, _, context, candidate, forward = _execution_timing_fixture()
    context["suspended"] = False
    context.loc[(dates[1], "S0"), "volume"] = 0.0
    report = evaluate_portfolio_net_marginal(
        {},
        candidate,
        forward,
        market_panel=context,
        candidate_direction=1,
        horizon=1,
        top_k=2,
        max_position_weight=0.5,
        max_industry_weight=1.0,
        cost_bps_scenarios=(25.0,),
        sub_periods=_subperiods(dates, 2),
        min_rebalance_periods=6,
        min_subperiod_periods=2,
        min_cross_section=2,
        min_absolute_net_return=-1.0,
        include_periods=True,
    )

    first = report["cost_scenarios"]["25bp"]["combined"]["periods"][0]
    assert first["buy_weight"] == pytest.approx(0.5)
    assert first["holdings_count"] == 1


@pytest.mark.parametrize("failure_class", ["data_unavailable", "data_error"])
def test_portfolio_data_failure_not_watchlisted_or_marked_collinear(
    tmp_path, monkeypatch, failure_class
):
    """组合门数据缺失/异常只能落入 rejected 审计，不得污染 watchlist 或共线标签。"""
    from qlworks.evaluation import factor_stats as fs

    pool_path = tmp_path / "candidate_pool.json"
    result = {
        "name": "F_DATA_FAIL",
        "tier": "satellite",
        "category": "quality",
        "sub_category": "",
        "meaning": "",
        "_source_file": "",
        "admitted": False,
        "reasons": [f"边际贡献检验未通过: {failure_class}"],
        "corr_check": {"passed": True, "high_corr_factors": []},
        "marginal_check": {
            "passed": False,
            "detail": f"{failure_class} 审计",
            "gate_mode": "implementable_portfolio",
            "failure_class": failure_class,
        },
        "direction_check": {"passed": True, "detail": "一致"},
        "strength_check": {"passed": True, "detail": "达标"},
        "walk_forward_check": {"passed": True, "detail": "未要求"},
        "horizon_profile": {},
    }
    monkeypatch.setattr(fs, "admit_factor", lambda *_a, **_k: dict(result))
    monkeypatch.setattr(
        fs,
        "compute_correlation_matrix",
        lambda *_a, **_k: pd.DataFrame(
            {"F_DATA_FAIL": [1.0]}, index=["F_DATA_FAIL"]
        ),
    )
    window = {
        "sub_periods": [("2022", "2022-01-01", "2022-12-31")],
        "corr_start": "2022-01-01",
        "corr_end": "2022-12-31",
    }
    admitted = fs.run_admit_decision(
        pool_path,
        {"admission_cutoff_date": "2023-01-01"},
        Path("."),
        "F_DATA_FAIL",
        {"name": "F_DATA_FAIL", "category": "quality"},
        "satellite",
        0.03,
        1.0,
        label_frame=pd.Series(dtype=float),
        label_horizon=5,
        admission_window=window,
    )
    assert admitted is False
    saved = json.loads(pool_path.read_text(encoding="utf-8"))
    assert saved["factors"] == []
    assert saved["watchlist"] == []
    assert len(saved["rejected"]) == 1
    rejected = saved["rejected"][0]
    assert "watch_reason" not in rejected
    assert rejected["marginal_check"]["failure_class"] == failure_class
    assert rejected["marginal_audit"]["watchlist_eligible"] is False


def test_t_plus_one_open_ignores_unavailable_close_change_pct():
    """T+1 收盘涨跌幅在开盘时不可得，不得用来判断 T+1 开盘能否成交。"""
    from qlworks.evaluation.ashare_portfolio import evaluate_portfolio_net_marginal

    dates, _, context, candidate, forward = _execution_timing_fixture()
    context.loc[(dates[1], "S0"), "change_pct"] = 0.10
    report = evaluate_portfolio_net_marginal(
        {},
        candidate,
        forward,
        market_panel=context,
        candidate_direction=1,
        horizon=1,
        top_k=2,
        max_position_weight=0.5,
        max_industry_weight=1.0,
        cost_bps_scenarios=(25.0,),
        sub_periods=_subperiods(dates, 2),
        min_rebalance_periods=6,
        min_subperiod_periods=2,
        min_cross_section=2,
        min_absolute_net_return=-1.0,
        include_periods=True,
    )

    first = report["cost_scenarios"]["25bp"]["combined"]["periods"][0]
    assert first["buy_weight"] == pytest.approx(1.0)
    assert first["holdings_count"] == 2


def test_simulate_long_only_includes_overnight_gap_on_existing_holdings():
    """既有持仓在 T+1 开盘卖出前仍须计入隔夜跳空，不能只看新调仓标的。"""
    from qlworks.evaluation.ashare_portfolio import simulate_long_only

    dates = pd.bdate_range("2020-01-02", periods=2)
    rows = [
        {
            "datetime": dates[0],
            "instrument": "A",
            "score": 1.0,
            "ret": 0.0,
            "entry_gap": 0.0,
            "industry": "X",
            "amount": 1e9,
            "volume": 1e7,
            "change_pct": 0.0,
            "is_st": False,
            "listed_days": 500,
            "delisted": False,
        },
        {
            "datetime": dates[0],
            "instrument": "B",
            "score": 0.0,
            "ret": 0.0,
            "entry_gap": 0.0,
            "industry": "Y",
            "amount": 1e9,
            "volume": 1e7,
            "change_pct": 0.0,
            "is_st": False,
            "listed_days": 500,
            "delisted": False,
        },
        {
            "datetime": dates[1],
            "instrument": "A",
            "score": 0.0,
            "ret": 0.0,
            "entry_gap": 0.10,
            "industry": "X",
            "amount": 1e9,
            "volume": 1e7,
            "change_pct": 0.0,
            "is_st": False,
            "listed_days": 500,
            "delisted": False,
        },
        {
            "datetime": dates[1],
            "instrument": "B",
            "score": 1.0,
            "ret": 0.02,
            "entry_gap": 0.0,
            "industry": "Y",
            "amount": 1e9,
            "volume": 1e7,
            "change_pct": 0.0,
            "is_st": False,
            "listed_days": 500,
            "delisted": False,
        },
    ]
    panel = pd.DataFrame(rows).set_index(["datetime", "instrument"]).sort_index()
    result = simulate_long_only(
        panel,
        pd.Series(0.0, index=dates),
        top_k=1,
        max_position_weight=1.0,
        max_industry_weight=1.0,
        rebalance_days=1,
        cost_bps=0.0,
        include_period_details=True,
    )
    second = result["periods"][1]
    assert second["overnight_gap_return"] == pytest.approx(0.10)
    assert second["gross_return"] == pytest.approx((1.10 * 1.02) - 1.0)


@pytest.mark.parametrize("event", ["st", "delist"])
def test_execution_mask_uses_t_plus_one_file_events(tmp_path, monkeypatch, event):
    """文件级 ST/退市状态必须按实际执行日 T+1 计算，不得按信号日 T 提前放行。"""
    from qlworks.evaluation.ashare_portfolio import evaluate_portfolio_net_marginal
    from qlworks.factors import filter_utils as fu

    dates = pd.bdate_range("2020-01-02", periods=12)
    stocks = ["600001.SH", "600002.SH"]
    returns = np.tile(np.array([0.002, 0.001]), (len(dates), 1))
    scores = np.tile(np.array([2.0, 1.0]), (len(dates), 1))
    panel, _ = _market_panel(dates, stocks, returns)
    context = _context_from_panel(panel)
    candidate = _to_factor_series(dates, stocks, scores, "F_CAND")
    forward = _to_factor_series(dates, stocks, returns, "ret")

    (tmp_path / "instruments").mkdir(parents=True)
    (tmp_path / "calendars").mkdir(parents=True)
    (tmp_path / "calendars" / "day.txt").write_text(
        "\n".join(d.strftime("%Y-%m-%d") for d in dates),
        encoding="utf-8",
    )
    exit_date = (
        dates[0].strftime("%Y-%m-%d") if event == "delist" else "9999-12-31"
    )
    (tmp_path / "instruments" / "all.txt").write_text(
        "\n".join([
            f"600001.SH 2010-01-01 {exit_date}",
            "600002.SH 2010-01-01 9999-12-31",
        ]),
        encoding="utf-8",
    )
    st_rows = (
        f"600001,{dates[1].strftime('%Y%m%d')},20991231\n"
        if event == "st" else ""
    )
    (tmp_path / "instruments" / "st_periods.csv").write_text(
        "code,start_date,end_date\n" + st_rows,
        encoding="utf-8",
    )
    fu._load_stock_name_map.cache_clear()
    fu._load_calendar_dates.cache_clear()
    fu._load_st_periods.cache_clear()
    try:
        report = evaluate_portfolio_net_marginal(
            {},
            candidate,
            forward,
            market_panel=context,
            qlib_data_dir=tmp_path,
            candidate_direction=1,
            horizon=1,
            top_k=2,
            max_position_weight=0.5,
            max_industry_weight=1.0,
            cost_bps_scenarios=(25.0,),
            sub_periods=_subperiods(dates, 2),
            min_rebalance_periods=6,
            min_subperiod_periods=2,
            min_cross_section=2,
            min_absolute_net_return=-1.0,
            include_periods=True,
        )
    finally:
        fu._load_stock_name_map.cache_clear()
        fu._load_calendar_dates.cache_clear()
        fu._load_st_periods.cache_clear()

    first = report["cost_scenarios"]["25bp"]["combined"]["periods"][0]
    assert first["buy_weight"] == pytest.approx(0.5)
    assert first["holdings_count"] == 1


def test_build_ashare_mask_uses_execution_date_for_ipo_age(tmp_path):
    """文件级次新资格必须按 execution_date 计算，而不是信号日索引日期。"""
    from qlworks.factors.filter_utils import build_ashare_mask
    from qlworks.factors import filter_utils as fu

    dates = pd.bdate_range("2020-01-02", periods=260)
    signal_dt = dates[249]
    execution_dt = dates[250]
    (tmp_path / "instruments").mkdir(parents=True)
    (tmp_path / "calendars").mkdir(parents=True)
    (tmp_path / "calendars" / "day.txt").write_text(
        "\n".join(d.strftime("%Y-%m-%d") for d in dates),
        encoding="utf-8",
    )
    (tmp_path / "instruments" / "all.txt").write_text(
        f"600001.SH {dates[1].strftime('%Y-%m-%d')} 9999-12-31\n",
        encoding="utf-8",
    )
    (tmp_path / "instruments" / "st_periods.csv").write_text(
        "code,start_date,end_date\n",
        encoding="utf-8",
    )
    idx = pd.MultiIndex.from_tuples(
        [("600001.SH", signal_dt)], names=["instrument", "datetime"]
    )
    panel = pd.DataFrame({
        "volume": [1e7],
        "change_pct": [0.0],
        "entry_gap": [0.0],
        "listed_days": [500],
        "delisted": [False],
    }, index=idx)
    fu._load_stock_name_map.cache_clear()
    fu._load_calendar_dates.cache_clear()
    fu._load_st_periods.cache_clear()
    try:
        signal_mask = build_ashare_mask(panel, data_dir=tmp_path)
        exec_mask = build_ashare_mask(
            panel,
            data_dir=tmp_path,
            execution_dates=pd.Series([execution_dt], index=idx),
        )
    finally:
        fu._load_stock_name_map.cache_clear()
        fu._load_calendar_dates.cache_clear()
        fu._load_st_periods.cache_clear()

    assert bool(signal_mask.loc[("600001.SH", signal_dt), "ipo_too_new"]) is True
    assert bool(exec_mask.loc[("600001.SH", signal_dt), "ipo_too_new"]) is False
    assert bool(exec_mask.loc[("600001.SH", signal_dt), "research_eligible"]) is True


def test_portfolio_net_marginal_blocks_gap_and_uses_actual_buy_weight():
    """T+1 跳空不得成交；缺失 forward return 排除后成本按实际买入权重计提。"""
    from qlworks.evaluation.ashare_portfolio import evaluate_portfolio_net_marginal

    dates, _, context, candidate, forward = _execution_timing_fixture()
    common = {
        "market_panel": context,
        "candidate_direction": 1,
        "horizon": 1,
        "top_k": 2,
        "max_position_weight": 0.5,
        "max_industry_weight": 1.0,
        "cost_bps_scenarios": (25.0,),
        "sub_periods": _subperiods(dates, 2),
        "min_rebalance_periods": 6,
        "min_subperiod_periods": 2,
        "min_cross_section": 2,
        "min_absolute_net_return": -1.0,
        "include_periods": True,
    }

    gap_context = context.copy()
    gap_context["entry_gap"] = 0.0
    gap_context.loc[(dates[0], "S0"), "entry_gap"] = 0.10
    gap_report = evaluate_portfolio_net_marginal(
        {},
        candidate,
        forward,
        **{**common, "market_panel": gap_context},
    )
    gap_first = gap_report["cost_scenarios"]["25bp"]["combined"]["periods"][0]
    assert gap_first["buy_weight"] == pytest.approx(0.5)
    assert gap_first["cost"] == pytest.approx(0.000625)
    assert gap_first["holdings_count"] == 1

    missing_forward = forward.copy()
    missing_forward.loc[("S0", dates[0])] = np.nan
    missing_report = evaluate_portfolio_net_marginal(
        {},
        candidate,
        missing_forward,
        **common,
    )
    missing_first = missing_report["cost_scenarios"]["25bp"]["combined"]["periods"][0]
    assert missing_first["buy_weight"] == pytest.approx(0.5)
    assert missing_first["cost"] == pytest.approx(0.000625)
    assert missing_first["holdings_count"] == 1


def test_simulate_long_only_liquidates_holding_without_next_day_row():
    """退市/摘牌标的次日面板无行情行时按最后可得收盘价清仓，不再 fail-closed。

    背景：既有持仓在 T+1 已不在面板（退市/摘牌）时，此前 raise ValueError 会让
    整段组合模拟失败，准入门退化为 data_error。现在改为强制清仓并写审计计数，
    而有行但缺收益（停牌当天）仍保持 fail-closed。
    """
    from qlworks.evaluation.ashare_portfolio import simulate_long_only

    dates = pd.bdate_range("2020-01-02", periods=2)
    rows = []
    for di, dt in enumerate(dates):
        stocks = (("A", 1.0), ("B", 0.0)) if di == 0 else (("B", 0.0),)
        for stock, score in stocks:
            rows.append({
                "datetime": dt,
                "instrument": stock,
                "score": score,
                "ret": 0.001,
                "industry": stock,
                "amount": 1e9,
                "volume": 1e7,
                "change_pct": 0.0,
                "is_st": False,
                "listed_days": 500,
                "delisted": False,
                "suspended": False,
            })
    panel = pd.DataFrame(rows).set_index(["datetime", "instrument"]).sort_index()
    result = simulate_long_only(
        panel,
        pd.Series(0.0, index=dates),
        top_k=1,
        max_position_weight=1.0,
        max_industry_weight=1.0,
        rebalance_days=2,
        cost_bps=0.0,
    )
    assert result["forced_liquidation_days"] == 1
    assert result["forced_liquidation_names_sample"] == ["A"]
    # 清仓后不再持有该标的，缺失行不会被当成持仓估值
    assert "A" not in (result.get("final_holdings") or {})


def test_simulate_long_only_holds_suspended_position_at_last_close():
    """停牌持仓按 A 股回测标准口径处理：按前收盘估值、当日 0 收益，不中断整段模拟。

    2026-12-27 变更：此前"持仓缺 forward return 即 raise"会让准入门退化成
    data_error（实测 LOW0/pb_lf 因停牌标的整门失败）。现改为停牌持仓按前收盘
    估值并记账（suspended_hold_days / names_sample），单日无价持仓占比超过
    SUSPENDED_HOLD_MAX_RATIO(20%) 时才 fail-closed。
    """
    from qlworks.evaluation.ashare_portfolio import simulate_long_only

    dates = pd.bdate_range("2020-01-02", periods=2)
    rows = []
    for di, dt in enumerate(dates):
        for stock, score in (("A", 1.0), ("B", 0.0)):
            rows.append({
                "datetime": dt,
                "instrument": stock,
                "score": score,
                "ret": np.nan if di == 1 and stock == "A" else 0.001,
                "industry": stock,
                "amount": 1e9,
                "volume": 1e7,
                "change_pct": 0.0,
                "is_st": False,
                "listed_days": 500,
                "delisted": False,
                "suspended": di == 1 and stock == "A",
            })
    panel = pd.DataFrame(rows).set_index(["datetime", "instrument"]).sort_index()
    result = simulate_long_only(
        panel,
        pd.Series(0.0, index=dates),
        top_k=1,
        max_position_weight=1.0,
        max_industry_weight=1.0,
        rebalance_days=1,
        cost_bps=0.0,
    )
    assert result["suspended_hold_days"] >= 1
    assert "A" in result["suspended_hold_names_sample"]
    # 停牌标的仍在持仓中（按前收盘估值持有），未被清仓
    assert "A" in (result.get("final_holdings") or {})


def test_simulate_long_only_fails_closed_when_unpriced_ratio_too_high():
    """单日无价持仓占比超过阈值时仍 fail-closed，避免用零收益掩盖系统性数据缺口。"""
    from qlworks.evaluation.ashare_portfolio import simulate_long_only

    dates = pd.bdate_range("2020-01-02", periods=2)
    rows = []
    for di, dt in enumerate(dates):
        for stock, score in (("A", 1.0), ("B", 0.5)):
            rows.append({
                "datetime": dt,
                "instrument": stock,
                "score": score,
                "ret": np.nan if di == 1 else 0.001,
                "industry": stock,
                "amount": 1e9,
                "volume": 1e7,
                "change_pct": 0.0,
                "is_st": False,
                "listed_days": 500,
                "delisted": False,
                "suspended": di == 1,
            })
    panel = pd.DataFrame(rows).set_index(["datetime", "instrument"]).sort_index()
    with pytest.raises(ValueError, match="系统性数据缺口"):
        simulate_long_only(
            panel,
            pd.Series(0.0, index=dates),
            top_k=2,
            max_position_weight=0.5,
            max_industry_weight=1.0,
            rebalance_days=1,
            cost_bps=0.0,
        )


def test_portfolio_net_marginal_requires_entry_gap_even_with_explicit_limits():
    """显式开盘涨跌停标记不能替代 entry_gap，缺失时必须 fail-closed。"""
    from qlworks.evaluation.ashare_portfolio import evaluate_portfolio_net_marginal

    dates, _, context, candidate, forward = _execution_timing_fixture()
    context["limit_up"] = False
    context["limit_down"] = False
    context = context.drop(columns=["entry_gap"])
    report = evaluate_portfolio_net_marginal(
        {},
        candidate,
        forward,
        market_panel=context,
        candidate_direction=1,
        horizon=1,
        top_k=2,
        max_position_weight=0.5,
        max_industry_weight=1.0,
        cost_bps_scenarios=(25.0,),
        sub_periods=_subperiods(dates, 2),
        min_rebalance_periods=6,
        min_subperiod_periods=2,
        min_cross_section=2,
        min_absolute_net_return=-1.0,
    )
    assert report["gate"]["passed"] is False
    assert report["gate"]["failure_class"] == "data_unavailable"
    assert "entry_gap_missing" in report["gate"]["reasons"]


def test_portfolio_net_marginal_fails_closed_on_nan_entry_gap():
    """entry_gap NaN 不得按零跳空买入；系统性缺失必须拒绝整门。"""
    from qlworks.evaluation.ashare_portfolio import evaluate_portfolio_net_marginal

    dates, _, context, candidate, forward = _execution_timing_fixture()
    context.loc[(dates[0], "S0"), "entry_gap"] = np.nan
    common = dict(
        market_panel=context,
        candidate_direction=1,
        horizon=1,
        top_k=2,
        max_position_weight=0.5,
        max_industry_weight=1.0,
        cost_bps_scenarios=(25.0,),
        sub_periods=_subperiods(dates, 2),
        min_rebalance_periods=6,
        min_subperiod_periods=2,
        min_cross_section=2,
        min_absolute_net_return=-1.0,
        include_periods=True,
    )
    report = evaluate_portfolio_net_marginal(
        {},
        candidate,
        forward,
        **common,
    )
    first = report["cost_scenarios"]["25bp"]["combined"]["periods"][0]
    assert first["buy_weight"] == pytest.approx(0.5)
    assert first["holdings_count"] == 1

    all_missing = context.copy()
    all_missing["entry_gap"] = np.nan
    failed = evaluate_portfolio_net_marginal(
        {},
        candidate,
        forward,
        **{**common, "market_panel": all_missing},
    )
    assert failed["gate"]["passed"] is False
    assert failed["gate"]["failure_class"] == "data_unavailable"
    assert (
        "entry_gap_missing" in failed["gate"]["reasons"]
        or "entry_gap_coverage_low" in failed["gate"]["reasons"]
    )

    held_missing = context.copy()
    held_missing.loc[(dates[2], "S0"), "entry_gap"] = np.nan
    held_failed = evaluate_portfolio_net_marginal(
        {},
        candidate,
        forward,
        **{**common, "market_panel": held_missing},
    )
    assert held_failed["gate"]["passed"] is False
    assert held_failed["gate"]["failure_class"] == "data_error"
    assert any(
        "simulation_error" in reason for reason in held_failed["gate"]["reasons"]
    )


def test_simulate_long_only_requires_entry_gap_for_new_and_held_positions():
    """entry_gap 列缺失或既有持仓 NaN 均必须 fail-closed。"""
    from qlworks.evaluation.ashare_portfolio import simulate_long_only

    dates = pd.bdate_range("2020-01-02", periods=2)
    rows = []
    for di, dt in enumerate(dates):
        for stock, score in (("A", 1.0), ("B", 0.0)):
            rows.append({
                "datetime": dt,
                "instrument": stock,
                "score": score,
                "ret": 0.001,
                "industry": stock,
                "amount": 1e9,
                "volume": 1e7,
                "change_pct": 0.0,
                "is_st": False,
                "listed_days": 500,
                "delisted": False,
            })
    no_gap = pd.DataFrame(rows).set_index(["datetime", "instrument"]).sort_index()
    with pytest.raises(ValueError, match="缺少 entry_gap"):
        simulate_long_only(
            no_gap,
            pd.Series(0.0, index=dates),
            top_k=1,
            max_position_weight=1.0,
            max_industry_weight=1.0,
            rebalance_days=1,
            cost_bps=0.0,
            require_entry_gap=True,
        )

    with_gap = no_gap.copy()
    with_gap["entry_gap"] = 0.0
    with_gap.loc[(dates[1], "A"), "entry_gap"] = np.nan
    with pytest.raises(ValueError, match="开盘跳空"):
        simulate_long_only(
            with_gap,
            pd.Series(0.0, index=dates),
            top_k=1,
            max_position_weight=1.0,
            max_industry_weight=1.0,
            rebalance_days=1,
            cost_bps=0.0,
            require_entry_gap=True,
        )


def test_load_label_frame_raw_forward_return_skips_execution_filter(
    monkeypatch, tmp_path
):
    """原始 forward_returns 不得因未来一字板/执行过滤置 NaN，成交约束留给交易层。"""
    from qlworks.evaluation import factor_stats as fs
    from qlworks.evaluation.ashare_portfolio import evaluate_portfolio_net_marginal
    from qlworks.factors import filter_utils as fu
    import qlworks.pipeline_config as pc

    qlib_dir = tmp_path / "qlib"
    (qlib_dir / "instruments").mkdir(parents=True)
    (qlib_dir / "calendars").mkdir(parents=True)
    (qlib_dir / "instruments" / "main_board.txt").write_text(
        "000001.SZ 2010-01-01 9999-12-31\n"
        "000002.SZ 2010-01-01 9999-12-31\n",
        encoding="utf-8",
    )
    dates = pd.bdate_range("2020-01-02", periods=12)
    stocks = ["000001.SZ", "000002.SZ"]
    idx = pd.MultiIndex.from_product(
        [stocks, dates], names=["instrument", "datetime"]
    )
    raw = pd.DataFrame({
        "LABEL_5D": np.concatenate([
            np.full(len(dates), 0.10),
            np.full(len(dates), 0.001),
        ]),
        "$sw_l1": "X",
        "$circ_mv": 1e10,
    }, index=idx)
    qlib = types.ModuleType("qlib")
    qlib.__path__ = []
    qlib.init = lambda **_kwargs: None
    qlib_config = types.ModuleType("qlib.config")
    qlib_config.REG_CN = "cn"
    qlib_config.C = SimpleNamespace(dataloader_workers=0)
    qlib_data = types.ModuleType("qlib.data")
    qlib_data.D = SimpleNamespace(features=lambda *_a, **_k: raw.copy())
    monkeypatch.setitem(sys.modules, "qlib", qlib)
    monkeypatch.setitem(sys.modules, "qlib.config", qlib_config)
    monkeypatch.setitem(sys.modules, "qlib.data", qlib_data)
    monkeypatch.setattr(fs, "qlib_source_signature", lambda *_a, **_k: "sig")
    monkeypatch.setattr(
        pc, "filter_df_by_instrument_periods", lambda frame, **_k: frame
    )

    def _forbidden_execution_filter(*_args, **_kwargs):
        raise AssertionError("forward_returns 不应调用未来执行过滤")

    monkeypatch.setattr(
        fu, "filter_untradeable_labels", _forbidden_execution_filter
    )
    forward = fs.load_label_frame(
        "LABEL",
        "LABEL_5D",
        "main_board",
        qlib_dir,
        str(dates[0].date()),
        str(dates[-1].date()),
        horizon=1,
        cache_dir=tmp_path / "label_cache",
        neutralize=False,
        apply_eligibility_filter=False,
        apply_execution_filter=False,
    )
    assert forward is not None
    assert forward.loc[("000001.sz", dates[0])] == pytest.approx(0.10)

    panel, _ = _market_panel(
        dates, stocks, np.tile([0.10, 0.001], (len(dates), 1))
    )
    context = _context_from_panel(panel)
    context.loc[
        context.index.get_level_values("instrument").str.upper() == "000001.SZ",
        "entry_gap",
    ] = 0.10
    candidate = _to_factor_series(
        dates, stocks, np.tile([2.0, 1.0], (len(dates), 1)), "F_CAND"
    )
    report = evaluate_portfolio_net_marginal(
        {},
        candidate,
        forward,
        market_panel=context,
        candidate_direction=1,
        horizon=1,
        top_k=2,
        max_position_weight=0.5,
        max_industry_weight=1.0,
        cost_bps_scenarios=(25.0,),
        sub_periods=_subperiods(dates, 2),
        min_rebalance_periods=6,
        min_subperiod_periods=2,
        min_cross_section=2,
        min_absolute_net_return=-1.0,
        include_periods=True,
    )
    first = report["cost_scenarios"]["25bp"]["combined"]["periods"][0]
    assert first["buy_weight"] == pytest.approx(0.5)
    assert first["holdings_count"] == 1
