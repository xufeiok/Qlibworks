"""组合净边际校准与默认值一致性回归测试。"""

from __future__ import annotations

import inspect
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from qlworks.evaluation import ashare_portfolio as ap
from qlworks.evaluation import portfolio_calibration as pc
from qlworks.evaluation.factor_stats import resolve_portfolio_gate_config
from qlworks.pipeline_config import (
    PORTFOLIO_GATE_COST_BPS,
    PORTFOLIO_GATE_MAX_INDUSTRY_WEIGHT,
    PORTFOLIO_GATE_MAX_POSITION_WEIGHT,
    PORTFOLIO_GATE_MAX_SUBPERIOD_RETURN_DEGRADATION,
    PORTFOLIO_GATE_MAX_SUBPERIOD_SHARPE_DEGRADATION,
    PORTFOLIO_GATE_MIN_FACTOR_COVERAGE,
    PORTFOLIO_GATE_MIN_MARKET_COVERAGE,
    PORTFOLIO_GATE_MIN_NET_RETURN_MARGINAL,
    PORTFOLIO_GATE_MIN_NET_SHARPE_MARGINAL,
    PORTFOLIO_GATE_MIN_RETURN_COVERAGE,
    PORTFOLIO_GATE_TOP_K,
)


def _write_qlib_bin(path: Path, values: np.ndarray) -> None:
    """写出测试用 Qlib bin 文件。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = np.hstack([[0.0], np.asarray(values, dtype=np.float32)])
    payload.astype("<f4").tofile(path)


def _write_test_qlib(
    root: Path,
    calendar: pd.DatetimeIndex,
    *,
    codes: tuple[str, ...] = ("000001.SZ", "000002.SZ"),
    slopes: tuple[float, ...] | None = None,
) -> Path:
    """构造主板测试 Qlib 数据目录，可按证券设置价格斜率。"""
    (root / "calendars").mkdir(parents=True, exist_ok=True)
    (root / "calendars" / "day.txt").write_text(
        "\n".join(ts.strftime("%Y-%m-%d") for ts in calendar) + "\n",
        encoding="utf-8",
    )
    (root / "instruments").mkdir(parents=True, exist_ok=True)
    (root / "instruments" / "main_board.txt").write_text(
        "".join(f"{code}\t2010-01-01\t9999-12-31\n" for code in codes),
        encoding="utf-8",
    )
    seq = np.arange(len(calendar), dtype=np.float32)
    code_slopes = slopes or tuple(1.0 for _ in codes)
    for pos, code in enumerate(codes):
        open_values = (
            10.0 * np.exp(float(code_slopes[pos]) * seq / 2000.0)
            + 0.01 * pos
        ).astype(np.float32)
        close_values = (open_values * 1.01).astype(np.float32)
        arrays = {
            "open": open_values,
            "close": close_values,
            "volume": np.full(len(calendar), 1000.0, dtype=np.float32),
            "amount": np.full(len(calendar), 10000.0, dtype=np.float32),
            "circ_mv": np.full(len(calendar), 1_000_000.0, dtype=np.float32),
            "sw_l1": np.full(len(calendar), 801780.0, dtype=np.float32),
        }
        for field, values in arrays.items():
            _write_qlib_bin(
                root / "features" / code.lower() / f"{field}.day.bin",
                values,
            )
    return root


def test_gate_defaults_single_source_and_signature_consistency():
    """默认值必须与 pipeline_config、factor_stats 及评估函数签名一致。"""
    defaults = pc.current_gate_defaults()
    resolved = resolve_portfolio_gate_config()
    signature = inspect.signature(ap.evaluate_portfolio_net_marginal)

    assert defaults["top_k"] == PORTFOLIO_GATE_TOP_K
    assert defaults["max_position_weight"] == PORTFOLIO_GATE_MAX_POSITION_WEIGHT
    assert defaults["max_industry_weight"] == PORTFOLIO_GATE_MAX_INDUSTRY_WEIGHT
    assert defaults["cost_bps"] == list(PORTFOLIO_GATE_COST_BPS)
    assert defaults["min_factor_coverage"] == PORTFOLIO_GATE_MIN_FACTOR_COVERAGE
    assert defaults["min_return_coverage"] == PORTFOLIO_GATE_MIN_RETURN_COVERAGE
    assert defaults["min_market_coverage"] == PORTFOLIO_GATE_MIN_MARKET_COVERAGE
    assert defaults["min_net_return_marginal"] == PORTFOLIO_GATE_MIN_NET_RETURN_MARGINAL
    assert defaults["min_net_sharpe_marginal"] == PORTFOLIO_GATE_MIN_NET_SHARPE_MARGINAL
    assert (
        defaults["max_subperiod_return_degradation"]
        == PORTFOLIO_GATE_MAX_SUBPERIOD_RETURN_DEGRADATION
    )
    assert (
        defaults["max_subperiod_sharpe_degradation"]
        == PORTFOLIO_GATE_MAX_SUBPERIOD_SHARPE_DEGRADATION
    )

    assert resolved["top_k"] == PORTFOLIO_GATE_TOP_K
    assert resolved["cost_bps"] == PORTFOLIO_GATE_COST_BPS
    assert signature.parameters["top_k"].default == PORTFOLIO_GATE_TOP_K
    assert (
        signature.parameters["max_position_weight"].default
        == PORTFOLIO_GATE_MAX_POSITION_WEIGHT
    )
    assert (
        signature.parameters["max_industry_weight"].default
        == PORTFOLIO_GATE_MAX_INDUSTRY_WEIGHT
    )
    assert (
        signature.parameters["min_factor_coverage"].default
        == PORTFOLIO_GATE_MIN_FACTOR_COVERAGE
    )
    assert (
        signature.parameters["min_return_coverage"].default
        == PORTFOLIO_GATE_MIN_RETURN_COVERAGE
    )
    assert (
        signature.parameters["min_market_coverage"].default
        == PORTFOLIO_GATE_MIN_MARKET_COVERAGE
    )
    assert (
        signature.parameters["min_net_return_marginal"].default
        == PORTFOLIO_GATE_MIN_NET_RETURN_MARGINAL
    )
    assert (
        signature.parameters["min_net_sharpe_marginal"].default
        == PORTFOLIO_GATE_MIN_NET_SHARPE_MARGINAL
    )


def test_resolve_portfolio_gate_config_preserves_explicit_override():
    """显式配置不得被默认值覆盖，且单成本档位保持原值。"""
    resolved = resolve_portfolio_gate_config({
        "portfolio_top_k": 7,
        "portfolio_max_position_weight": 0.2,
        "portfolio_max_industry_weight": 0.25,
        "cost_bps": (25.0,),
        "min_portfolio_factor_coverage": 0.85,
    })
    assert resolved["top_k"] == 7
    assert resolved["max_position_weight"] == 0.2
    assert resolved["max_industry_weight"] == 0.25
    assert resolved["cost_bps"] == (25.0,)
    assert resolved["min_factor_coverage"] == 0.85


def test_evaluate_default_cost_scenarios_are_25_and_50_bp():
    """纯评估入口未传成本档时也必须使用生产默认 25/50bp。"""
    dates = pd.bdate_range("2022-01-03", periods=8)
    index = pd.MultiIndex.from_product(
        [dates, ["S0", "S1"]], names=["datetime", "instrument"]
    )
    forward = pd.Series([0.02, 0.01] * len(dates), index=index, dtype=float)
    score = pd.Series([10.0, 1.0] * len(dates), index=index, dtype=float)
    market = pd.DataFrame(
        {
            "industry": "Bank",
            "volume": 1000.0,
            "amount": 1e9,
            "entry_gap": 0.0,
            "is_st": False,
            "listed_days": 500,
            "delisted": False,
        },
        index=index,
    )
    report = ap.evaluate_portfolio_net_marginal(
        {"BASE": score},
        score.rename("CAND"),
        forward,
        market_panel=market,
        pool_directions={"BASE": "positive"},
        candidate_direction="positive",
        horizon=1,
        top_k=1,
        max_position_weight=1.0,
        max_industry_weight=1.0,
        min_factor_coverage=0.0,
        min_return_coverage=0.0,
        min_market_coverage=0.0,
        min_cross_section=2,
        min_direction_observations=1,
        min_rebalance_periods=2,
        min_subperiod_periods=1,
        include_candidate_standalone=False,
    )
    assert set(report["cost_scenarios"]) == {"25bp", "50bp"}


@pytest.mark.parametrize("horizon", [5, 20])
def test_time_folds_purge_horizon_and_stay_before_cutoff(horizon):
    """滚动时间块必须 purge 标签重叠并完全早于准入截止日。"""
    calendar = pd.DatetimeIndex(pd.bdate_range("2018-01-01", "2023-03-31"))
    cutoff = pd.Timestamp("2023-01-01")
    folds = pc.build_time_folds(calendar, horizon, "2023-01-01")
    assert len(folds) >= 2
    for fold in folds:
        train_end = pd.Timestamp(fold["train"]["end"])
        val_start = pd.Timestamp(fold["validation"]["start"])
        val_end = pd.Timestamp(fold["validation"]["end"])
        assert train_end < val_start
        assert calendar.get_loc(train_end) + horizon < calendar.get_loc(val_start)
        cutoff_pos = int(np.searchsorted(calendar, cutoff, side="left"))
        assert calendar.get_loc(val_end) + horizon < cutoff_pos
        assert fold["strict_time_order"] is True


def test_market_panel_truncates_labels_before_cutoff(tmp_path):
    """行情面板必须用 T+1 开盘至 T+h 收盘，且不得读取截止日后数据。"""
    calendar = pd.DatetimeIndex(pd.bdate_range("2022-12-01", "2023-02-01"))
    _write_test_qlib(tmp_path, calendar)
    panel = pc.build_market_panel(
        tmp_path,
        horizon=2,
        window_start="2022-12-01",
        cutoff_date="2023-01-01",
        instruments="main_board",
    )
    forward = panel["forward"]
    market = panel["market"]
    last_safe = pd.Timestamp(panel["audit"]["safe_signal_last_date"])
    assert panel["audit"]["labels_settle_before_cutoff"] is True
    assert panel["audit"]["loaded_last_date"] < "2023-01-01"
    assert forward.index.get_level_values("datetime").max() < pd.Timestamp("2023-01-01")
    assert market.index.get_level_values("datetime").max() < pd.Timestamp("2023-01-01")

    t = calendar.get_loc(last_safe)
    seq = np.arange(len(calendar), dtype=np.float32)
    open_values = (10.0 * np.exp(seq / 2000.0)).astype(np.float32).astype(float)
    close_values = (open_values.astype(np.float32) * 1.01).astype(np.float32).astype(float)
    expected_ret = close_values[t + 2] / open_values[t + 1] - 1.0
    expected_gap = open_values[t + 1] / close_values[t] - 1.0
    row = ("000001.sz", last_safe)
    assert forward.loc[row] == pytest.approx(expected_ret)
    assert market.loc[row, "entry_gap"] == pytest.approx(expected_gap)
    assert market.loc[row, "industry"] == "银行"


def test_market_panel_include_prices_aligns_t_plus_one_execution(tmp_path):
    """显式价格模式必须保留真实 T 收盘与 T+1 开盘，并写入执行日。"""
    calendar = pd.DatetimeIndex(pd.bdate_range("2022-12-01", "2023-01-20"))
    _write_test_qlib(tmp_path, calendar)
    panel = pc.build_market_panel(
        tmp_path,
        horizon=2,
        window_start="2022-12-01",
        cutoff_date="2023-01-01",
        instruments="main_board",
        include_prices=True,
    )
    last_safe = pd.Timestamp(panel["audit"]["safe_signal_last_date"])
    pos = int(calendar.get_loc(last_safe))
    seq = np.arange(len(calendar), dtype=np.float32)
    open_values = (10.0 * np.exp(seq / 2000.0)).astype(np.float32).astype(float)
    close_values = (open_values.astype(np.float32) * 1.01).astype(np.float32).astype(float)
    row = ("000001.sz", last_safe)
    market = panel["market"]
    assert panel["audit"]["includes_execution_prices"] is True
    assert market.loc[row, "close_price"] == pytest.approx(close_values[pos])
    assert market.loc[row, "next_open_price"] == pytest.approx(open_values[pos + 1])
    assert pd.Timestamp(market.loc[row, "execution_date"]) == calendar[pos + 1]


def test_policy_grid_never_relaxes_current_defaults():
    """校准网格只允许收紧或保持，不得降低成本档、覆盖率或负边际门槛。"""
    current = pc.current_gate_defaults()
    assert min(pc.CALIBRATION_COST_BPS) >= min(PORTFOLIO_GATE_COST_BPS)
    assert 25.0 in pc.CALIBRATION_COST_BPS and 50.0 in pc.CALIBRATION_COST_BPS
    for policy in pc.POLICY_GRID:
        assert policy["coverage_floor"] >= current["min_factor_coverage"]
        assert (
            policy["min_net_return_marginal"]
            >= current["min_net_return_marginal"]
        )
        assert (
            policy["min_net_sharpe_marginal"]
            >= current["min_net_sharpe_marginal"]
        )
        assert (
            policy["max_subperiod_return_degradation"]
            >= current["max_subperiod_return_degradation"]
        )
        assert (
            policy["max_subperiod_sharpe_degradation"]
            >= current["max_subperiod_sharpe_degradation"]
        )


def test_insufficient_sample_and_data_errors_fail_closed():
    """候选样本不足或数据错误时必须保持当前默认值。"""
    counts = {5: 8, 10: 0, 20: 5, 40: 0, 60: 0}
    result = pc._decide_final_defaults(counts, {}, [])
    assert result["decision"] == "keep_current"
    assert result["evidence_status"] == "insufficient_sample"
    assert result["factor_shortfalls"] == {
        5: 12,
        10: 20,
        20: 15,
        40: 20,
        60: 20,
    }
    failed = pc._decide_final_defaults(counts, {}, ["h5:entry_gap_missing"])
    assert failed["decision"] == "keep_current"
    assert failed["evidence_status"] == "data_unavailable"


def test_policy_selection_uses_training_blocks_only():
    """留出验证块变化不得改变训练块选出的策略。"""
    def _horizon_results(validation_rate: float) -> dict:
        folds = {}
        for fold_name in ("fold_1", "fold_2"):
            folds[fold_name] = {
                "train": {
                    policy["label"]: {"pass_rate": 0.8}
                    for policy in pc.POLICY_GRID
                },
                "validation": {
                    policy["label"]: {"pass_rate": validation_rate}
                    for policy in pc.POLICY_GRID
                },
            }
        return {5: {"folds": folds}}

    counts = {5: 20, 10: 0, 20: 0, 40: 0, 60: 0}
    first = pc._select_policy_from_training(_horizon_results(0.0), counts)
    second = pc._select_policy_from_training(_horizon_results(1.0), counts)
    assert first["selection_source"] == "training_blocks_only"
    assert first["selected_policy"] == second["selected_policy"]
    assert first["training_pass_rates"] == second["training_pass_rates"]


def test_run_calibration_missing_market_data_keeps_defaults(tmp_path):
    """行情/仓库数据缺失时校准必须以 data_unavailable 保持默认。"""
    calendar = pd.DatetimeIndex(pd.bdate_range("2020-01-01", "2023-02-01"))
    _write_test_qlib(tmp_path / "qlib_data", calendar)
    repo = tmp_path / "repo"
    pool_dir = repo / "factor_data" / "registry"
    pool_dir.mkdir(parents=True)
    pool = {
        "_meta": {"version": "2.0", "set_version": "2.0"},
        "factors": [
            {
                "name": "M_TEST",
                "status": "admitted",
                "label_horizon": 5,
                "direction": "positive",
                "category": "quality",
                "tier": "satellite",
            }
        ],
    }
    (pool_dir / "candidate_pool.json").write_text(
        json.dumps(pool, ensure_ascii=False),
        encoding="utf-8",
    )
    report = pc.run_calibration(
        repo_root=repo,
        qlib_data_dir=tmp_path / "qlib_data",
        pool_path=pool_dir / "candidate_pool.json",
        warehouse_root=repo / "factor_data" / "warehouse",
    )
    assert report["decision"]["decision"] == "keep_current"
    assert report["decision"]["evidence_status"] == "data_unavailable"
    assert report["defaults"]["changed"] == []
    assert report["defaults"]["before"] == report["defaults"]["after"]


def test_run_calibration_positive_path_reports_blocks_and_keeps_small_sample(tmp_path):
    """真实流程在小型合成数据上应产出审计/网格/时间块，并因样本不足保持默认。"""
    calendar = pd.DatetimeIndex(pd.bdate_range("2020-01-01", "2022-12-31"))
    qlib_root = tmp_path / "qlib_data"
    codes = (
        "000001.SZ",
        "000002.SZ",
        "000004.SZ",
        "000005.SZ",
        "000006.SZ",
        "000007.SZ",
    )
    slopes = (0.8, 1.0, 1.2, 1.4, 1.6, 1.8)
    _write_test_qlib(qlib_root, calendar, codes=codes, slopes=slopes)
    (qlib_root / "instruments" / "all.txt").write_text(
        "".join(f"{code}\t2010-01-01\t9999-12-31\n" for code in codes),
        encoding="utf-8",
    )
    (qlib_root / "instruments" / "st_periods.csv").write_text(
        "code,start_date,end_date\n",
        encoding="utf-8",
    )
    repo = tmp_path / "repo"
    warehouse = repo / "factor_data" / "warehouse"
    lower_codes = [code.lower() for code in codes]
    index = pd.MultiIndex.from_product(
        [lower_codes, calendar],
        names=["instrument", "datetime"],
    )
    seq = np.arange(len(calendar), dtype=float)
    base = np.concatenate(
        [np.full(len(calendar), slope) for slope in slopes]
    )
    noise = np.tile(np.sin(seq / 10.0), len(codes)) * 0.01
    for name, values in (
        ("M_TEST_A", base),
        ("M_TEST_B", -base + noise),
    ):
        factor_dir = warehouse / name
        factor_dir.mkdir(parents=True)
        frame = pd.DataFrame({"value": values}, index=index)
        frame.to_parquet(factor_dir / "data.parquet")
    pool_dir = repo / "factor_data" / "registry"
    pool_dir.mkdir(parents=True)
    pool = {
        "_meta": {"version": "2.0", "set_version": "2.0"},
        "factors": [
            {
                "name": "M_TEST_A",
                "status": "admitted",
                "label_horizon": 5,
                "direction": "positive",
                "category": "quality",
                "tier": "satellite",
            },
            {
                "name": "M_TEST_B",
                "status": "admitted",
                "label_horizon": 5,
                "direction": "negative",
                "category": "quality",
                "tier": "satellite",
            },
        ],
    }
    pool_path = pool_dir / "candidate_pool.json"
    pool_path.write_text(json.dumps(pool, ensure_ascii=False), encoding="utf-8")

    report = pc.run_calibration(
        repo_root=repo,
        qlib_data_dir=qlib_root,
        pool_path=pool_path,
        warehouse_root=warehouse,
    )

    assert report["decision"]["decision"] == "keep_current"
    assert report["decision"]["evidence_status"] == "insufficient_sample"
    assert "5" in report["data_audit"]
    assert report["data_audit"]["5"]["rows"] > 0
    assert report["data_audit"]["5"]["implementability"]["t1_implementable_rate"] > 0.0
    assert report["data_audit"]["5"]["factor_count_by_year"]["2020"] == 2
    assert report["portfolio_grid_results"]
    assert report["time_block_results"]["5"]["folds"]
    assert report["defaults"]["changed"] == []
    assert report["source_inventory"]["candidate_pool"]["set_version"] == "2.0"
    assert report["source_inventory"]["qlib_data"]["calendar_rows"] == len(calendar)
    assert report["source_paths"]["candidate_pool"] == (
        "factor_data/registry/candidate_pool.json"
    )
    assert report["source_paths"]["warehouse"] == "factor_data/warehouse"
    assert report["source_paths"]["qlib_data"] == "../qlib_data"
    assert report["source_inventory"]["candidate_pool"]["path"] == (
        "factor_data/registry/candidate_pool.json"
    )
    assert report["source_inventory"]["warehouse"]["path"] == "factor_data/warehouse"
    assert report["source_inventory"]["qlib_data"]["path"] == "../qlib_data"
    assert report["source_inventory"]["trials_db"]["path"] == (
        "factor_data/mining/trials.db"
    )
    assert report["source_inventory"]["deep_eval_cache"]["path"] == (
        "factor_data/mining/cache/deep_eval"
    )
    assert "数据源与截止日" in pc.render_markdown(report)


def test_committed_calibration_report_paths_are_relative_posix():
    """仓库内校准报告不得泄漏绝对路径或 Windows 分隔符。"""
    report_path = (
        Path(__file__).resolve().parents[2]
        / "docs"
        / "reports"
        / "portfolio_net_marginal_calibration.json"
    )
    report = json.loads(report_path.read_text(encoding="utf-8"))
    paths = dict(report.get("source_paths") or {})
    for key, value in (report.get("source_inventory") or {}).items():
        if isinstance(value, dict) and isinstance(value.get("path"), str):
            paths[f"source_inventory.{key}"] = value["path"]
    assert paths
    for key, value in paths.items():
        assert "\\" not in value, key
        assert not Path(value).is_absolute(), key
        assert ":" not in value, key
