"""因子自动化挖掘优化回归测试。

覆盖深评时间隔离、标签周期传递、行业市值中性化、20 日 L2 口径、
DSR 单位、risk 网关、账本分组过滤、fail-closed 和日批衔接。
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import yaml


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))


def _load_script(module_name: str, rel_path: str):
    """按路径加载 scripts 下的独立脚本模块。"""
    spec = importlib.util.spec_from_file_location(module_name, ROOT / rel_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def mine_factors_mod():
    return _load_script("test_mine_factors_module", "scripts/mining/mine_factors.py")


@pytest.fixture(scope="module")
def promote_mod():
    return _load_script("test_promote_module", "scripts/mining/promote_pending.py")


@pytest.fixture(scope="module")
def run_daily_mod():
    return _load_script("test_run_daily_module", "scripts/mining/run_daily.py")


def _make_lite_eval(dates, cols, label_values, *, horizon: int = 5):
    """构造不依赖 Qlib 的 LiteEval，用于纯内存指标测试。"""
    from qlworks.mining.lite_eval import LiteEval

    ev = LiteEval(n_instruments=len(cols), start="2020-01-01", end="2020-12-31")
    label = pd.DataFrame(label_values, index=dates, columns=cols, dtype=float)
    ev.panel = {}
    ev._dates = pd.DatetimeIndex(dates)
    ev._label_wide = label
    ev._label_wide_cache = {horizon: label}
    ev._active_horizon = horizon
    ev._prepared = True
    return ev


def test_deep_eval_window_clamps_mining_and_admission():
    """M_ 挖掘因子与准入模式只能使用 2023-01-01 之前的数据。"""
    from qlworks.pipeline_config import resolve_admission_eval_window

    start, end = resolve_admission_eval_window(
        "2020-01-01", "2025-12-31", has_mining_candidate=True, admit=False
    )
    assert (start, end) == ("2020-01-01", "2022-12-31")

    start2, end2 = resolve_admission_eval_window(
        "2020-01-01", "2025-12-31", has_mining_candidate=False, admit=True
    )
    assert (start2, end2) == ("2020-01-01", "2022-12-31")

    start3, end3 = resolve_admission_eval_window(
        "2020-01-01", "2025-12-31", has_mining_candidate=False, admit=False
    )
    assert (start3, end3) == ("2020-01-01", "2025-12-31")
    with pytest.raises(ValueError):
        resolve_admission_eval_window(
            "2024-01-01", "2025-12-31", has_mining_candidate=True, admit=False
        )


def test_find_factor_in_library_preserves_label_horizon(tmp_path):
    """从 mining_queue 读取定义时必须保留 label_horizon。"""
    from qlworks.mining.bridge import load_queue_factor

    mining_dir = tmp_path / "factor_data" / "mining"
    mining_dir.mkdir(parents=True)
    payload = {
        "strategy_name": "mining_queue",
        "factors": [
            {
                "name": "M_TEST0001",
                "expression": {"qlib": "Mean($roe, 20)"},
                "category": "自动挖掘-quality",
                "mining_meta": {"fingerprint": "test0001", "label_horizon": 20},
            }
        ],
    }
    (mining_dir / "mining_queue.yaml").write_text(
        yaml.safe_dump(payload, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )

    info = load_queue_factor("M_TEST0001", mining_dir=mining_dir)
    assert info is not None
    assert info["label_horizon"] == 20
    assert info["mining_meta"]["label_horizon"] == 20


def test_deep_eval_builds_label_spec_for_horizon():
    """深评应按因子 horizon 构造对应标签表达式与名称。"""
    from qlworks.evaluation.deep_eval import build_label_spec

    expr, name = build_label_spec(20)
    assert expr == "Ref($close, -20) / Ref($open, -1) - 1"
    assert name == "LABEL_20D"


def test_orthogonalize_removes_industry_and_size_exposure():
    """行业去均值后再对行业内市值残差回归，不得回流行业暴露。"""
    from qlworks.mining.lite_eval import LiteEval

    dates = pd.date_range("2020-01-02", periods=3, freq="B")
    cols = [f"S{i:02d}" for i in range(20)]
    industry = np.tile([0.0] * 10 + [1.0] * 10, (len(dates), 1))
    within = np.tile(
        np.r_[np.linspace(-1.0, 1.0, 10), np.linspace(-1.0, 1.0, 10)],
        (len(dates), 1),
    )
    log_mv = np.tile(
        np.r_[np.linspace(-1.0, 1.0, 10) - 5.0, np.linspace(-1.0, 1.0, 10) + 5.0],
        (len(dates), 1),
    )
    rng = np.random.default_rng(7)
    factor = 1.5 * log_mv + rng.normal(0.0, 0.03, log_mv.shape)

    frames = lambda arr: pd.DataFrame(arr, index=dates, columns=cols)
    ev = LiteEval(n_instruments=20, start="2020-01-01", end="2020-12-31")
    ev.panel = {
        "$sw_l1": frames(industry),
        "$circ_mv": frames(np.exp(log_mv)),
        "$close": frames(np.full_like(log_mv, 10.0)),
    }
    ev._dates = dates
    ev._label_wide = frames(np.zeros_like(log_mv))
    ev._prepared = True

    residual = ev.orthogonalize({"x": frames(factor)})["x"]
    ind_mean = residual.T.groupby(industry[0].astype(int)).mean().T
    assert np.nanmax(np.abs(ind_mean.to_numpy())) < 1e-10

    m1 = pd.DataFrame(within, index=dates, columns=cols)
    for dt in dates:
        corr = np.corrcoef(
            residual.loc[dt].to_numpy(float), m1.loc[dt].to_numpy(float)
        )[0, 1]
        assert abs(corr) < 1e-10


def test_metrics_from_wide_uses_horizon_stride_for_l2():
    """20 日标签的 L2 年化必须按 252/20 计算，而不是按 5 日。"""
    dates = pd.date_range("2020-01-02", periods=800, freq="B")
    cols = [f"S{i:02d}" for i in range(20)]
    y = np.full((len(dates), len(cols)), 0.01, dtype=float)
    y[:, :4] = 0.0
    y[:, -4:] = 0.02
    ev = _make_lite_eval(dates, cols, y, horizon=20)
    factor = np.tile(np.arange(20, dtype=float), (len(dates), 1))
    xw = pd.DataFrame(factor, index=dates, columns=cols)

    metrics, _weekly = ev.metrics_from_wide(
        {"x": xw}, horizon=20, indmv_names=[]
    )
    annual = float(metrics.loc["x", "ls_net_annual"])
    assert 0.20 < annual < 0.30


def test_pit_sample_includes_early_delisted_and_late_listed():
    """多时点抽样应同时覆盖早期退市与后期上市股票，避免幸存者偏差。"""
    from qlworks.mining.lite_eval import select_pit_sample

    periods = [
        ("A", "2010-01-01", "2014-12-31"),
        ("B", "2010-01-01", "9999-12-31"),
        ("C", "2015-01-01", "9999-12-31"),
        ("D", "2017-01-01", "9999-12-31"),
    ]
    snapshots = [
        pd.Series({"A": 10.0, "B": 20.0}),
        pd.Series({"B": 20.0, "C": 30.0}),
        pd.Series({"C": 30.0, "D": 40.0}),
    ]
    picked = select_pit_sample(periods, snapshots, n=6, seed=7)
    assert set(picked) == {"a", "b", "c", "d"}


def test_metrics_from_wide_marks_failed_trade_gate(monkeypatch):
    """可交易性指标计算失败时必须输出 fail-closed 标记。"""
    dates = pd.date_range("2020-01-02", periods=30, freq="B")
    cols = ["S1", "S2", "S3", "S4", "S5"]
    rng = np.random.default_rng(1)
    values = rng.normal(size=(len(dates), len(cols)))
    ev = _make_lite_eval(dates, cols, values, horizon=5)
    xw = pd.DataFrame(values, index=dates, columns=cols)

    def _boom(*_args, **_kwargs):
        raise RuntimeError("trade metric failed")

    monkeypatch.setattr(ev, "_trade_metrics_wide", _boom)
    metrics, _weekly = ev.metrics_from_wide(
        {"x": xw}, horizon=5, indmv_names=[]
    )
    assert "trade_ok" in metrics.columns
    assert bool(metrics.loc["x", "trade_ok"]) is False


def test_dsr_uses_weekly_icir_without_scaling(mine_factors_mod):
    """DSR 应直接使用周频未年化 ICIR，不能再除以 sqrt(52)。"""
    from qlworks.mining.overfit import deflated_sharpe

    got = mine_factors_mod._dsr_from_weekly_icir(0.50, 50, 0.12, 632)
    expected = deflated_sharpe(0.50, 50, 0.12, 632)
    assert got == pytest.approx(expected)


def test_risk_fast_gate_bypasses_ic_requirements(mine_factors_mod):
    """risk 家族快筛只检查数据可用性，不要求 IC/ICIR。"""
    row = {"coverage": 0.95, "nunique": 60, "ic": None, "icir": None}
    assert mine_factors_mod._risk_fast_gate(row, min_coverage=0.85) is True
    assert mine_factors_mod._risk_fast_gate(
        {"coverage": 0.50, "nunique": 60}, min_coverage=0.85
    ) is False


def test_ledger_filters_series_by_horizon_and_panel_version(tmp_path):
    """N_eff/PBO 读取的 IC 序列必须可按 horizon 与 panel_version 隔离。"""
    from qlworks.mining.ledger import Ledger, TrialRecord

    led = Ledger(str(tmp_path / "trials.db"))
    rng = np.random.default_rng(11)
    for i in range(25):
        led.record(
            TrialRecord(
                fingerprint=f"q20_{i:02d}",
                expr_qlib="$roe",
                family="quality",
                ic_weekly=rng.normal(size=30),
                horizon=20,
                panel_version="panel_a",
                verdict="deferred",
            ),
            commit=False,
        )
    for i in range(3):
        led.record(
            TrialRecord(
                fingerprint=f"m05_{i:02d}",
                expr_qlib="$close",
                family="momentum_price",
                ic_weekly=rng.normal(size=30),
                horizon=5,
                panel_version="panel_b",
                verdict="deferred",
            ),
            commit=False,
        )
    led.flush()

    series_a = led._load_ic_matrix(horizon=20, panel_version="panel_a")
    series_b = led._load_ic_matrix(horizon=5, panel_version="panel_b")
    assert len(series_a) == 25
    assert len(series_b) == 3
    led.close()


def test_pbo_series_filter_uses_single_family_and_horizon(tmp_path, mine_factors_mod):
    """PBO 不能把 auto 批次里的多个家族混进同一矩阵。"""
    from qlworks.mining.ledger import Ledger, TrialRecord

    led = Ledger(str(tmp_path / "trials.db"))
    rng = np.random.default_rng(19)
    for fam, horizon, n in (("quality", 20, 4), ("momentum_price", 5, 4)):
        for i in range(n):
            led.record(
                TrialRecord(
                    fingerprint=f"{fam}_{i}",
                    expr_qlib="$close",
                    family=fam,
                    ic_weekly=rng.normal(size=60),
                    horizon=horizon,
                    panel_version="p1",
                    verdict="deferred",
                ),
                commit=False,
            )
    led.flush()
    series = mine_factors_mod._load_pbo_series(
        led, family="quality", horizon=20, panel_version="p1", limit=60
    )
    assert len(series) == 4
    led.close()


def test_promote_command_uses_single_factor_screen_mode(promote_mod, monkeypatch):
    """promote_pending 不能同时传递互斥的 --deep-eval 与 --admit。"""
    monkeypatch.setattr(promote_mod, "QUEUE_JSON", ROOT / "factor_data" / "mining" / "deep_eval_queue.json")
    args = SimpleNamespace(admit=True, walk_forward=False)
    cmd = promote_mod._build_factor_screen_cmd(args)
    assert "--admit" in cmd
    assert "--deep-eval" not in cmd

    args2 = SimpleNamespace(admit=False, walk_forward=True)
    cmd2 = promote_mod._build_factor_screen_cmd(args2)
    assert "--deep-eval" in cmd2
    assert "--admit" not in cmd2
    assert "--walk-forward" in cmd2


def test_promote_backlog_prioritizes_weak_families_and_quality(promote_mod):
    """积压预处理应优先补薄弱家族，并在同家族内按快筛质量排序。"""
    rows = [
        {
            "trial_id": 1,
            "fingerprint": "mom_old",
            "family": "momentum_price",
            "ic_mean": -0.08,
            "icir": -0.9,
            "win_rate": 0.7,
            "coverage": 1.0,
            "gate_json": json.dumps({"quota_rank": 1}),
        },
        {
            "trial_id": 2,
            "fingerprint": "quality_low",
            "family": "quality",
            "ic_mean": 0.011,
            "icir": 0.25,
            "win_rate": 0.52,
            "coverage": 0.8,
            "gate_json": "{}",
        },
        {
            "trial_id": 3,
            "fingerprint": "quality_high",
            "family": "quality",
            "ic_mean": 0.03,
            "icir": 0.8,
            "win_rate": 0.65,
            "coverage": 0.98,
            "gate_json": json.dumps({"quota_rank": 2}),
        },
        {
            "trial_id": 4,
            "fingerprint": "value_mid",
            "family": "value",
            "ic_mean": 0.02,
            "icir": 0.5,
            "win_rate": 0.6,
            "coverage": 0.9,
            "gate_json": "{}",
        },
        {
            "trial_id": 5,
            "fingerprint": "risk_mid",
            "family": "risk",
            "ic_mean": -0.01,
            "icir": -0.3,
            "win_rate": 0.55,
            "coverage": 0.85,
            "gate_json": "{}",
        },
    ]

    ranked = promote_mod._rank_queue_rows(rows)
    assert [r["fingerprint"] for r in ranked] == [
        "quality_high",
        "value_mid",
        "risk_mid",
        "mom_old",
        "quality_low",
    ]


def test_run_daily_ignores_previous_summary(run_daily_mod, tmp_path, monkeypatch):
    """当前日批必须只报告本轮新产生的摘要，不能回指旧批次。"""
    monkeypatch.setattr(run_daily_mod, "MINING_DIR", tmp_path)
    old = tmp_path / "mine_summary_20260101_000000.json"
    new = tmp_path / "mine_summary_20260102_000000.json"
    old.write_text("{}", encoding="utf-8")
    new.write_text("{}", encoding="utf-8")

    assert run_daily_mod._latest_summary(exclude={str(old)}) == str(new)
    assert run_daily_mod._latest_summary(exclude={str(old), str(new)}) is None


def test_generator_exposes_skew_kurt_and_cov():
    """生成器应覆盖 grammar 已支持的 Skew、Kurt 和 Cov 算子。"""
    from qlworks.mining import generator as gen_mod

    gen = gen_mod.Generator(fields=["$close"], windows=[20])
    level1_ops = {n.op for n in gen._level1() if n.op}
    assert {"Skew", "Kurt"}.issubset(level1_ops)
    assert "Cov" in gen_mod._PAIR_OPS


def test_warehouse_expression_fps_prefilter_canonical_duplicates(tmp_path, mine_factors_mod):
    """warehouse 已有表达式应在生成阶段前置去重，且容忍坏元数据。"""
    from qlworks.mining import grammar as G
    from qlworks.mining.generator import Generator

    warehouse = tmp_path / "warehouse"

    def write_meta(name: str, text: str) -> None:
        factor_dir = warehouse / name
        factor_dir.mkdir(parents=True)
        (factor_dir / "meta.json").write_text(text, encoding="utf-8")

    write_meta("A", '{"expression": {"qlib": "$open + $close"}}')
    write_meta("B", '{"expression": {"qlib": "$close + $open"}}')
    write_meta("C", '{"expression": {"qlib": "Ref($close, -1)"}}')
    write_meta("D", '{"expression": {}}')
    write_meta("E", "{bad json")

    fps, stats = mine_factors_mod._load_warehouse_expression_fps(warehouse)
    expected = G.fingerprint(G.parse("$open + $close"))

    assert fps == {expected}
    assert stats == {
        "meta_files": 5,
        "with_qlib": 3,
        "parsed": 3,
        "valid_expressions": 2,
        "unusable": 2,
    }

    existing = {"ledger_only"} | fps
    gen = Generator(fields=["$open", "$close"], windows=[20])
    nodes = [
        node for node in gen.enumerate_universe(max_exprs=2000)
        if G.fingerprint(node) not in existing
    ]
    assert expected not in {G.fingerprint(node) for node in nodes}


def test_bridge_upsert_does_not_reactivate_retired(tmp_path):
    """默认 upsert 不得把已退役因子重新标成 admitted。"""
    from qlworks.mining import bridge

    path = tmp_path / "mining_admitted.yaml"
    base = {
        "strategy_name": "mining_admitted",
        "factors": [{
            "name": "M_RETIRED",
            "status": "retired",
            "expression": {"qlib": "$close"},
            "mining_meta": {"fingerprint": "retired"},
        }],
    }
    path.write_text(yaml.safe_dump(base, allow_unicode=True, sort_keys=False), encoding="utf-8")
    entry = {
        "name": "M_RETIRED",
        "expression": {"qlib": "$close"},
        "mining_meta": {"fingerprint": "retired", "label_horizon": 5},
    }
    bridge.upsert_admitted([entry], path=str(path))
    saved = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert saved["factors"][0]["status"] == "retired"


def test_run_daily_lock_is_exclusive_and_released(run_daily_mod, tmp_path, monkeypatch):
    """运行锁使用原子创建，且只由持有者释放。"""
    lock = tmp_path / "run.lock"
    monkeypatch.setattr(run_daily_mod, "RUNS_DIR", tmp_path)
    monkeypatch.setattr(run_daily_mod, "LOCK_FILE", lock)
    monkeypatch.setattr(run_daily_mod, "_LOCK_TOKEN", None)
    assert run_daily_mod._lock_ok(False) is True
    assert run_daily_mod._lock_ok(False) is False
    run_daily_mod._release_lock()
    assert not lock.exists()
