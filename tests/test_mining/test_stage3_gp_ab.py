"""阶段 3：最小多目标 GP、谱系、账本与公平 A/B 测试。"""

from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd
import pytest


def test_pareto_fronts_respect_directions_and_domestic_order():
    """Pareto 分层必须正确处理最大化/最小化方向与非支配占优。"""
    from qlworks.mining.gp_search import pareto_fronts

    metrics = [
        {"icir": 2.0, "dsr": 0.90, "net_marginal": 0.02, "redundancy": 0.10, "complexity": 4.0},
        {"icir": 1.0, "dsr": 0.80, "net_marginal": 0.01, "redundancy": 0.20, "complexity": 5.0},
        {"icir": 2.5, "dsr": 0.70, "net_marginal": 0.03, "redundancy": 0.30, "complexity": 8.0},
        {"icir": 1.5, "dsr": 0.95, "net_marginal": 0.005, "redundancy": 0.05, "complexity": 3.0},
    ]
    fronts = pareto_fronts(metrics)
    assert len(fronts) == 2
    assert set(fronts[0]) == {0, 2, 3}
    assert fronts[1] == [1]


def _fitness(node) -> dict:
    """确定性合成目标，不依赖真实行情。"""
    from qlworks.mining import grammar as G

    expr = G.to_qlib(node)
    digest = hashlib.sha1(expr.encode("utf-8")).digest()
    signal = int.from_bytes(digest[:2], "big") / 65535.0
    _depth, n_nodes = G.complexity(node)
    return {
        "icir": 0.2 + signal,
        "dsr": 0.45 + 0.5 * signal,
        "net_marginal": 0.002 + 0.02 * signal,
        "redundancy": 0.05 + 0.35 * (1.0 - signal),
        "complexity": float(n_nodes),
    }


def _window_constraints_ok(node, windows) -> bool:
    from qlworks.mining import operator_spec as OS

    if not node.op:
        return True
    spec = OS.get_operator_spec(node.op)
    if spec is not None and spec.window_arg is not None:
        arg = node.args[spec.window_arg]
        if arg.const is None or int(arg.const) not in set(windows):
            return False
    return all(_window_constraints_ok(child, windows) for child in node.args)


def test_gp_search_keeps_constraints_lineage_elites_and_ledger(tmp_path):
    """GP 必须保持语法/字段/窗口约束、可追踪 parent_ids 与精英保留。"""
    from qlworks.mining import grammar as G
    from qlworks.mining.generator import Generator
    from qlworks.mining.gp_search import run_gp_search
    from qlworks.mining.ledger import Ledger

    gen = Generator(fields=["$close", "$volume"], windows=(5, 10), max_depth=4, max_nodes=10)
    ledger = Ledger(str(tmp_path / "trials.db"))
    result = run_gp_search(
        generator=gen,
        population_size=12,
        generations=3,
        elite_size=3,
        mutation_rate=0.75,
        crossover_rate=0.25,
        seed=7,
        fitness_fn=_fitness,
        ledger=ledger,
        record_ledger=True,
        family="momentum_price",
        horizon=5,
        panel_version="synthetic_p1",
        identity_context={"universe_version": "synthetic_universe_v1"},
    )
    assert len(result["final_individuals"]) == 12
    assert result["spec_fingerprint"]
    assert len(result["history"]) == 3

    all_ids: set[str] = set()
    fingerprints_per_gen = []
    for gen_idx, snapshot in enumerate(result["history"]):
        individuals = snapshot["individuals"]
        assert len(individuals) == 12
        fps = {ind.fingerprint for ind in individuals}
        fingerprints_per_gen.append(fps)
        for ind in individuals:
            assert G.validate(ind.node) == []
            depth, nodes = G.complexity(ind.node)
            assert depth <= gen.max_depth
            assert nodes <= gen.max_nodes
            assert G.fields_of(ind.node) <= set(gen.fields)
            assert _window_constraints_ok(ind.node, gen.windows)
            assert set(ind.metrics) >= {
                "icir", "dsr", "net_marginal", "redundancy", "complexity"
            }
            assert np.isfinite(ind.metrics["dsr"])
            if ind.origin != "init":
                assert ind.parent_ids
                assert set(ind.parent_ids) <= all_ids
            all_ids.add(ind.individual_id)

    # 精英节点原样进入下一代，且保持非空 parent_ids。
    elites0 = result["history"][0]["elites"]
    assert elites0
    gen1_elites = [ind for ind in result["history"][1]["individuals"] if ind.origin == "elite"]
    assert gen1_elites
    assert {ind.fingerprint for ind in gen1_elites} <= {ind.fingerprint for ind in elites0}
    assert all(ind.parent_ids for ind in gen1_elites)
    assert fingerprints_per_gen[0] != fingerprints_per_gen[1]

    rows = ledger.conn.execute(
        "SELECT fingerprint, engine, parent_ids, identity_json FROM trials WHERE engine = 'gp'"
    ).fetchall()
    assert len(rows) >= 1
    assert all(r["engine"] == "gp" for r in rows)
    assert any(r["parent_ids"] for r in rows)
    ledger.close()


def _ab_panel_and_label():
    """构造有横截面持续信号的小面板，供公平 A/B 复用。"""
    rng = np.random.default_rng(91)
    dates = pd.bdate_range("2020-01-02", periods=80)
    stocks = [f"S{i:02d}" for i in range(24)]
    alpha = np.linspace(-1.0, 1.0, len(stocks))
    close = np.exp(np.cumsum(0.004 * alpha[None, :] + rng.normal(0, 0.003, (len(dates), len(stocks))), axis=0)) * 10.0
    volume = np.exp(rng.normal(15.0, 0.2, close.shape))
    amount = close * volume
    label = 0.01 * np.tile(alpha, (len(dates), 1)) + rng.normal(0, 0.002, close.shape)
    panel = {
        "$close": pd.DataFrame(close, index=dates, columns=stocks),
        "$volume": pd.DataFrame(volume, index=dates, columns=stocks),
        "$amount": pd.DataFrame(amount, index=dates, columns=stocks),
    }
    label_s = pd.Series(label.T.reshape(-1), index=pd.MultiIndex.from_product(
        [stocks, dates], names=["instrument", "datetime"]
    ), name="LABEL_1D").sort_index()
    return panel, label_s


def test_fair_ab_same_budget_and_no_gp_superiority_claim():
    """GP/随机/模板必须同面板同预算比较，且离线结果不得宣称 GP 优越。"""
    from qlworks.mining.experiment_ab import run_fair_ab

    panel, label = _ab_panel_and_label()
    times = iter(np.linspace(0.0, 10.0, 1000))
    result = run_fair_ab(
        panel,
        label,
        n_candidates=6,
        deep_eval_budget=3,
        seeds=(7, 11),
        cost_bps=25.0,
        top_k=3,
        max_generations=2,
        population_size=8,
        clock=lambda: next(times),
    )
    for key in (
        "same_panel", "same_seeds", "same_candidate_budget", "same_deep_eval_budget"
    ):
        assert result["fairness"][key] is True
    assert set(result["strategies"]) >= {"gp", "random", "template"}
    baseline = None
    for name in ("gp", "random", "template"):
        stats = result["strategies"][name]
        assert stats["n_candidates_per_seed"] == 6
        assert stats["deep_eval_budget_per_seed"] == 3
        assert 0.0 <= stats["valid_admission_rate"] <= 1.0
        assert stats["diversity"]["unique_ratio"] >= 0.0
        assert "pbo" in stats
        assert "portfolio_net_marginal" in stats
        assert stats["compute_cost"]["evaluations"] >= 6 * 2
        assert stats["compute_cost"]["seconds"] >= 0.0
        if baseline is None:
            baseline = stats
        assert stats["n_candidates_total"] == stats["n_candidates_per_seed"] * 2
    assert result["claims"]["gp_superior"] is False
    assert result["claims"]["scope"] == "offline_synthetic_ab"
    assert result["fairness"]["panel_digest"]

    with pytest.raises(ValueError, match="deep_eval_budget"):
        run_fair_ab(
            panel,
            label,
            n_candidates=4,
            deep_eval_budget=5,
            seeds=(7,),
        )
