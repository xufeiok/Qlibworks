"""阶段 2 优化回归：PBO 诊断标记与 GP 选种质量优先。

覆盖：
1) PBO 在高度共线、触边饱和两种情形下的诊断标记，避免 0/1 被当成稳健证据；
2) PBO 按列去均值口径可用且不改变旧口径默认行为；
3) 准入门"最短板比率"的边界（不可评估、缺 DSR）；
4) GP 选种在 Pareto 层内质量优先、未传评估器时退化为拥挤距离优先。
"""

import math

import numpy as np
import pytest

from qlworks.mining import experiment_ab as EA
from qlworks.mining import grammar as G
from qlworks.mining.gp_search import GPIndividual
from qlworks.mining.overfit import pbo


def test_pbo_flags_collinear_as_degenerate():
    """完全共线的两列 IC 序列应被标记为退化，且给出 note。"""
    rng = np.random.default_rng(3)
    base = rng.normal(0.0, 0.1, 260)
    mat = np.column_stack([base, base, base * 0.999])
    res = pbo(mat)
    assert res["avg_pair_corr"] > 0.9
    assert res["degenerate"] is True
    assert "退化" in res["note"]


def test_pbo_flags_boundary_as_saturated():
    """列间均值差异远大于抽样误差时，PBO 触边应被标记为饱和。"""
    rng = np.random.default_rng(5)
    strong = 0.10 + rng.normal(0.0, 0.02, 260)
    weak = rng.normal(0.0, 0.02, (260, 3))
    res = pbo(np.column_stack([strong, weak]))
    assert res["pbo"] <= 1e-12
    assert res["saturated"] is True
    assert res["n_splits"] > 0


def test_pbo_noise_is_not_saturated():
    """纯噪声矩阵不应被判为饱和或退化（实现保留区分力的证据）。"""
    rng = np.random.default_rng(7)
    res = pbo(rng.normal(0.0, 0.2, (260, 8)))
    assert 0.1 < res["pbo"] < 0.9
    assert res["saturated"] is False
    assert res["degenerate"] is False


def test_pbo_demean_keeps_legacy_default():
    """默认口径不变；去均值口径可算出有限值并标记 demeaned。"""
    rng = np.random.default_rng(11)
    mat = rng.normal(0.05, 0.15, (260, 6)) + np.linspace(0.0, 0.02, 6)
    legacy = pbo(mat)
    demeaned = pbo(mat, demean=True)
    assert math.isfinite(legacy["pbo"]) and legacy["demeaned"] is False
    assert math.isfinite(demeaned["pbo"]) and demeaned["demeaned"] is True


def test_gate_short_board_boundaries():
    """最短板比率：正常取最小倍数，错误节点与缺失 DSR 返回 -inf。"""
    spec = EA.FairABSpec()
    raw_ok = {"ic": 0.06, "icir": 0.50, "dsr": 0.75, "dsr_valid": True, "error": None}
    # |IC| 相对 min_ic=0.02 为 3 倍，|ICIR| 相对 0.20 为 2.5 倍；DSR 只作硬底线不进 min
    assert EA._gate_short_board(raw_ok, spec) == pytest.approx(2.5)
    assert math.isinf(EA._gate_short_board({"error": "boom"}, spec))
    assert EA._gate_short_board(raw_ok, spec) < math.inf
    assert math.isinf(
        EA._gate_short_board({"ic": 0.05, "icir": 0.5, "dsr": None, "dsr_valid": False}, spec)
    )


class _FakeEvaluator:
    """按指纹返回预置 raw 结果的假评估器，用于选种排序测试。"""

    def __init__(self, raws: dict[str, dict]) -> None:
        self._raws = raws

    def raw(self, node, *, role: str = "search") -> dict:
        return self._raws[G.fingerprint(node)]


def _individual(node, metrics, name):
    return GPIndividual(
        individual_id=name,
        generation=0,
        node=node,
        fingerprint=G.fingerprint(node),
        parent_ids=(),
        origin="test",
        metrics=metrics,
    )


def test_select_gp_nodes_prefers_admittable():
    """同一 Pareto 层内，质量优先应把三门都过线的个体排在前面。"""
    spec = EA.FairABSpec()
    good = G.parse("Mean($close, 5)")
    weak = G.parse("Std($close, 10)")
    mid = G.parse("Mean($close, 20)")
    same_metrics = {"icir": 0.3, "dsr": 0.6, "net_marginal": 0.01,
                    "redundancy": 0.2, "complexity": 3.0}
    individuals = [
        _individual(weak, same_metrics, "w"),
        _individual(good, same_metrics, "g"),
        _individual(mid, same_metrics, "m"),
    ]
    result = {"final_individuals": individuals}
    ev = _FakeEvaluator({
        G.fingerprint(weak): {"ic": 0.021, "icir": 0.21, "dsr": 0.51,
                              "dsr_valid": True, "error": None},
        G.fingerprint(good): {"ic": 0.080, "icir": 0.60, "dsr": 0.90,
                              "dsr_valid": True, "error": None},
        G.fingerprint(mid): {"ic": 0.030, "icir": 0.30, "dsr": 0.70,
                             "dsr_valid": True, "error": None},
    })
    nodes = EA._select_gp_nodes(result, 2, spec, ev)
    assert nodes[0] == good
    assert nodes[1] == mid


def test_select_gp_nodes_falls_back_to_crowding():
    """未传评估器时保持旧行为：可正常取数且不抛异常。"""
    spec = None
    node_a = G.parse("Mean($close, 5)")
    node_b = G.parse("Std($close, 10)")
    metrics_a = {"icir": 0.3, "dsr": 0.6, "net_marginal": 0.01,
                 "redundancy": 0.2, "complexity": 3.0}
    metrics_b = {"icir": 0.1, "dsr": 0.4, "net_marginal": 0.02,
                 "redundancy": 0.5, "complexity": 2.0}
    result = {
        "final_individuals": [
            _individual(node_a, metrics_a, "a"),
            _individual(node_b, metrics_b, "b"),
        ]
    }
    nodes = EA._select_gp_nodes(result, 2, spec)
    assert len(nodes) == 2


def _deep_rec(fingerprint, ic, icir, dsr, net=0.02, error=None):
    """构造一条深评记录，供准入裁决测试使用。"""
    return {
        "fingerprint": fingerprint,
        "ic": ic,
        "icir": icir,
        "dsr": dsr,
        "dsr_valid": dsr is not None,
        "net_marginal": net,
        "error": error,
    }


def test_apply_admission_absolute_matches_legacy():
    """absolute 口径与旧逻辑一致：四条绝对阈值全过才准入。"""
    spec = EA.FairABSpec()
    recs = EA._mark_deep_records([
        _deep_rec("a", 0.06, 0.50, 0.75),
        _deep_rec("b", 0.019, 0.50, 0.75),
        _deep_rec("c", 0.06, 0.50, 0.40),
        _deep_rec("d", 0.06, 0.50, 0.75, net=0.0),
    ], spec)
    admitted = EA._apply_admission(recs, spec)
    assert admitted == ["a"]


def test_apply_admission_quantile_takes_top_slice():
    """quantile 口径按最短板比率取前 ceil(q*n) 条，且必须过可交易底线。"""
    spec = EA.FairABSpec(admission_mode="quantile", admission_quantile=0.5)
    recs = EA._mark_deep_records([
        _deep_rec("strong", 0.10, 0.60, 0.90),
        _deep_rec("mid", 0.04, 0.30, 0.60),
        _deep_rec("weak", 0.021, 0.21, 0.51),
        _deep_rec("untradable", 0.10, 0.60, 0.90, net=-0.01),
    ], spec)
    admitted = EA._apply_admission(recs, spec)
    # 4 条记录 q=0.5 取 2 条：untradable 被可交易底线剔除，故准入 strong + mid
    assert admitted == ["strong", "mid"]
    assert all(rec["admitted"] == (rec["fingerprint"] in admitted) for rec in recs)


def test_apply_admission_quantile_is_stricter_than_absolute():
    """同一批记录下，quantile 准入数不超过 absolute，体现"门不再形同虚设"。"""
    raw = [_deep_rec(f"f{i}", 0.05 + 0.001 * i, 0.30 + 0.01 * i, 0.60) for i in range(10)]
    spec_abs = EA.FairABSpec()
    spec_q = EA.FairABSpec(admission_mode="quantile", admission_quantile=0.10)
    rec_abs = EA._mark_deep_records(raw, spec_abs)
    rec_q = EA._mark_deep_records(raw, spec_q)
    n_abs = len(EA._apply_admission(rec_abs, spec_abs))
    n_q = len(EA._apply_admission(rec_q, spec_q))
    assert n_abs == 10
    assert n_q == 1


def test_fair_ab_spec_rejects_bad_admission():
    """非法准入口径/分位必须 fail-closed。"""
    with pytest.raises(ValueError):
        EA.FairABSpec(admission_mode="percentile")
    with pytest.raises(ValueError):
        EA.FairABSpec(admission_quantile=0.0)
