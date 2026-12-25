"""配额策略（qlworks.mining.quota_policy）的单元测试。

覆盖：深评批量解析的三条优先级、两池配额的派生与提示、拆池互不挤占。
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

qp = pytest.importorskip("qlworks.mining.quota_policy", reason="需要 qlworks 包可导入")


def test_explicit_limit_wins():
    limit, why = qp.resolve_promote_limit(9, adaptive=True, depths={"deferred": 400})
    assert limit == 9
    assert "显式" in why


def test_adaptive_off_returns_base():
    limit, why = qp.resolve_promote_limit(None, adaptive=False)
    assert limit == qp.DEFAULT_PROMOTE_LIMIT
    assert "默认批量" in why


def test_adaptive_scales_between_bounds():
    low, _ = qp.resolve_promote_limit(
        None, adaptive=True, depths={"deferred": 210, "computed": 0},
        deferred_threshold=200, min_limit=12, max_limit=20,
    )
    high, _ = qp.resolve_promote_limit(
        None, adaptive=True, depths={"deferred": 800, "computed": 200},
        deferred_threshold=200, computed_threshold=50, min_limit=12, max_limit=20,
    )
    assert 12 <= low <= 20
    assert high == 20
    assert low <= high


def test_adaptive_uses_provider_and_swallows_errors():
    limit, why = qp.resolve_promote_limit(
        None, adaptive=True, depths_provider=lambda: {"deferred": 0, "computed": 0},
    )
    assert limit == qp.DEFAULT_PROMOTE_LIMIT

    def boom():
        raise RuntimeError("账本不可读")

    limit2, _ = qp.resolve_promote_limit(None, adaptive=True, depths_provider=boom)
    assert limit2 == qp.DEFAULT_PROMOTE_LIMIT


def test_derive_alpha_quota_matches_throughput():
    alpha, risk, src = qp.derive_alpha_quota(6)
    assert (alpha, risk, src) == (4, 2, "derived_from_promote_limit")
    assert alpha + risk == 6


def test_derive_alpha_quota_explicit_and_floor():
    assert qp.derive_alpha_quota(6, quota=5)[:2] == (5, 2)
    assert qp.derive_alpha_quota(1)[0] == 1        # promote_limit < risk_quota 时保底 1
    assert qp.derive_alpha_quota(6, risk_quota=-3)[1] == 0


def test_pressure_notice_only_when_exceeded():
    assert qp.quota_pressure_notice(4, 2, 6) is None
    assert "超过深评吞吐" in qp.quota_pressure_notice(6, 2, 6)


def test_split_quota_keeps_pools_independent():
    items = [("a", 0.1, 0.3), ("r1", 0.2, 0.5), ("b", 0.15, 0.4), ("r2", 0.3, 0.6)]
    fam = {"a": "quality", "r1": "risk", "b": "momentum_price", "r2": "risk"}
    taken, pools, stats = qp.split_quota(
        items, 1, 1, family_of=lambda x: fam[x[0]],
    )
    assert [x[0] for x in taken] == ["a", "r1"]
    assert [x[0] for x in pools["alpha"]] == ["a"]
    assert [x[0] for x in pools["risk"]] == ["r1"]
    assert stats == {"alpha_pool": 2, "risk_pool": 2, "alpha_take": 1, "risk_take": 1}
