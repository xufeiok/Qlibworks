"""方向元数据链路护栏测试（2026-12-26）。

背景：
    因子库里只有 10/415 条带方向元数据，导致"三关准入"的边际贡献门必然报
    candidate_direction_missing（fail-closed）。本轮按经济含义给 19 条短名单因子
    补了 logic.expected_direction + logic.direction_source。

覆盖：
    1. 采集链透传：_factor_metadata_fields 必须把 logic.direction_source 提升到
       factor_info["direction_source"]（否则 admitted 条目会被默认标成
       pre_evaluation_metadata，把 unknown_backfill 伪装成预评估先验）；
    2. 库内短名单的方向元数据可被 _factor_direction_metadata 解析；
    3. 方向溯源只能是合法枚举值；
    4. admitted 条目三元组一致性校验会在方向缺失/冲突时报错（fail-closed）。
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

LIB = Path(__file__).resolve().parents[2] / "factor_data" / "factor_library"
SHORTLIST = ("Alpha99", "CORD20", "CORD5", "Alpha46", "Alpha150", "MIN5",
             "Alpha114", "LOW0", "CORR10", "turnover_rate_1m", "Alpha74",
             "Alpha8", "Alpha41", "Alpha1", "volatility_1m", "volume_surge",
             "circ_mv", "debt_to_assets", "Alpha120")


def _load_script_module():
    """加载 scripts/training/factor_screen.py 的模块对象（脚本非包内模块）。"""
    import importlib.util

    path = Path(__file__).resolve().parents[2] / "scripts" / "training" / "factor_screen.py"
    spec = importlib.util.spec_from_file_location("factor_screen_mod", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _library_factors() -> dict:
    """读取因子库全部条目（name → 条目）。"""
    out = {}
    for f in sorted(LIB.glob("*_factors.yaml")):
        data = yaml.safe_load(f.read_text(encoding="utf-8")) or {}
        for item in data.get("factors") or []:
            out[item["name"]] = item
    return out


def test_metadata_fields_lift_logic_direction_source() -> None:
    """采集链要把 logic.direction_source 透传到 direction_source。"""
    mod = _load_script_module()
    fields = mod._factor_metadata_fields({
        "name": "X",
        "logic": {"expected_direction": "negative", "direction_source": "unknown_backfill"},
    })
    assert fields["expected_direction"] == "negative"
    assert fields["direction_source"] == "unknown_backfill"


def test_metadata_fields_default_source_empty() -> None:
    """库里没写 source 时留空，由候选池组装按默认口径处理，不擅自编造。"""
    mod = _load_script_module()
    fields = mod._factor_metadata_fields({"logic": {"expected_direction": "positive"}})
    assert fields["direction_source"] == ""


@pytest.mark.parametrize("name", SHORTLIST)
def test_shortlist_has_direction_metadata(name: str) -> None:
    """19 条短名单都应有可解析的预评估方向与合法溯源。"""
    from qlworks.evaluation.factor_stats import (
        KNOWN_DIRECTION_SOURCES,
        _factor_direction_metadata,
    )

    item = _library_factors().get(name)
    assert item is not None, f"因子库缺少 {name}"
    direction = _factor_direction_metadata(item)
    assert direction in ("positive", "negative"), f"{name} 方向不可解析"
    source = (item.get("logic") or {}).get("direction_source", "")
    assert source in KNOWN_DIRECTION_SOURCES, f"{name} direction_source 非法: {source!r}"


def test_admitted_entry_requires_direction_traceability() -> None:
    """admitted 条目缺方向或方向冲突时必须 fail-closed。"""
    from qlworks.evaluation.factor_stats import _validate_admitted_direction_traceability

    ok = {
        "name": "X", "direction": "negative", "expected_direction": "negative",
        "direction_source": "pre_evaluation_hypothesis",
    }
    assert _validate_admitted_direction_traceability(ok) == ("negative", "pre_evaluation_hypothesis")

    with pytest.raises(ValueError):
        _validate_admitted_direction_traceability({"name": "X", "expected_direction": "positive"})
    with pytest.raises(ValueError):
        _validate_admitted_direction_traceability({**ok, "expected_direction": "positive"})
    with pytest.raises(ValueError):
        _validate_admitted_direction_traceability({**ok, "direction_source": "made_up"})
