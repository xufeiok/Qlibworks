"""deep_eval 阶段耗时汇总（summarize_timings）的单元测试。

只覆盖纯函数（不加载 qlib）：缺 timings 的条目要剔除、统计口径与最慢排序要稳定。
"""
from __future__ import annotations

import pytest

pytest.importorskip("qlworks.evaluation.deep_eval", reason="需要 qlworks 包可导入")

from qlworks.evaluation.deep_eval import summarize_timings  # noqa: E402


def test_empty_results_return_zero():
    got = summarize_timings([])
    assert got["n"] == 0
    assert got["avg_total_s"] == 0.0
    assert got["slowest"] == []


def test_skips_entries_without_timings():
    got = summarize_timings([
        {"name": "a", "timings": {"load": 10.0, "eval": 20.0, "other": 1.0, "total": 31.0}},
        {"name": "b"},  # 历史结果或异常路径：无 timings
    ])
    assert got["n"] == 1
    assert got["total_s"] == 31.0
    assert got["avg"] == {"load": 10.0, "eval": 20.0, "other": 1.0}


def test_average_and_slowest_order():
    got = summarize_timings([
        {"name": "fast", "timings": {"load": 2.0, "eval": 8.0, "other": 0.0, "total": 10.0}},
        {"name": "slow", "timings": {"load": 20.0, "eval": 100.0, "other": 0.0, "total": 120.0}},
    ])
    assert got["n"] == 2
    assert got["avg_total_s"] == 65.0
    assert got["avg"]["eval"] == 54.0
    assert [x[0] for x in got["slowest"]][0] == "slow"


def test_slowest_limited_to_three():
    rows = [
        {"name": f"f{i}", "timings": {"load": 1.0, "eval": 1.0, "other": 0.0, "total": float(i)}}
        for i in range(1, 6)
    ]
    got = summarize_timings(rows)
    assert len(got["slowest"]) == 3
    assert [x[0] for x in got["slowest"]] == ["f5", "f4", "f3"]
