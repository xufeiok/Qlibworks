"""因子库去重护栏：确保家族 YAML 之间不再出现重复导入，并锁定 archive 不参与加载。

背景（2026-12-25）：
    momentum_price_factors.yaml 曾把 archive/gtja191_factor_dictionary.yaml 的 191 条
    Alpha 全量复制进来，其中 187 条与留档版同名同式（另有 Alpha7 与 Alpha1 完全同式，
    属真正的自身重复，已剔除）。archive 目录不参与加载，因此这 187 条是唯一活跃副本，
    不能删除；但必须防止"再次把 archive 移回顶层"或"再复制一遍"造成静默重复。

测试口径：
    1. 家族文件之间（momentum/quality/value/growth/risk/other/sentiment）无同名条目；
       mining_admitted*.yaml 为只增不删的入池存档，允许与家族文件重复，不在此约束内。
    2. momentum_price_factors 内部无同名、无异名同式。
    3. FactorLibraryManager.list_strategies 不返回 archive 下的文件。
    4. 已剔除的 Alpha7 不再存在，Alpha1 仍在。
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

pytest.importorskip("tabulate")

from qlworks.factors.manager import FactorLibraryManager  # noqa: E402

LIB = Path(__file__).resolve().parents[2] / "factor_data" / "factor_library"
FAMILY_FILES = (
    "momentum_price_factors.yaml",
    "quality_factors.yaml",
    "value_factors.yaml",
    "risk_factors.yaml",
    "other_factors.yaml",
    "sentiment_factors.yaml",
)


def _load(name: str) -> list[dict]:
    """读取家族 YAML 的 factors 列表；文件缺失时跳过。"""
    path = LIB / name
    if not path.exists():
        pytest.skip(f"{name} 不存在")
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return data.get("factors") or []


def _norm_expr(item: dict) -> str:
    """归一化表达式：取 qlib 段并去掉全部空白，用于判定"同式"。"""
    expr = item.get("expression")
    if isinstance(expr, dict):
        expr = expr.get("qlib") or expr.get("sql") or ""
    return re.sub(r"\s+", "", str(expr))


def test_no_cross_file_same_name():
    """家族文件之间不得出现同名条目（同名会被加载器静默跳过，掩盖真实覆盖缺口）。"""
    seen: dict[str, str] = {}
    clashes: list[str] = []
    for name in FAMILY_FILES:
        for item in _load(name):
            fname = item.get("name")
            if fname in seen:
                clashes.append(f"{fname}: {seen[fname]} / {name}")
            else:
                seen[fname] = name
    assert not clashes, "家族文件重名：" + "; ".join(clashes)


def test_momentum_no_internal_duplicate():
    """momentum 家族内部：名字唯一，且不存在异名同式（同一表达式挂两个名字）。"""
    items = _load("momentum_price_factors.yaml")
    names = [i.get("name") for i in items]
    assert len(names) == len(set(names)), "momentum 内部存在同名条目"

    by_expr: dict[str, list[str]] = {}
    for item in items:
        by_expr.setdefault(_norm_expr(item), []).append(item.get("name"))
    dup = {e: ns for e, ns in by_expr.items() if len(ns) > 1}
    assert not dup, f"momentum 内部异名同式：{list(dup.values())[:3]}"


def test_alpha7_removed_and_alpha1_kept():
    """已剔除的重复条目 Alpha7 不得回流；与之同式的 Alpha1 必须保留。"""
    names = {i.get("name") for i in _load("momentum_price_factors.yaml")}
    assert "Alpha7" not in names
    assert "Alpha1" in names


def test_archive_not_loaded():
    """archive 子目录不参与加载：list_strategies 只返回顶层 yaml。"""
    mgr = FactorLibraryManager()
    strategies = set(mgr.list_strategies())
    assert "gtja191_factor_dictionary" not in strategies
    assert "growth_factors_merged_20261215" not in strategies
    assert "momentum_price_factors" in strategies


def test_growth_family_archived():
    """已作废的 growth 家族必须待在 archive/，不得回流顶层（其条目已并入 quality）。"""
    assert not (LIB / "growth_factors.yaml").exists()
    assert (LIB / "archive" / "growth_factors_merged_20261215.yaml").exists()


def test_debt_to_assets_single_owner():
    """debt_to_assets 只允许在 risk 家族出现一次（此前 quality/risk 双写被加载器静默跳过）。"""
    owners = [n for n in ("quality_factors.yaml", "risk_factors.yaml")
              if any(i.get("name") == "debt_to_assets" for i in _load(n))]
    assert owners == ["risk_factors.yaml"]
