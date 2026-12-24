"""算子说明（计算方式与口径）的回归用例。

[覆盖]
    1) 注册表里每个算子都必须填 formula 与 note（70/70，不许留空）；
    2) describe_operator 的输出结构与未登记返回 None；
    3) docs/算子说明书.md 必须与 spec 渲染结果逐字节一致（防止文档与代码漂移）；
    4) 新增分类必须同步登记到 dump_operator_table.py 的章节表，否则该分类会被静默漏渲染。

[为什么必须存在]
    算子的"算什么、和谁对齐、除零怎么办"此前只散落在 grammar 的注释里，程序读不到，
    也只能靠人肉翻代码。把说明搬进 OperatorSpec 后，必须有测试守住两条红线：
    一是不能有空说明，二是文档必须由 spec 生成（否则加算子时文档必然落后）。
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from qlworks.mining import operator_spec as OS  # noqa: E402


def _load_dump_script():
    """按文件路径加载导出脚本，拿到渲染函数与章节表。"""
    path = ROOT / "scripts" / "mining" / "dump_operator_table.py"
    spec = importlib.util.spec_from_file_location("dump_operator_table", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_every_operator_has_formula_and_note():
    """每个算子都要有非空的 formula 与 note。

    2026-12-25 拆分中性化后算子数 70 → 71（新增研究态 CSSizeNeutral），
    该数字是"全部算子必须有说明"的覆盖面锚点，新增算子必须同步递增。
    """
    specs = OS.list_operator_specs()
    assert len(specs) == 71
    missing = [s.name for s in specs if not s.formula.strip() or not s.note.strip()]
    assert missing == [], f"缺说明的算子: {missing}"


def test_docs_are_specific_not_placeholder():
    """说明不能是占位话术：公式够长且含等号或运算，口径至少 8 个字符。"""
    for spec in OS.list_operator_specs():
        assert len(spec.formula.strip()) >= 6, f"{spec.name} 的 formula 过短: {spec.formula}"
        assert "=" in spec.formula, f"{spec.name} 的 formula 不像定义: {spec.formula}"
        assert len(spec.note.strip()) >= 8, f"{spec.name} 的 note 过短: {spec.note}"


def test_describe_operator_shape():
    """describe_operator 返回可渲染字典，未登记返回 None。"""
    desc = OS.describe_operator("Mad")
    assert desc is not None
    for key in ("name", "category", "args", "formula", "note", "generator_group",
                "qlib_supported", "duckdb_support", "complexity_cost"):
        assert key in desc
    assert desc["args"] == ["series", "window"]
    assert "mean" in desc["formula"] and "Mean(x,w)" in desc["formula"]
    assert OS.describe_operator("NoSuchOp") is None


def test_all_categories_renderable():
    """所有分类都必须能在说明书脚本里找到章节标题（否则会被漏渲染）。"""
    dump = _load_dump_script()
    categories = {s.category for s in OS.list_operator_specs()}
    assert categories <= set(dump.CATEGORY_TITLES), (
        f"未登记章节的分类: {sorted(categories - set(dump.CATEGORY_TITLES))}"
    )


def test_docs_file_in_sync_with_spec():
    """docs/算子说明书.md 必须等于当前 spec 的渲染结果。"""
    dump = _load_dump_script()
    out = ROOT / "docs" / "算子说明书.md"
    assert out.exists(), "缺少 docs/算子说明书.md，请先跑 dump_operator_table.py"
    assert out.read_text(encoding="utf-8") == dump.render_markdown(), (
        "算子说明书与 spec 不同步：请重跑 python scripts/mining/dump_operator_table.py"
    )
