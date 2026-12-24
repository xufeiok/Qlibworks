"""dump_operator_table.py — 从 OperatorSpec 生成算子说明书（单一事实源导出）。

[用途]
    算子的计算方式与口径只写在 operator_spec.py 的 formula/note 里，本文档是
    它的渲染产物。这样避免"代码一套、文档一套"的口径漂移：改语义只改 spec，
    再重跑本脚本即可。

[用法]
    python scripts/mining/dump_operator_table.py            # 写入 docs/算子说明书.md
    python scripts/mining/dump_operator_table.py --check     # 只校验文档是否与 spec 同步
    python scripts/mining/dump_operator_table.py --print     # 打到标准输出，不写文件

[产出]
    docs/算子说明书.md（自动生成，请勿手工编辑）
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from qlworks.mining import operator_spec as OS  # noqa: E402

DEFAULT_OUT = ROOT / "docs" / "算子说明书.md"

# 分类的中文小标题，顺序即文档章节顺序
CATEGORY_TITLES = {
    "ts_window": "时序窗口",
    "idx_window": "时序极值位置",
    "pair_window": "双序列滚动统计",
    "slope_window": "滚动回归斜率",
    "sma_window": "递归平滑",
    "unary": "一元变换",
    "power": "幂变换",
    "arithmetic": "四则运算",
    "arith_func": "安全算术",
    "logic": "逻辑与比较",
    "compare": "两档比较",
    "cross_section": "截面算子",
    "transform": "交易层平滑",
}

_QLIB_LABEL = {True: "可编译", False: "拒绝"}
_DUCK_LABEL = {"translate": "可翻译", "fallback_qlib": "回退 Qlib", "reject": "仅原生"}


def _cell(text: str) -> str:
    """表格单元转义：竖线会截断 Markdown 表格，必须转义。"""
    return str(text).replace("|", "\\|").replace("\n", " ")


def render_markdown() -> str:
    """渲染完整说明书文本。

    入参: 无（读取当前注册表）。
    出参: Markdown 字符串，结尾带一个换行。
    边界: 说明缺失时表中留空，由 tests/test_mining/test_operator_docs.py 拦截。
    """
    specs = list(OS.list_operator_specs())
    lines = [
        "# 算子说明书（自动生成，勿手改）",
        "",
        "> 由 `scripts/mining/dump_operator_table.py` 从 `src/qlworks/mining/operator_spec.py` 生成；",
        "> 改语义请改 spec 的 `formula` / `note`，再重跑：",
        "> `python scripts/mining/dump_operator_table.py`",
        "",
        f"共 {len(specs)} 个算子。列含义：**计算方式**为数学定义，**口径与注意**为对齐对象、"
        "缺失与除零处理、以及为什么不进采样池；**采样池**为生成器随机搜索的分组（空表示不参与）；"
        "**Qlib** / **DuckDB** 为后端能力。",
        "",
    ]
    for category, title in CATEGORY_TITLES.items():
        group = [s for s in specs if s.category == category]
        if not group:
            continue
        lines.append(f"## {title}（`{category}`，{len(group)} 个）")
        lines.append("")
        lines.append("| 算子 | 参数 | 计算方式 | 口径与注意 | 采样池 | Qlib | DuckDB |")
        lines.append("| --- | --- | --- | --- | --- | --- | --- |")
        for spec in group:
            lines.append(
                "| `{name}` | {args} | {formula} | {note} | {pool} | {qlib} | {duck} |".format(
                    name=spec.name,
                    args=_cell(", ".join(spec.arg_types)),
                    formula=_cell(spec.formula),
                    note=_cell(spec.note),
                    pool=_cell(spec.generator_group or "—"),
                    qlib=_QLIB_LABEL[spec.qlib_supported],
                    duck=_DUCK_LABEL.get(spec.duckdb_support, spec.duckdb_support),
                )
            )
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="从 OperatorSpec 生成算子说明书")
    ap.add_argument("--out", default=str(DEFAULT_OUT), help="输出路径，默认 docs/算子说明书.md")
    ap.add_argument("--check", action="store_true", help="只校验文档是否与 spec 同步")
    ap.add_argument("--print", dest="to_stdout", action="store_true", help="打到标准输出，不写文件")
    args = ap.parse_args(argv)

    text = render_markdown()
    if args.to_stdout:
        print(text)
        return 0
    out = Path(args.out)
    if args.check:
        if not out.exists():
            print(f"[check] 缺失文档: {out}")
            return 1
        current = out.read_text(encoding="utf-8")
        if current != text:
            print(f"[check] 文档与 spec 不同步: {out}（请重跑本脚本）")
            return 1
        print(f"[check] 已同步: {out}")
        return 0
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(f"[ok] 已写入 {out}（{len(OS.list_operator_specs())} 个算子）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
