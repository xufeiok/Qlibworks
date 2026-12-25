"""逐条翻译因子库里的 legacy alpha 表达式，输出可解析/可校验的判定报告（只读，不改写文件）。

[用途]
  `factor_data/factor_library/*.yaml` 里有历史字典导入的条目（GTJA191 等），表达式是
  alpha 惯例书写法，原生引擎解析不了。本脚本用 `qlworks.mining.legacy_alpha.translate`
  做机械翻译，逐条给出判定：
    PASS      翻译 + 解析 + 校验全过（可写回 YAML 供挖掘链路使用）
    NOVALID   翻译/解析通过，但窗口白名单/复杂度/字段注册表拒绝（不能进生产链路）
    FAIL      无法机械翻译（内联变量、外部数据、递归、残缺式）
  只打印结果，**不修改任何 YAML**：是否写回、是否放宽引擎约束由人决定。

[用法]
  $env:PYTHONPATH="E:\\Quant\\Qlibworks\\src"
  & "E:\\Conda_env\\Qlib_env\\python.exe" scripts\\library\\translate_legacy_alphas.py
  & "...python.exe" scripts\\library\\translate_legacy_alphas.py --files gtja191_factor_dictionary.yaml

[入参]
  --files 仅处理指定文件名（可多个）；省略则扫描 factor_library 下全部 YAML。
[出参]
  stdout 打印三档明细与汇总；退出码 0（纯报告，不代表失败）。
[边界]
  不取行情面板，只做静态判定（解析 + validate），因此判定 NOVALID 的条目仍需人工/数据侧处理。
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from qlworks.mining import grammar as G              # noqa: E402
from qlworks.mining.legacy_alpha import (            # noqa: E402
    LegacyAlphaError, translate,
)

LIB = ROOT / "factor_data" / "factor_library"


def iter_broken(files: list[str] | None):
    """遍历库文件，产出 (文件名, 因子名, qlib 表达式, 原始解析错误)。

    入参:
        files: 限定的文件名列表；None 表示全部 YAML。
    出参:
        逐条生成器；只产出"原始表达式无法被原生引擎解析"的条目。
    边界:
        缺少 qlib 表达式、或 expression 为字符串的条目都按"表达式文本"处理。
    """
    for yml in sorted(LIB.rglob("*.yaml")):
        if files and yml.name not in files:
            continue
        data = yaml.safe_load(yml.read_text(encoding="utf-8", errors="ignore")) or {}
        for factor in data.get("factors") or []:
            if not isinstance(factor, dict):
                continue
            expr = factor.get("expression")
            if isinstance(expr, dict):
                qlib = str(expr.get("qlib") or "").strip()
            elif isinstance(expr, str):
                qlib = expr.strip()
            else:
                qlib = ""
            if not qlib:
                yield yml.name, str(factor.get("name")), "", "无 qlib 表达式"
                continue
            try:
                G.parse(qlib)
                continue                       # 本来就能解析，不在本次范围
            except Exception as exc:  # noqa: BLE001 逐条判定需要吞掉解析异常
                yield yml.name, str(factor.get("name")), qlib, f"{type(exc).__name__}: {str(exc)[:60]}"


def judge(qlib_expr: str) -> tuple[str, str, str]:
    """对单条表达式给出判定。

    入参:
        qlib_expr: 因子条目里的原始表达式文本。
    出参:
        (判定, 说明, 翻译结果)；判定 ∈ {PASS, NOVALID, FAIL}，翻译失败时第三项为空串。
    边界:
        只在静态层面判定：不取行情面板，因此 PASS 仅代表解析 + 校验通过。
    异常:
        不抛异常；所有失败都折算成 FAIL + 说明。
    """
    try:
        out = translate(qlib_expr)
    except LegacyAlphaError as exc:
        return "FAIL", f"翻译失败: {exc}", ""
    except Exception as exc:  # noqa: BLE001
        return "FAIL", f"翻译异常: {type(exc).__name__}: {exc}", ""
    try:
        node = G.parse(out)
    except Exception as exc:  # noqa: BLE001
        return "FAIL", f"翻译后仍无法解析: {type(exc).__name__}: {str(exc)[:70]}", out
    errs = G.validate(node)
    if errs:
        return "NOVALID", "校验未过: " + "; ".join(errs)[:160], out
    return "PASS", "解析 + 校验通过", out


def main(argv: list[str] | None = None) -> int:
    """脚本入口：解析参数并打印报告。

    入参:
        argv: 命令行参数（None 时取 sys.argv[1:]）。
    出参:
        进程退出码，恒为 0（报告型脚本）。
    """
    ap = argparse.ArgumentParser(description="legacy alpha 机械翻译判定报告（只读）")
    ap.add_argument("--files", nargs="*", default=None, help="仅处理这些文件名")
    args = ap.parse_args(argv)

    rows = []
    for fname, name, expr, err in iter_broken(args.files):
        verdict, detail, out = judge(expr)
        rows.append((fname, name, expr, err, verdict, detail, out))

    counts = Counter(r[4] for r in rows)
    print(f"库内不可解析条目 {len(rows)} 条：{dict(counts)}\n")
    for verdict in ("PASS", "NOVALID", "FAIL"):
        group = [r for r in rows if r[4] == verdict]
        if not group:
            continue
        print(f"=== {verdict}（{len(group)} 条）===")
        for fname, name, expr, err, _v, detail, out in group:
            print(f"[{fname}] {name}")
            print(f"  原因: {detail}")
            if out:
                print(f"  翻译: {out[:200]}")
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
