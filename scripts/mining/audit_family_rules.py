"""audit_family_rules.py — 家族推断规则的回归检查。

[为什么只做回归、不再维护第二份规则]
    改规则等于改准入门槛（value 要 |ICIR|>=0.50 且强制中性化，sentiment 只要 0.40、
    IC>=0.012）。最早的写法是把新规则复制一份进本脚本做对照，但副本会与
    bridge.infer_family 漂移，跑出来的对照结论不再可信。故改为：
      1) 断言表：关键形态 → 期望家族，直接调 bridge.infer_family
      2) 偏差清单：已入库 YAML 记录的家族 vs 当前规则判定，列出差异供人工复核

[2026-12-15 规则修订要点]
    - sentiment 从"不可能被推断"变为可推断（旧规则只有 4 个返回分支）
    - 纯规模 → risk（库里 risk.direction_map 已登记 circ_mv=neg、total_mv_log=neg）
    - 换手率倒数（size÷liquidity）→ sentiment（原误判 value，套最严门槛被误杀）
    - value 不由规则主动产生：当前字段无估值原料（无 pb/pe/bps），$eps/$close 先判 quality

[用法]
    python scripts/mining/audit_family_rules.py
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import yaml                                        # noqa: E402

from qlworks.mining import bridge                  # noqa: E402
from qlworks.mining import grammar as G            # noqa: E402

# 关键形态断言：(表达式, 期望家族, 判定依据)
CASES = [
    ("($roe / $close)", "quality", "含财务字段 → 质量慢变量"),
    ("Rank($eps, 20)", "quality", "财务字段即使套时间序列算子仍是质量"),
    ("Std($close, 20)", "risk", "波动算子 → 风险"),
    ("Corr($close, $volume, 20)", "risk", "相关算子 → 风险"),
    ("Log($circ_mv)", "risk", "纯规模 → 风险/风格（对齐 risk.direction_map）"),
    ("EMA($total_mv, 20)", "risk", "纯规模套时序算子仍是规模暴露"),
    ("($total_mv / $amount)", "sentiment", "市值÷成交额=换手率倒数 → 流动性/情绪"),
    ("($circ_mv / $volume)", "sentiment", "市值÷成交量=换手率倒数 → 流动性/情绪"),
    ("Mean($amount, 20)", "sentiment", "纯量能（无价格无规模）→ 情绪"),
    ("Mean($volume, 5) / Mean($volume, 60)", "sentiment", "量比 → 情绪"),
    ("($close / Mean($close, 20))", "momentum_price", "价格趋势 → 量价"),
    ("Slope($close, 5)", "momentum_price", "价格斜率 → 量价"),
]


def _check_cases() -> int:
    """断言表检查，返回失败条数。"""
    print("=" * 78)
    print("A. 关键形态断言")
    print("=" * 78)
    bad = 0
    for expr, expect, why in CASES:
        node = G.parse(expr)
        got = bridge.infer_family(node)
        ok = got == expect
        bad += 0 if ok else 1
        print(f"  [{'OK ' if ok else 'FAIL'}] {expr:<38} → {got:<15}（期望 {expect}；{why}）")
    print(f"  {len(CASES) - bad}/{len(CASES)} 通过")
    return bad


def _library_drift() -> dict:
    """已入库因子：YAML 记录的家族 vs 当前规则判定。"""
    old_cnt, new_cnt, diffs = Counter(), Counter(), []
    for p in sorted((ROOT / "factor_data" / "factor_library").glob("*.yaml")):
        try:
            cfg = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        except Exception:                          # noqa: BLE001
            continue
        for fd in cfg.get("factors", []) or []:
            expr = None
            if isinstance(fd.get("expression"), dict):
                expr = fd["expression"].get("qlib")
            expr = expr or fd.get("qlib")
            if not expr:
                continue
            try:
                node = G.parse(str(expr))
            except Exception:                      # noqa: BLE001
                continue
            new = bridge.infer_family(node)
            # YAML 里的 category 形如 "自动挖掘-quality" 或家族文件名前缀
            cat = str(fd.get("category") or "")
            old = cat.rsplit("-", 1)[-1] if "-" in cat else p.stem.replace("_factors", "")
            old_cnt[old] += 1
            new_cnt[new] += 1
            if old != new:
                diffs.append({"name": fd.get("name"), "expr": str(expr),
                              "yaml_family": old, "rule_family": new})
    print("\n" + "=" * 78)
    print(f"B. 已入库因子：标签 vs 当前规则（差异 {len(diffs)} 条，不阻断，供复核）")
    print("=" * 78)
    fams = sorted(set(old_cnt) | set(new_cnt))
    print(f"  {'家族':<18}{'YAML标签':>10}{'当前规则':>10}")
    for f in fams:
        print(f"  {f:<18}{old_cnt.get(f, 0):>10}{new_cnt.get(f, 0):>10}")
    for d in diffs[:20]:
        print(f"    {d['yaml_family']:<15}→ {d['rule_family']:<15} "
              f"{str(d['name'])[:14]:<15} {d['expr'][:55]}")
    if len(diffs) > 20:
        print(f"    … 另 {len(diffs) - 20} 条")
    return {"yaml": dict(old_cnt), "rule": dict(new_cnt), "diffs": diffs}


def main() -> None:
    bad = _check_cases()
    drift = _library_drift()
    out = ROOT / "factor_data" / "mining" / "family_rule_audit.json"
    out.write_text(json.dumps({"assert_failed": bad, **drift}, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    print(f"\n结论: 断言 {'全过' if bad == 0 else f'{bad} 条失败'}；"
          f"已入库标签差异 {len(drift['diffs'])} 条（历史标签不自动重算，重跑 A 段才会变）")
    print(f"明细: {out}")


if __name__ == "__main__":
    main()