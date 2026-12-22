"""P0-3 回归验证：收紧后的量纲/嵌套/季频规则，既拦住废品又不过度误杀。

用例分四组：
  A. 上一批放行的 6 条——看新规则各自落在哪
  B. 经典有效因子——必须全部通过（防过度收紧）
  C. 已知废品——必须全部被拒
  D. 季频窗口的嵌套边界（防误杀/防绕过）
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from qlworks.mining import grammar as G


def check(expr):
    """返回 (是否通过, 首个错误原因)。validate 返回错误列表而非抛异常。"""
    try:
        node = G.parse(expr)
    except Exception as exc:
        return False, f"解析失败: {exc}"
    errs = G.validate(node)
    return (not errs), ("; ".join(errs)[:160] if errs else "")

print("=" * 84)
print("A. 上一批放行的 6 条（新规则视角）")
print("=" * 84)
prev = {
    "M_1F34B8C3": "($grossprofit_margin / $low)",
    "M_BBE8AC4D": "Std(Log(Log($amount)), 5)",
    "M_E8A5E519": "Std(Log(Std($amount, 60)), 10)",
    "M_EDA31F91": "Slope(Mean(Rank($volume, 120), 250), 5)",
    "M_B0848C7B": "($volume * Log(Std($debt_to_assets, 250)))",
    "M_M893101B2": "Abs(Rank(($current_ratio * $close), 250))",
}
for name, e in prev.items():
    ok, why = check(e)
    print(f"  {'通过' if ok else '拦截'}  {name:14s} {e}")
    if not ok:
        print(f"        └ {why}")

print("\n" + "=" * 84)
print("B. 经典有效因子（必须全过）")
print("=" * 84)
good = [
    "($amount / $volume)",
    "($circ_mv / $close)",
    "($close / $eps)",
    "($total_mv / $amount)",
    "($total_mv / $volume)",
    "Std($close, 20)",
    "Mean($roe, 20)",
    "Rank($total_mv, 20)",
    "Log($amount)",
    "Corr($close, $volume, 20)",
    "Slope($close, 20)",
    "($close / Ref($close, 20) - 1)",
    "Std(($close / Ref($close, 5)), 20)",
    "Mean($debt_to_assets, 60)",
    "($eps / $close)",
    "Delta($close, 20)",
    "WMA($close, 20)",
    "Med($close, 20)",
    "Resi($close, 20)",
    "Rsquare($close, 20)",
    "Power($close, 2)",
    "Greater($close, Mean($close, 20))",
    "Less($close, Mean($close, 20))",
]
print("（注：当前 MAX_DEPTH=5，结构性上限以 grammar 常量为准）")
bad_good = 0
for e in good:
    ok, why = check(e)
    if not ok:
        bad_good += 1
        print(f"  误杀! {e}\n        └ {why}")
print(f"  {len(good) - bad_good}/{len(good)} 通过" + ("" if bad_good == 0 else f"，误杀 {bad_good} 条"))

print("\n" + "=" * 84)
print("C. 已知废品（必须全拒）")
print("=" * 84)
bad = [
    ("比率除股价（价格伪装）", "($grossprofit_margin / $low)"),
    ("双重对数", "Std(Log(Log($amount)), 5)"),
    ("Abs 套 Rank", "Abs(Rank($close, 250))"),
    ("Sign 套 Std", "Sign(Std($close, 20))"),
    ("季频字段 250 日窗口", "Std($debt_to_assets, 250)"),
    ("季频字段 120 日窗口", "Mean($roa, 120)"),
    ("新增算子季频 120 日窗口", "Delta($roe, 120)"),
    ("Quantile 仍保留 P1", "Quantile($close, 20, 0.5)"),
    ("价格减成交额", "($close - $amount)"),
    ("× 两侧 level", "($close * $amount)"),
]
bad_pass = 0
for label, e in bad:
    ok, why = check(e)
    if ok:
        bad_pass += 1
        print(f"  漏放! {label:20s} {e}")
    else:
        print(f"  拦截  {label:20s} {e}")
        print(f"        └ {why}")
print(f"\n{len(bad) - bad_pass}/{len(bad)} 被拦截" + ("" if bad_pass == 0 else f"，漏放 {bad_pass} 条"))

print("\n" + "=" * 84)
print("D. 季频窗口的嵌套边界（防误杀/防绕过）")
print("=" * 84)
edge = [
    ("Mean($tr_yoy, 120)", False, "直接对季频字段取长窗，应拦"),
    ("Mean($tr_yoy, 60)", True, "季频字段合规窗口，应过"),
    ("Sum(Mean(Corr($grossprofit_margin, $total_mv, 5), 120), 10)", False, "内层 Corr 直接吃季频字段，实测覆盖率仅 0.47，应拦"),
    ("Rank(Mean($dt_netprofit_yoy, 60), 250)", True, "内层 Mean 已日频化"),
    ("Std(($debt_to_assets - Mean($debt_to_assets, 5)), 250)", False, "算术组合仍是季频残差，应拦"),
    ("Corr($roe, $close, 20)", False, "Corr 直接吃季频字段，窗口内 std≈0，应拦"),
    ("Corr(Std($roe, 20), $close, 20)", True, "内层 Std 已输出逐日序列，Corr 合法"),
    ("Log($netprofit_yoy)", False, "Log 作用于可为负字段，负值段全 NaN，应拦"),
    ("Log($amount)", True, "Log 作用于恒正成交额，合法"),
    ("Ge($current_ratio, Rank($basic_eps_yoy, 10))", False, "根节点是比较算子，只有 0/1 两档，应拦"),
    ("Sum(Ge($close, Mean($close, 20)), 20)", False, "累加窗口 20 档位不足，应拦"),
    ("Sum(Ge($close, Mean($close, 20)), 60)", True, "长窗累加得 61 档，合法"),
    ("Mean(Delta($roe, 5), 120)", True, "内层 Delta 已日频化，外层长窗合法"),
]
for op in ("Delta", "WMA", "Med", "Resi", "Rsquare"):
    edge.append((f"{op}($roe, 60)", True, "新增窗口算子季频 60 日窗口，应过"))
    edge.append((f"{op}($roe, 120)", False, "新增窗口算子季频 120 日窗口，应拦"))
    edge.append((f"{op}($roe, 250)", False, "新增窗口算子季频 250 日窗口，应拦"))

edge_fail = 0
for e, expect, note in edge:
    ok, why = check(e)
    good = (ok == expect)
    if not good:
        edge_fail += 1
    print(f"  [{'OK ' if good else 'FAIL'}] {'通过' if ok else '拦截'} | {e:56s} | {note}")
    if not good:
        print(f"        └ {why}")

print("\n" + "=" * 84)
print("E. P0 新算子：Quantile 仍拒绝，季频 60 通过、120/250 拒绝")
print("=" * 84)
p0_new_ops = ("Delta", "WMA", "Med", "Resi", "Rsquare")
p0_accept = [
    "Power($close, 2)",
    "Greater($close, $open)",
    "Less($close, $open)",
] + [f"{op}($roe, 60)" for op in p0_new_ops]
p0_reject = [("Quantile 仍保留 P1", "Quantile($close, 20, 0.5)")]
for op in p0_new_ops:
    for w in (120, 250):
        p0_reject.append((f"{op} 季频 {w} 日", f"{op}($roe, {w})"))
p0_fail = 0
for e in p0_accept:
    ok, why = check(e)
    if not ok:
        p0_fail += 1
        print(f"  误杀! {e}\n        └ {why}")
for label, e in p0_reject:
    ok, why = check(e)
    if ok:
        p0_fail += 1
        print(f"  漏放! {label}: {e}")
print(f"  {len(p0_accept)} 条通过用例 / {len(p0_reject)} 条拒绝用例，不符合预期 {p0_fail} 条")

print("\n结论：" + ("规则生效且无过度误杀" if (bad_good == 0 and bad_pass == 0 and edge_fail == 0 and p0_fail == 0)
                  else "需调整阈值"))
