"""第一轮优化（B1/A1/A2/A3/A4/B2/C2/D1/D2）的自检脚本。

覆盖项与判据
------------
1. 家族门一致性：mine_factors._FAMILY_FLOOR 与 factor_screen.FAMILY_DEFS 的
   ic_min/icir_min 必须逐项相等（防止两处漂移）。
2. 小族门槛语义：族的绝对门不得低于全局地板（否则小族仍等于免检）。
3. 家族字段池：每个家族锁定的字段池都非空且真能在注册表里取到。
4. 家族推断分派：估值→value、资金流→sentiment、财务→quality 等 9 条样例。
5. 过拟合防线：期望 max SR 单调、DSR 随试次递减、PBO 有区分度。
6. 候选池对账：pool_reconcile 干跑无待补（幂等）。

用法:
    python scripts/mining/selftest_p1.py
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from qlworks.mining import bridge, grammar as G          # noqa: E402
from qlworks.mining.overfit import (                    # noqa: E402
    deflated_sharpe, expected_max_sharpe, pbo,
)

_fails = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"  {'✓' if ok else '✗'} {name}" + (f"  {detail}" if detail else ""))
    if not ok:
        _fails.append(name)


def _family_defs() -> dict:
    """从 factor_screen.py 源码抽 FAMILY_DEFS 的门槛（不 import，避免重依赖）。"""
    src = (ROOT / "scripts" / "training" / "factor_screen.py").read_text(encoding="utf-8")
    i = src.index("FAMILY_DEFS = {")
    out = {}
    for m in re.finditer(r'\n    "(\w+)": \{\n(.*?)\n    \},', src[i:i + 9000], re.S):
        fam, body = m.group(1), m.group(2)
        ic = re.search(r'"ic_min":\s*([\d.]+|None)', body)
        ir = re.search(r'"icir_min":\s*([\d.]+|None)', body)
        out[fam] = (ic.group(1) if ic else None, ir.group(1) if ir else None)
    return out


def _mine_floor() -> dict:
    src = (ROOT / "scripts" / "mining" / "mine_factors.py").read_text(encoding="utf-8")
    j = src.index("_FAMILY_FLOOR = {")
    return {m.group(1): (float(m.group(2)), float(m.group(3)))
            for m in re.finditer(r'"(\w+)":\s*\(([\d.]+),\s*([\d.]+)\)', src[j:j + 600])}


def main() -> int:
    print("=" * 66)
    print("1. 家族门一致性（mine_factors._FAMILY_FLOOR vs factor_screen.FAMILY_DEFS）")
    print("=" * 66)
    defs, mine = _family_defs(), _mine_floor()
    for fam, (ic, ir) in sorted(mine.items()):
        ref = defs.get(fam)
        ok = (ref is not None and ref[0] not in (None, "None")
              and ref[1] not in (None, "None")
              and abs(float(ref[0]) - ic) < 1e-9 and abs(float(ref[1]) - ir) < 1e-9)
        check(f"{fam} 门槛一致", ok, f"快筛 {ic}/{ir} vs 深评 {ref}")

    print("\n" + "=" * 66)
    print("2. 小族门槛语义（家族门必须 >= 全局地板，否则小族仍免检）")
    print("=" * 66)
    g_ic, g_ir = 0.005, 0.13   # mine_factors 的默认全局地板（A2 已提到 0.13）
    for fam, (ic, ir) in sorted(mine.items()):
        check(f"{fam} 家族门不低于全局",
              ic >= g_ic and ir >= g_ir, f"家族 {ic}/{ir} vs 全局 {g_ic}/{g_ir}")

    print("\n" + "=" * 66)
    print("3. 家族字段池（定向模式用；必须非空且能在注册表取到）")
    print("=" * 66)
    avail = set(G.numeric_fields())
    for fam in ("quality", "value", "sentiment", "momentum_price", "risk"):
        ff = bridge.family_fields(fam)
        use = sorted((ff or set()) & avail)
        check(f"{fam} 字段池可用", len(use) > 0, f"{len(use)} 个: {use[:4]}{'...' if len(use) > 4 else ''}")

    print("\n" + "=" * 66)
    print("4. 家族推断分派")
    print("=" * 66)
    cases = [
        ("$pe_ttm", "value"), ("Rank($pb,20)", "value"), ("$dv_ttm", "value"),
        ("$money_flow", "sentiment"), ("Mean($turnover_rate,5)", "sentiment"),
        ("$roe", "quality"), ("Std($money_flow,20)", "risk"),
        ("$close", "momentum_price"), ("Log($circ_mv)", "risk"),
    ]
    for expr, exp in cases:
        got = bridge.infer_family(G.parse(expr))
        check(f"{expr} → {exp}", got == exp, "" if got == exp else f"实际 {got}")

    print("\n" + "=" * 66)
    print("5. 过拟合防线（DSR / PBO）")
    print("=" * 66)
    e1, e10, e1k = (expected_max_sharpe(n, 1.0) for n in (1, 10, 1000))
    check("期望 max SR 单调递增", e1 == 0.0 and e1 < e10 < e1k, f"{e1:.3f} < {e10:.3f} < {e1k:.3f}")
    d1, d100, d10k = (deflated_sharpe(0.10, n, 0.08, 200) for n in (1, 100, 10000))
    check("DSR 随试次递减", d1 > d100 > d10k, f"{d1:.3f} > {d100:.3f} > {d10k:.3f}")
    rng = np.random.default_rng(7)
    noise = rng.normal(0, 1, (208, 40)) * 0.1
    p_noise = pbo(noise)["pbo"]
    sig = noise.copy()
    sig[:, 0] += 0.25
    p_sig = pbo(sig)["pbo"]
    check("PBO 噪声组偏高", p_noise > 0.45, f"{p_noise:.3f}")
    check("PBO 真信号组显著更低", p_sig < 0.2 and p_sig < p_noise, f"{p_sig:.3f} vs 噪声 {p_noise:.3f}")

    print("\n" + "=" * 66)
    print("6. 候选池对账幂等（干跑应无待补）")
    print("=" * 66)
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "mining" / "pool_reconcile.py")],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
        env={**os.environ, "PYTHONPATH": str(ROOT / "src")}, cwd=str(ROOT))
    out = (proc.stdout or "") + (proc.stderr or "")
    check("干跑无待回填", "待回填 factors=0" in out or "无断链" in out,
          out.strip().splitlines()[-1] if out.strip() else "无输出")

    print("\n" + "=" * 66)
    if _fails:
        print(f"失败 {len(_fails)} 项: {_fails}")
        return 1
    print("全部通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())