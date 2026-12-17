"""probe_cs_ops.py — 探测 qlib 表达式层对截面算子的支持情况。

[背景]
    截面算子（CSRank/CSZScore 等）若不能在 qlib 表达式层复现，挖出来的因子
    就无法进深评与 FactorStore（下游全靠 expression.qlib 重算），等于死路。
    此前记录"CsRank 未实现（qlib 表达式层不支持）"属未复验的旧结论，本脚本复验。

[用法]
    python scripts/mining/probe_cs_ops.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import qlib                                        # noqa: E402
from qlib.constant import REG_CN                   # noqa: E402

qlib.init(provider_uri=str(ROOT / "qlib_data"), region=REG_CN, logging_level="ERROR")
from qlib.data import D                            # noqa: E402

INSTR = D.instruments("csi300")
CASES = [
    "CSRank($close)",
    "CSZScore($close)",
    "Rank($close, 20)",
    "IdxMax($close, 20)",
    "IdxMin($close, 20)",
    "EMA($close, 20)",
    "DecayLinear($close, 20)",
    "Mean($close, 20)",
]


def main() -> None:
    for expr in CASES:
        try:
            df = D.features(["000001.sz", "600000.sh"], [expr], "2024-01-01", "2024-03-01")
            n = int(df.notna().sum().iloc[0]) if not df.empty else 0
            print(f"[OK]   {expr:<24} 行数={len(df):<5} 非空={n}")
        except Exception as exc:                    # noqa: BLE001
            msg = str(exc).splitlines()[0][:110]
            print(f"[FAIL] {expr:<24} {type(exc).__name__}: {msg}")


if __name__ == "__main__":
    main()