"""从 factor_screen 日志回捞"准入前审计"逐因子结论并落盘 CSV。

背景：2026-12-26 的 61 条全链批次，日志只有汇总行"通过 18 / 拦下 29"，
逐因子拦截原因只存在于日志文本里，没有结构化落盘，事后检索困难。
本脚本把日志里的 `  - <name>: <skip_code> — <reasons>` 行解析成
`name, skip_code, reasons, max_abs_corr` 四列 CSV（同质门的最大 |corr| 从
reasons 文本中提取），供复盘与报告引用。

边界：只解析日志文本，不重算相关矩阵，因此 peer（与谁同质）无法回捞，留空。
用法：python scripts/mining/export_pre_admit_audit_from_log.py
"""

from __future__ import annotations

import csv
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LOG = ROOT / "runtime" / "logs" / "fullchain_serial.log"
OUT = ROOT / "factor_data" / "mining" / "pre_admit_audit_fullchain_20261226.csv"

LINE_RE = re.compile(r"^\s*-\s+([^:]+):\s+([^\s—]+)\s+—\s+(.*)$")
CORR_RE = re.compile(r"最大\|corr\|=([0-9.]+)")


def main() -> int:
    rows: list[dict] = []
    seen: set[str] = set()
    for line in LOG.read_text(encoding="utf-8", errors="replace").splitlines():
        m = LINE_RE.match(line)
        if not m:
            continue
        name, skip, reasons = m.group(1).strip(), m.group(2).strip(), m.group(3).strip()
        if name in seen:
            continue
        seen.add(name)
        corr = CORR_RE.search(reasons)
        rows.append({
            "name": name,
            "skip_code": skip,
            "reasons": reasons,
            "max_abs_corr": corr.group(1) if corr else "",
            "peer": "",  # 日志不含对家名，需重算相关矩阵才能补
        })
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["name", "skip_code", "reasons", "max_abs_corr", "peer"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"已落盘 {len(rows)} 条 → {OUT}")
    codes = {}
    for r in rows:
        codes[r["skip_code"]] = codes.get(r["skip_code"], 0) + 1
    print("拦截码分布:", codes)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
