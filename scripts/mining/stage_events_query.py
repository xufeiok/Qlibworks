"""阶段事件流水查询 CLI：按因子/阶段/判定检索 factor_stage_events。

用法：
    python scripts/mining/stage_events_query.py --name Alpha42
    python scripts/mining/stage_events_query.py --stage screened --verdict fail --limit 20
    python scripts/mining/stage_events_query.py --chain --name volatility_1m   # 只看时间线
    python scripts/mining/stage_events_query.py --summary                       # 各阶段计数

出参：表格化文本（因子/阶段/判定/原因码/原因/时间），便于直接核对。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from qlworks.mining import stage_events as SE  # noqa: E402


def _short(text: str, n: int = 46) -> str:
    """截断长文本，保持表格可读。"""
    t = " ".join(str(text or "").split())
    return t if len(t) <= n else t[: n - 1] + "…"


def _print(rows: list[dict]) -> None:
    if not rows:
        print("（无匹配事件）")
        return
    print(f"{'因子':26s} {'阶段':15s} {'判定':5s} {'原因码':30s} {'时间':19s} 原因")
    for r in rows:
        print(f"{r['name'][:26]:26s} {r['stage']:15s} {r['verdict']:5s} "
              f"{(r['reason_code'] or '-')[:30]:30s} {r['created_at']:19s} "
              f"{_short(r['reason_text'])}")


def main() -> int:
    ap = argparse.ArgumentParser(description="查询阶段事件流水")
    ap.add_argument("--name", help="因子名（精确匹配）")
    ap.add_argument("--stage", help="阶段：discovered/screened/deep_eval/pre_admit_audit/admission")
    ap.add_argument("--verdict", help="判定：pass/fail/error/na")
    ap.add_argument("--limit", type=int, default=50, help="最多返回条数（默认 50）")
    ap.add_argument("--chain", action="store_true", help="按 --name 输出完整时间线（不限条数上限）")
    ap.add_argument("--summary", action="store_true", help="输出各阶段/判定计数")
    args = ap.parse_args()

    if args.summary:
        import sqlite3

        con = sqlite3.connect(str(SE._DEFAULT_DB), timeout=30.0)
        try:
            print(f"{'阶段':16s} {'判定':6s} 条数")
            for stage, verdict, n in con.execute(
                "SELECT stage, verdict, COUNT(*) FROM factor_stage_events"
                " GROUP BY 1,2 ORDER BY 1,2"
            ):
                print(f"{stage:16s} {verdict:6s} {n}")
            total = con.execute("SELECT COUNT(*) FROM factor_stage_events").fetchone()[0]
            print(f"合计 {total} 条")
        finally:
            con.close()
        return 0

    limit = 10000 if args.chain else args.limit
    _print(SE.query_events(name=args.name, stage=args.stage, verdict=args.verdict, limit=limit))
    return 0


if __name__ == "__main__":
    sys.exit(main())
