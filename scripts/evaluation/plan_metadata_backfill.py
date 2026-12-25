"""按清单规划 warehouse 中 metadata_only 因子的补算路径（默认只读、不写任何数据）。

背景（先说清事实）：
factor_data/warehouse_status.json 里 502 条 metadata_only 不是"算不出来"，而是
`FactorStore.cleanup_scratch`/归档逻辑**主动删除**了数据文件（meta.json 记录
data_removed_reason="未被准入/训练集合/风控池选为正式资产"、archived_data_bytes 为原体积），
只留下元数据。因此"补算"= 重新计算并重新占用磁盘，属**反向操作**，仅在确有需要时按需执行。

本脚本只做规划：读清单 + 表达式，判定该因子该走哪条计算路径、体积与优先级，
输出 CSV 供人工挑选，默认不触发任何计算。

用法：
  python scripts/evaluation/plan_metadata_backfill.py                    # 默认 dry-run 汇总
  python scripts/evaluation/plan_metadata_backfill.py --out plan.csv
  python scripts/evaluation/plan_metadata_backfill.py --limit 20 --path native
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

STATUS_PATH = ROOT / "factor_data" / "warehouse_status.json"
WAREHOUSE_DIR = ROOT / "factor_data" / "warehouse"
LIB_DIR = ROOT / "factor_data" / "factor_library"

# Qlib 端可表达的基础字段（与 lite_eval/grammar 的 numeric_fields 口径一致的最小集合）
QLIB_FIELDS = {
    "open", "high", "low", "close", "volume", "amount", "vwap", "circ_mv",
    "factor", "change", "preclose", "returns",
}
# ClickHouse 侧常见专有字段（出现即判为 CH 路径）
CH_HINTS = {
    "daily_prices", "daily_indicators", "financial_indicators", "pe_ttm", "pb",
    "ps_ttm", "total_share", "float_share", "roe", "net_profit", "revenue",
}
FIELD_RE = re.compile(r"\$?([A-Za-z_][A-Za-z0-9_]*)")


def load_status() -> dict:
    """读取 warehouse_status.json；结构为 {因子名: {status, archived_data_bytes, ...}}。"""
    return json.loads(STATUS_PATH.read_text(encoding="utf-8"))


def load_exprs() -> dict:
    """从 YAML 字典与 warehouse meta.json 汇总表达式。

    出参: {因子名: {"qlib": 表达式, "duckdb": 表达式}}；YAML 优先（维护更勤）。
    边界: YAML 里 expression 可能是映射（qlib/duckdb 两套）或纯字符串。
    异常: 单个 YAML 解析失败只跳过该文件，不影响整体规划。
    """
    exprs: dict[str, dict] = {}
    try:
        import yaml
    except ImportError:  # pragma: no cover - 环境缺 yaml 时退化为空清单
        yaml = None
    if yaml is not None:
        for yml in sorted(LIB_DIR.rglob("*.yaml")):
            try:
                data = yaml.safe_load(yml.read_text(encoding="utf-8", errors="ignore"))
            except Exception:
                continue
            for f in (data or {}).get("factors") or []:
                if not isinstance(f, dict):
                    continue
                name = str(f.get("name") or "").strip()
                if not name:
                    continue
                expr = f.get("expression")
                if isinstance(expr, dict):
                    got = {k: str(v).strip() for k, v in expr.items() if v}
                elif expr:
                    got = {"qlib": str(expr).strip()}
                else:
                    got = {}
                if got and name not in exprs:
                    exprs[name] = got
    for d in sorted(WAREHOUSE_DIR.iterdir()):
        meta_p = d / "meta.json"
        if not d.is_dir() or not meta_p.exists():
            continue
        try:
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
        except Exception:
            continue
        expr = meta.get("expr") or meta.get("expression")
        if not expr or d.name in exprs:
            continue
        exprs[d.name] = ({"qlib": str(expr).strip()} if isinstance(expr, str)
                         else {k: str(v).strip() for k, v in expr.items() if v})
    return exprs


def classify(expr_map: dict) -> str:
    """判定补算路径。

    native: 有 qlib 表达式，走 Qlib/NativeBackend 计算（现役链路，可审计）；
    ch:     只有 duckdb/ClickHouse 表达式，须走 batch_compute（ClickHouse 通路）；
    unknown: 无任何表达式，无法补算（需人工重写）。
    """
    qlib_expr = str((expr_map or {}).get("qlib") or "").strip()
    if qlib_expr:
        return "native"
    if str((expr_map or {}).get("duckdb") or "").strip():
        return "ch"
    return "unknown"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="metadata_only 因子补算路径规划（只读）")
    ap.add_argument("--out", default="", help="输出 CSV 路径；空则只打印汇总")
    ap.add_argument("--limit", type=int, default=0, help="最多输出多少条（0=全部）")
    ap.add_argument("--path", choices=["native", "ch", "unknown", ""], default="",
                    help="只输出指定补算路径的条目")
    ap.add_argument("--min-mb", type=float, default=0.0,
                    help="只输出归档体积不小于该值的条目（体积大者慎算）")
    args = ap.parse_args(argv)

    status = load_status()
    exprs = load_exprs()
    rows = []
    for name, rec in sorted(status.items()):
        if rec.get("status") != "metadata_only":
            continue
        mb = round(float(rec.get("archived_data_bytes") or 0) / 1024 ** 2, 1)
        if mb < args.min_mb:
            continue
        expr = exprs.get(name, {})
        path = classify(expr)
        if args.path and path != args.path:
            continue
        rows.append({
            "factor": name,
            "calc_path": path,
            "archived_mb": mb,
            "start_date": rec.get("start_date", ""),
            "end_date": rec.get("end_date", ""),
            "total_records": rec.get("total_records", 0),
            "qlib_expr": str(expr.get("qlib") or "")[:120],
        })
    if args.limit > 0:
        rows = rows[: args.limit]

    from collections import Counter
    print(f"metadata_only 总数: {sum(1 for v in status.values() if v.get('status') == 'metadata_only')}")
    print(f"有表达式的: {sum(1 for r in rows if r['qlib_expr'] or r['calc_path'] != 'unknown')} / 本次输出 {len(rows)} 条")
    print("补算路径分布:", dict(Counter(r["calc_path"] for r in rows)))
    print(f"体积合计(MB): {round(sum(r['archived_mb'] for r in rows), 1)}")
    if not args.out:
        for r in rows[:10]:
            print(f"  {r['factor']:<28} {r['calc_path']:<8} {r['archived_mb']:>7.1f}MB  {r['qlib_expr'][:60]}")
        print("（加 --out plan.csv 输出完整清单）")
        return 0

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()) if rows else ["factor"])
        w.writeheader()
        w.writerows(rows)
    print(f"已写出 {out}（{len(rows)} 行）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
