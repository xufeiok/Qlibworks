"""
deferred 试次审计（只读）

用途:
    统计账本中 verdict in ('deferred','risk_deferred') 的试次构成与质量分布，
    回答"这批因子到底是被当日配额截断的优质候选，还是历史口径不同导致的残留"，
    为 --revive-deferred 抽取规模与 --quota 调整提供数据依据。
    risk_deferred 是 risk 家族过独立风控门却未被 --risk-quota 放行的条目，单独计数，
    以便把"alpha 候选缺额"与"风控堆积"分开看。

入参:
    --db        账本路径，默认 factor_data/mining/trials.db
    --output    可选，把统计结果写成 JSON 的路径（默认只打印）
    --top       批次表最多展示多少个运行日，默认 12

出参:
    打印 markdown 表格片段；--output 指定时另写 JSON。

边界:
    以只读 URI (mode=ro) 打开数据库，绝不写入、不触发 ledger 的 ALTER 迁移；
    旧口径试次可能没有 gate_json，统计中单独标注完备率。

异常:
    账本不存在或非 SQLite 时抛 FileNotFoundError / RuntimeError 并由调用方退出。
"""
from __future__ import annotations

import argparse
import json
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DB = ROOT / "factor_data" / "mining" / "trials.db"
# 未进下游的候选名册：deferred=alpha 家族被配额截断，risk_deferred=risk 家族被风控配额拦下
DEFERRED_VERDICTS = ("deferred", "risk_deferred")


def _pct(values: List[float], q: float) -> float:
    """返回分位数；空列表返回 NaN（用 None 表示）。"""
    if not values:
        return None
    s = sorted(values)
    idx = min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))
    return round(s[idx], 6)


def _num(v: Any) -> float | None:
    """安全转 float，非数值返回 None。"""
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if x == x else None  # 过滤 NaN


def _stats(rs) -> Dict[str, Any]:
    """对一批试次行计算 |IC| / |ICIR| / coverage / n_weeks / max_corr 分位数。"""
    ic = [abs(x) for x in (_num(r["ic_mean"]) for r in rs) if x is not None]
    icir = [abs(x) for x in (_num(r["icir"]) for r in rs) if x is not None]
    cov = [_num(r["coverage"]) for r in rs]
    cov = [x for x in cov if x is not None]
    nw = [_num(r["n_weeks"]) for r in rs]
    nw = [x for x in nw if x is not None]
    mc = [_num(r["max_corr_inlib"]) for r in rs]
    mc = [x for x in mc if x is not None]
    return {
        "n_rows": len(rs),
        "n_fingerprints": len({r["fingerprint"] for r in rs}),
        "abs_ic": {"p25": _pct(ic, 0.25), "p50": _pct(ic, 0.50),
                   "p75": _pct(ic, 0.75), "p90": _pct(ic, 0.90)},
        "abs_icir": {"p25": _pct(icir, 0.25), "p50": _pct(icir, 0.50),
                     "p75": _pct(icir, 0.75), "p90": _pct(icir, 0.90)},
        "coverage": {"p25": _pct(cov, 0.25), "p50": _pct(cov, 0.50),
                     "min": _pct(cov, 0.0)},
        "n_weeks": {"p25": _pct(nw, 0.25), "p50": _pct(nw, 0.50),
                    "max": _pct(nw, 1.0)},
        "max_corr_inlib": {"p25": _pct(mc, 0.25), "p50": _pct(mc, 0.50),
                           "p90": _pct(mc, 0.90), "max": _pct(mc, 1.0)},
    }


def collect(db_path: Path, top_days: int = 12) -> Dict[str, Any]:
    """读取并汇总账本统计。"""
    if not db_path.exists():
        raise FileNotFoundError(f"账本不存在: {db_path}")
    try:
        con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    except sqlite3.Error as exc:  # noqa: BLE001
        raise RuntimeError(f"无法以只读方式打开账本: {exc}") from exc
    con.row_factory = sqlite3.Row
    try:
        rows = con.execute(
            "SELECT trial_id, fingerprint, family, horizon, verdict, coverage,"
            " ic_mean, icir, n_weeks, max_corr_inlib, gate_json, created_at"
            " FROM trials ORDER BY trial_id"
        ).fetchall()
    finally:
        con.close()

    verdict_counts = Counter(r["verdict"] for r in rows)
    by_day: Dict[str, Counter] = defaultdict(Counter)
    for r in rows:
        by_day[str(r["created_at"])[:10]][r["verdict"]] += 1

    deferred = [r for r in rows if r["verdict"] in DEFERRED_VERDICTS]
    admitted = [r for r in rows if r["verdict"] in ("admit", "computed")]

    def stats(rs) -> Dict[str, Any]:
        return _stats(rs)

    fam_h: Counter = Counter()
    fam_only: Counter = Counter()
    fam_rows: Dict[str, List[Any]] = defaultdict(list)
    gate_json_n = 0
    for r in deferred:
        fam_h[(r["family"] or "?", int(r["horizon"] or 0))] += 1
        fam_only[r["family"] or "?"] += 1
        fam_rows[r["family"] or "?"].append(r)
        if r["gate_json"]:
            gate_json_n += 1

    months: Counter = Counter()
    for r in deferred:
        months[str(r["created_at"])[:7]] += 1

    days_sorted = sorted(by_day.items(), key=lambda kv: kv[0], reverse=True)[:top_days]
    top_batches = [
        {"date": d, "total": sum(c.values()),
         "deferred": c.get("deferred", 0),
         "risk_deferred": c.get("risk_deferred", 0),
         "computed": c.get("computed", 0),
         "admit": c.get("admit", 0),
         "fast_reject": c.get("fast_reject", 0),
         "redundant": c.get("redundant", 0)}
        for d, c in days_sorted
    ]

    return {
        "db": str(db_path),
        "n_trials": len(rows),
        "verdict_counts": dict(verdict_counts.most_common()),
        "deferred": {
            "stats": stats(deferred),
            "verdict_split": {v: sum(1 for r in deferred if r["verdict"] == v)
                              for v in DEFERRED_VERDICTS},
            "by_family": dict(fam_only.most_common()),
            "by_family_stats": {fam: _stats(rs) for fam, rs in
                                sorted(fam_rows.items(), key=lambda kv: -len(kv[1]))},
            "by_family_horizon": {f"{f}_{h}d": n for (f, h), n in fam_h.most_common()},
            "by_month": dict(sorted(months.items())),
            "gate_json_present": gate_json_n,
            "gate_json_rate": round(gate_json_n / len(deferred), 4) if deferred else 0.0,
        },
        "admitted_plus_computed": stats(admitted),
        "batches": top_batches,
    }


def render(res: Dict[str, Any]) -> str:
    """把统计结果渲染成 markdown 片段。"""
    out: List[str] = []
    out.append(f"- 账本：`{res['db']}`，试次总数 **{res['n_trials']}**")
    out.append("")
    out.append("| verdict | 条数 | 占比 |")
    out.append("|---|---|---|")
    for k, v in res["verdict_counts"].items():
        out.append(f"| `{k}` | {v} | {v / res['n_trials']:.2%} |")

    d = res["deferred"]
    s = d["stats"]
    spl = d.get("verdict_split") or {}
    out.append("")
    out.append(f"### 未进下游候选质量分布（行 {s['n_rows']} / 唯一指纹 {s['n_fingerprints']}；"
               f"deferred {spl.get('deferred', 0)} + risk_deferred {spl.get('risk_deferred', 0)}）")
    out.append("")
    out.append("| 指标 | p25 | p50 | p75 | p90 | 其他 |")
    out.append("|---|---|---|---|---|---|")
    for name, key in (("\\|IC\\|", "abs_ic"), ("\\|ICIR\\|", "abs_icir")):
        v = s[key]
        out.append(f"| {name} | {v['p25']} | {v['p50']} | {v['p75']} | {v['p90']} | — |")
    v = s["coverage"]
    out.append(f"| coverage | {v['p25']} | {v['p50']} | — | — | min={v['min']} |")
    v = s["n_weeks"]
    out.append(f"| n_weeks | {v['p25']} | {v['p50']} | — | — | max={v['max']} |")
    v = s["max_corr_inlib"]
    out.append(f"| max_corr_inlib | {v['p25']} | {v['p50']} | — | {v['p90']} | max={v['max']} |")

    a = res["admitted_plus_computed"]
    out.append("")
    out.append("### 对照：admit + computed")
    out.append("")
    out.append("| 指标 | p25 | p50 | p75 | p90 |")
    out.append("|---|---|---|---|---|")
    out.append(f"| \\|IC\\| | {a['abs_ic']['p25']} | {a['abs_ic']['p50']} | {a['abs_ic']['p75']} | {a['abs_ic']['p90']} |")
    out.append(f"| \\|ICIR\\| | {a['abs_icir']['p25']} | {a['abs_icir']['p50']} | {a['abs_icir']['p75']} | {a['abs_icir']['p90']} |")

    out.append("")
    out.append("### deferred 按家族")
    out.append("")
    out.append("| 家族 | 条数 | 唯一指纹 | \\|IC\\| p50 | \\|ICIR\\| p50 | max_corr p50 |")
    out.append("|---|---|---|---|---|---|")
    for k, v in d["by_family"].items():
        fs = d["by_family_stats"][k]
        out.append(f"| {k} | {v} | {fs['n_fingerprints']} | {fs['abs_ic']['p50']} "
                   f"| {fs['abs_icir']['p50']} | {fs['max_corr_inlib']['p50']} |")

    out.append("")
    out.append("### deferred 按家族×周期")
    out.append("")
    out.append("| 分组 | 条数 |")
    out.append("|---|---|")
    for k, v in d["by_family_horizon"].items():
        out.append(f"| {k} | {v} |")

    out.append("")
    out.append(f"### gate_json 完备率：{d['gate_json_present']}/{s['n_rows']} = {d['gate_json_rate']:.2%}")
    out.append("")
    out.append("### 最近批次（每批被配额截断的候选数量）")
    out.append("")
    out.append("| 运行日 | 试次 | fast_reject | redundant | deferred | risk_deferred | computed | admit |")
    out.append("|---|---|---|---|---|---|---|---|")
    for b in res["batches"]:
        out.append(f"| {b['date']} | {b['total']} | {b['fast_reject']} | {b['redundant']} "
                   f"| {b['deferred']} | {b['risk_deferred']} | {b['computed']} | {b['admit']} |")
    return "\n".join(out)


def main() -> int:
    ap = argparse.ArgumentParser(description="deferred 试次只读审计")
    ap.add_argument("--db", default=str(DEFAULT_DB), help="账本路径")
    ap.add_argument("--output", default="", help="可选：JSON 输出路径")
    ap.add_argument("--top", type=int, default=12, help="批次表展示的运行日数量")
    args = ap.parse_args()

    res = collect(Path(args.db), top_days=max(1, args.top))
    print(render(res))
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n[deferred-audit] 已写入: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
