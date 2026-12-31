"""watchlist 候补影子监测：对替补池因子计算 2023+ 样本外 IC，保持候补数据新鲜。

背景:
    挖掘增量供给枯竭后，watchlist 候补是唯一备用弹药；但候补因子未物化
    （warehouse storage_state=metadata_only），若不持续监测，将来 champion
    衰减需要换位时既无 OOS 数据也无近期表现记录。本脚本每轮"顺带"刷新候补
    的 OOS IC 序列，为 champion–challenger 替换机制预置数据基础。

口径（与 audit_admitted_factors OOS 审计对齐）:
    - 区间: 2023-01-01 ~ 数据最新日（测试期数据，仅监测不参与任何准入决策）
    - 面板: LiteEval 800 股抽样（seed=7），与暴露审计同源，抽样噪声为已知局限
    - 标签: LiteEval 内部 DK_L 中性化标签（base 口径），按 horizon 分组
    - 指标: IC / ICIR_NW / t_nw / 分年 IC（calc_ic_stats 同实现）

输入:
    factor_data/registry/candidate_pool.json  watchlist 分区（仅 M_ 挖掘候补）
    factor_data/mining/scratch/<name>/meta.json  表达式与周期真源

输出:
    factor_data/reports/watchlist_shadow/latest.json  本轮全量记录（含缓存签名）
    factor_data/reports/watchlist_shadow/history.jsonl  每轮一行摘要（追加）

用法:
    python scripts/mining/watchlist_shadow.py
    python scripts/mining/watchlist_shadow.py --limit 10   # 只测前 N 条（调试）

注意:
    - 只读候选池与 scratch 元数据，零写入账本；输出仅进 reports 目录。
    - 表达式缺失/求值失败的候补记录 error，不中断整轮。
    - 本脚本不是退役/准入依据，只维持候补 OOS 数据新鲜度。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from qlworks.config import QLIB_DATA_DIR                       # noqa: E402
from qlworks.evaluation.ic_analysis import calc_ic_stats       # noqa: E402
from qlworks.mining import grammar as G                        # noqa: E402
from qlworks.mining.lite_eval import LiteEval                  # noqa: E402

CANDIDATE_POOL = ROOT / "factor_data" / "registry" / "candidate_pool.json"
SCRATCH_DIR = ROOT / "factor_data" / "mining" / "scratch"
REPORT_DIR = ROOT / "factor_data" / "reports" / "watchlist_shadow"

OOS_START = "2023-01-01"
LITE_N = 800                  # 与暴露审计同源抽样规模
PANEL_SEED = 7


def load_watchlist(limit: int | None = None) -> list[dict]:
    """从候选池 watchlist 分区取 M_ 候补，补齐表达式/周期/家族。

    出参: [{"name", "expression", "horizon", "family", "tier"}]；
    边界: 表达式缺失的候补跳过并打印原因（常见于手工登记的旧条目）。
    """
    pool = json.loads(CANDIDATE_POOL.read_text(encoding="utf-8"))
    items = [e for e in pool.get("watchlist", []) if str(e.get("name", "")).startswith("M_")]
    out: list[dict] = []
    for e in items:
        meta_path = SCRATCH_DIR / e["name"] / "meta.json"
        if not meta_path.is_file():
            print(f"[跳过] {e['name']}: scratch 元数据缺失")
            continue
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        expr = (meta.get("expression") or {}).get("qlib")
        if not expr:
            print(f"[跳过] {e['name']}: 表达式缺失")
            continue
        out.append({
            "name": e["name"],
            "expression": expr,
            "horizon": int(meta.get("label_horizon") or 5),
            "family": meta.get("family") or e.get("category") or "",
            "tier": meta.get("evaluation_tier") or e.get("tier") or "",
        })
    return out[:limit] if limit else out


def _oos_sig(expression: str, horizon: int, oos_end: str) -> str:
    """缓存签名：表达式+周期+OOS 终点变化才重算。"""
    return f"shadow|{expression}|h{int(horizon)}|{oos_end}"


def run_shadow(items: list[dict], cached: dict[str, dict] | None = None) -> dict:
    """对候补批量计算 OOS IC；签名一致直接复用缓存。

    出参: {"oos_start", "oos_end", "records": {name: {...}}, "seconds", "n_eval"}
    异常: 单因子求值失败记录 error 字段，不中断。
    """
    t0 = time.monotonic()
    import qlib
    from qlib.config import REG_CN
    from qlib.data import D

    qlib.init(provider_uri=str(QLIB_DATA_DIR), region=REG_CN, joblib_backend="threading")
    cal = D.calendar(start_time=OOS_START)
    if len(cal) == 0:
        return {"error": "qlib 日历为空", "records": {}}
    oos_end = str(pd.Timestamp(cal[-1]))[:10]

    records: dict[str, dict] = {}
    needed: dict[int, list[dict]] = {}
    for it in items:
        old = ((cached or {}).get(it["name"]) or {})
        sig = _oos_sig(it["expression"], it["horizon"], oos_end)
        if old.get("_sig") == sig:
            records[it["name"]] = dict(old)
        else:
            needed.setdefault(int(it["horizon"]), []).append(it)

    n_eval = sum(len(v) for v in needed.values())
    print(f"[影子] 候补 {len(items)} 条，缓存命中 {len(records)}，需计算 {n_eval}（OOS {OOS_START}~{oos_end}）")

    if needed:
        lite = LiteEval(n_instruments=LITE_N, start=OOS_START, end=oos_end, seed=PANEL_SEED)
        lite.prepare()
        print(f"[影子] 面板就绪 {time.monotonic() - t0:.1f}s "
              f"({len(lite.instruments)} 股 × {len(lite._dates)} 日)")
        for h, group in sorted(needed.items()):
            lite.use_horizon(h)
            lite._ensure_label_wide()
            # 按 name 建索引，避免循环变量晚绑定串档（曾致 base 字段全取组内末条）
            item_of = {it["name"]: it for it in group}
            wides: dict[str, pd.DataFrame] = {}
            for it in group:
                try:
                    node = G.parse(it["expression"])
                    wides[it["name"]] = G.evaluate(node, lite.panel)
                except Exception as exc:  # noqa: BLE001
                    records[it["name"]] = {**it, "error": f"LiteEval 求值失败: {exc}"}
            if not wides:
                continue
            daily = lite._daily_ic_wide(wides)
            for nm, w in wides.items():
                it = item_of[nm]
                ic_s = daily[nm].dropna() if nm in daily else pd.Series(dtype=float)
                base = {k: it[k] for k in ("name", "expression", "horizon", "family", "tier")}
                if ic_s.empty:
                    records[nm] = {**base,
                                   "_sig": _oos_sig(it["expression"], h, oos_end),
                                   "error": "OOS IC 序列为空"}
                    continue
                stats = calc_ic_stats(ic_s, annual_factor=252.0, horizon=h)
                stats.pop("ic_series", None)
                n_obs = int(ic_s.shape[0])
                t_nw = (stats.get("icir_nw") or 0.0) * np.sqrt(n_obs / 252.0) if n_obs else 0.0
                records[nm] = {
                    **base,
                    "ic_mean": round(float(stats.get("ic_mean") or 0.0), 5),
                    "icir_nw": round(float(stats.get("icir_nw") or 0.0), 4),
                    "t_nw": round(float(t_nw), 2),
                    "n_obs": n_obs,
                    "win_rate": round(float(stats.get("win_rate") or 0.0), 4),
                    "ic_by_year": {int(y): round(float(v), 5)
                                   for y, v in ic_s.groupby(ic_s.index.year).mean().items()},
                    "oos_start": OOS_START, "oos_end": oos_end,
                    "_sig": _oos_sig(it["expression"], h, oos_end),
                }

    print(f"[影子] 完成 {time.monotonic() - t0:.1f}s（实算 {n_eval} 条）")
    return {"oos_start": OOS_START, "oos_end": oos_end,
            "records": records, "seconds": round(time.monotonic() - t0, 1),
            "n_eval": n_eval, "n_total": len(items)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="watchlist 候补影子监测")
    ap.add_argument("--limit", type=int, default=None, help="只测前 N 条候补（调试用）")
    ap.add_argument("--skip-history", action="store_true", help="不追加 history.jsonl")
    args = ap.parse_args(argv)

    items = load_watchlist(args.limit)
    if not items:
        print("[影子] 无可用候补，退出")
        return 0

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    latest_path = REPORT_DIR / "latest.json"
    cached = {}
    if latest_path.is_file():
        try:
            cached = json.loads(latest_path.read_text(encoding="utf-8")).get("records", {})
        except Exception as exc:  # noqa: BLE001
            print(f"[影子] 既有结果损坏，忽略缓存: {exc}")

    result = run_shadow(items, cached)
    if result.get("error"):
        print(f"[影子] 失败: {result['error']}")
        return 1

    result["run_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    latest_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    if not args.skip_history:
        hist = REPORT_DIR / "history.jsonl"
        summary = {
            "run_at": result["run_at"], "oos_end": result["oos_end"],
            "n_total": result["n_total"], "n_eval": result["n_eval"],
            "ok": sum(1 for r in result["records"].values() if "error" not in r),
            "err": sum(1 for r in result["records"].values() if "error" in r),
            "top_abs_ic": sorted(
                ((nm, r.get("ic_mean")) for nm, r in result["records"].items()
                 if "ic_mean" in r),
                key=lambda kv: -abs(kv[1] or 0.0))[:5],
        }
        with hist.open("a", encoding="utf-8") as f:
            f.write(json.dumps(summary, ensure_ascii=False) + "\n")

    ok = [nm for nm, r in result["records"].items() if "error" not in r]
    print(f"[影子] 汇总: 成功 {len(ok)} / 失败 {len(result['records']) - len(ok)}")
    for nm in sorted(ok, key=lambda n: -abs((result["records"][n].get("ic_mean")) or 0))[:8]:
        r = result["records"][nm]
        print(f"  {nm} h{r['horizon']} {r['family']:14s} IC {r['ic_mean']:+.4f} "
              f"ICIR {r['icir_nw']:+.2f} t {r['t_nw']:+.1f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
