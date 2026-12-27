#!/usr/bin/env python3
"""因子库未入池因子粗筛（L0 结构门 + L1 统计门 + 暴露复核）。

[用途]
    因子库 YAML 里大量因子从未进入统一资产目录（factor_assets），也就从未被
    准入流程筛过。深评单条 5~10 分钟，全量跑不现实；本脚本先用 LiteEval 抽样
    面板（默认 500 股、2010-01-01 ~ 准入截止日前一天）把候选从几百条压到几十条，
    只让通过者进入深评/准入。

[两阶段]
    阶段一（默认）：
        grammar 解析 → 抽样面板求值 → 覆盖率/唯一值/周频 IC/ICIR-NW/胜率
        门槛全部取自 pipeline_config.FAMILY_CORE_THRESHOLDS 与 factor_screen 覆盖率口径。
    阶段二（--exposure）：
        读取阶段一 CSV，只对 gate_l1 通过者补价格暴露（price_r2/resid_keep）、
        可交易性（trade_ok/size_r2/turnover/ls_net_oos）；quality/value 额外算
        indmv_ic/indmv_icir（行业+市值双正交），用于替换裸 IC 判定。

[入参]
    --limit N          冒烟：只跑前 N 条
    --names a,b,c      只跑指定因子名
    --n-instruments    抽样股票数（默认 500；quality/value 行业正交建议 800）
    --out              输出 CSV 路径（默认 factor_data/mining/library_screen_<日期>.csv）
    --exposure --in    阶段二模式

[出参]
    CSV 列：name/family/horizon/status/reason/coverage/nunique/ic/icir_nw/win_rate/
            n_weeks/gate_cov/gate_nunique/gate_ic/gate_icir/gate_winrate/gate_l1
    status 取值：
        ok          求值成功
        parse_fail  grammar 解析失败（含空表达式、legacy 语法）
        eval_fail   解析通过但求值失败（多为未登记算子名/窗口参数）
        no_field    依赖抽样面板没有的字段

[边界与异常]
    - 单条失败只记录原因，不中断整批（fail-closed 由后续准入负责）；
    - 抽样面板不含财务表外字段与两融/龙虎榜等另类数据，缺字段因子标记 no_field；
    - 覆盖率分母用“标签非缺失的样本”，与 LiteEval.metrics_from_wide 口径一致。

[示例]
    python scripts/mining/screen_library_factors.py --limit 8
    python scripts/mining/screen_library_factors.py
    python scripts/mining/screen_library_factors.py --exposure --in <阶段一.csv> --out <阶段二.csv>
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
import yaml

from qlworks.mining import grammar as G
from qlworks.mining.lite_eval import LiteEval
from qlworks.pipeline_config import FAMILY_CORE_THRESHOLDS, FAMILY_DEFAULT_HORIZON

LIB_DIR = ROOT / "factor_data" / "factor_library"
DB = ROOT / "factor_data" / "mining" / "trials.db"

# 家族 → YAML 文件（与 factor_screen.FAMILY_FILE 一致，另加 other）
FAMILY_FILES = {
    "quality_factors.yaml": "quality",
    "value_factors.yaml": "value",
    "momentum_price_factors.yaml": "momentum_price",
    "sentiment_factors.yaml": "sentiment",
    "risk_factors.yaml": "risk",
    "other_factors.yaml": "other",
}
# 覆盖率下限：quality/sentiment 有家族特例，其余用通用 0.85（factor_screen CONFIG）
MIN_COVERAGE = {"quality": 0.75, "sentiment": 0.55}
MIN_COVERAGE_DEFAULT = 0.85
MIN_NUNIQUE = 50


def catalog_names() -> set[str]:
    """读取资产目录中登记的全部因子名（任何 status 都表示“已进目录”）。

    入参: 无
    出参: 因子名集合；trials.db 不可读时返回空集合（调用方会因此把全库当候选）。
    边界: 只读，不修改目录状态。
    """
    if not DB.exists():
        return set()
    con = sqlite3.connect(DB)
    try:
        return {r[0] for r in con.execute("SELECT name FROM factor_assets")}
    finally:
        con.close()


def load_library_factors() -> list[dict]:
    """按家族 YAML 扫描因子库。

    入参: 无
    出参: [{name, family, expr, horizon}]，expr 取 expression.qlib（字符串写法原样承接）。
    边界: 表达式为空也返回，交由解析阶段记 parse_fail。
    """
    out = []
    for fname, family in FAMILY_FILES.items():
        path = LIB_DIR / fname
        if not path.exists():
            continue
        doc = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        for fd in doc.get("factors") or []:
            name = fd.get("name")
            if not name:
                continue
            expr = fd.get("expression")
            if isinstance(expr, dict):
                expr = expr.get("qlib", "")
            out.append({
                "name": str(name),
                "family": family,
                "expr": str(expr or ""),
                "horizon": int(FAMILY_DEFAULT_HORIZON.get(family, 5)),
            })
    return out


def gates_for(family: str) -> dict:
    """家族粗筛门槛（IC/ICIR/胜率/覆盖率）。

    入参: family 家族名
    出参: dict(ic_min, icir_min, win_rate_min, min_coverage)；未知家族回落量价口径。
    边界: risk 家族 ic/icir/win_rate 为 None，表示不参与 Alpha 比拼（只判可算/覆盖）。
    """
    thr = FAMILY_CORE_THRESHOLDS.get(family, FAMILY_CORE_THRESHOLDS["momentum_price"])
    return {
        "ic_min": thr["ic_min"],
        "icir_min": thr["icir_min"],
        "win_rate_min": thr["win_rate_min"],
        "min_coverage": MIN_COVERAGE.get(family, MIN_COVERAGE_DEFAULT),
    }


def stage_one(args) -> int:
    """阶段一：求值 + L1 统计门。返回 0 表示正常结束。"""
    cat = catalog_names()
    lib = load_library_factors()
    lib_names = {f["name"] for f in lib}
    pending = [f for f in lib if f["name"] not in cat]
    print(f"  库内定义 {len(lib_names)} 条，已进目录 {len(lib_names & cat)} 条，未入池 {len(pending)} 条")
    if args.names:
        want = {s.strip() for s in args.names.split(",") if s.strip()}
        pending = [f for f in pending if f["name"] in want]
    if args.limit:
        pending = pending[: args.limit]

    lite = LiteEval(n_instruments=args.n_instruments)
    print("  准备抽样面板（首次可能分钟级）...", flush=True)
    lite.prepare()
    print(f"  样本股票 {len(lite.instruments)} 只，面板字段 {len(lite.panel)} 个", flush=True)

    results = []
    for i, f in enumerate(pending, 1):
        fam, h = f["family"], f["horizon"]
        rec = {"name": f["name"], "family": fam, "horizon": h, "expr": f["expr"]}
        try:
            node = G.parse(f["expr"])
        except Exception as exc:  # noqa: BLE001 语法失败不中断整批
            rec.update({"status": "parse_fail", "reason": f"{type(exc).__name__}: {exc}"[:180]})
            results.append(rec)
            print(f"  [{i}/{len(pending)}] {f['name']:26s} 解析失败: {exc}", flush=True)
            continue
        try:
            lite.use_horizon(h)
            lite._ensure_label_wide()
            y_np = lite._label_wide.to_numpy(dtype="float64")
            wide = G.evaluate(node, lite.panel, memo=lite._sub_cache)
            wide = wide.reindex(index=lite._label_wide.index, columns=lite._label_wide.columns)
            v = wide.to_numpy(dtype="float64")
            finite = np.isfinite(v)
            y_valid = np.isfinite(y_np).sum()
            cov = float((finite & np.isfinite(y_np)).sum()) / y_valid if y_valid else 0.0
            nuniq = int(np.unique(v[finite]).size)
            daily_ic = lite._daily_ic_wide({f["name"]: wide})
            metrics, _ = lite._metrics_core(
                daily_ic, pd.Series({f["name"]: cov}), pd.Series({f["name"]: nuniq}), [f["name"]]
            )
            m = metrics.iloc[0]
            ic = float(m["ic"]) if pd.notna(m["ic"]) else None
            icir = float(m["icir_nw"]) if pd.notna(m["icir_nw"]) else None
            wr = float(m["win_rate"]) if pd.notna(m["win_rate"]) else None
            rec.update({
                "status": "ok",
                "coverage": round(cov, 4),
                "nunique": nuniq,
                "ic": round(ic, 5) if ic is not None else None,
                "icir_nw": round(icir, 4) if icir is not None else None,
                "icir_raw": round(float(m["icir_raw"]), 4) if pd.notna(m["icir_raw"]) else None,
                "win_rate": round(wr, 4) if wr is not None else None,
                "n_weeks": int(m["n_weeks"]),
            })
            g = gates_for(fam)
            gate_cov = cov >= g["min_coverage"]
            gate_uq = nuniq >= MIN_NUNIQUE
            gate_ic = True if g["ic_min"] is None else abs(ic or 0.0) >= g["ic_min"]
            gate_icir = True if g["icir_min"] is None else abs(icir or 0.0) >= g["icir_min"]
            gate_wr = True if g["win_rate_min"] is None else (wr or 0.0) >= g["win_rate_min"]
            rec.update({
                "gate_cov": gate_cov, "gate_nunique": gate_uq,
                "gate_ic": gate_ic, "gate_icir": gate_icir, "gate_winrate": gate_wr,
                "gate_l1": all([gate_cov, gate_uq, gate_ic, gate_icir, gate_wr]),
            })
            print(f"  [{i}/{len(pending)}] {f['name']:26s} cov={cov:.3f} "
                  f"ic={rec['ic']} icir={rec['icir_nw']} l1={rec['gate_l1']}", flush=True)
        except KeyError as exc:
            rec.update({"status": "no_field", "reason": str(exc)[:180]})
            print(f"  [{i}/{len(pending)}] {f['name']:26s} 缺字段: {exc}", flush=True)
        except Exception as exc:  # noqa: BLE001 求值失败不中断整批
            rec.update({"status": "eval_fail", "reason": f"{type(exc).__name__}: {exc}"[:180]})
            print(f"  [{i}/{len(pending)}] {f['name']:26s} 求值失败: {exc}", flush=True)
        results.append(rec)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).to_csv(out_path, index=False, encoding="utf-8-sig")
    ok = [r for r in results if r["status"] == "ok"]
    l1 = [r for r in ok if r.get("gate_l1")]
    print(f"\n  写出 {out_path}")
    print(f"  可算 {len(ok)} | 解析失败 {sum(r['status']=='parse_fail' for r in results)} | "
          f"求值失败 {sum(r['status']=='eval_fail' for r in results)} | "
          f"缺字段 {sum(r['status']=='no_field' for r in results)} | L1 通过 {len(l1)}")
    # [落盘口 2026-12-27] 粗筛结论必须进账本，否则"筛过被否"与"从没筛过"无法区分：
    # ① 事件流水 stage=screened（逐条记录 status/reason/指标/证据路径）
    # ② warehouse/<name>/meta.json 回写 verdict（fast_reject 或 screened_pass），
    #    只写原本为空的 verdict，不覆盖已有结论。
    _persist_screen_results(results, out_path)
    return 0


def _persist_screen_results(results: list[dict], csv_path: Path) -> None:
    """把粗筛结果写进事件流水与因子仓库 verdict 字段（幂等、只补空值）。

    入参：
        results: 阶段一逐因子记录（含 name/family/horizon/status/reason/gate_l1 等）。
        csv_path: 本次粗筛 CSV 路径，写入事件的 artifact_path 便于回溯证据。
    出参：无（失败只打印提示，不影响粗筛本身）。
    边界：
        未在 warehouse 下建目录的因子只写事件，不新建目录（避免造空壳）；
        已有非空 verdict 的因子不覆盖，仅在事件流水追加新一条，保留历史结论。
    """
    try:
        from qlworks.mining import stage_events as SE
    except Exception as exc:  # noqa: BLE001
        print(f"  [落盘] 事件流水不可用，仅保留 CSV: {exc}")
        return

    root = Path(__file__).resolve().parents[2]
    wh = root / "factor_data" / "warehouse"
    n_event = 0
    n_verdict = 0
    for r in results:
        name = str(r.get("name") or "")
        if not name:
            continue
        status = str(r.get("status") or "")
        l1_pass = bool(r.get("gate_l1"))
        passed = status == "ok" and l1_pass
        reason_code = status if status != "ok" else ("l1_fail" if not l1_pass else "")
        metrics = {
            k: r.get(k) for k in ("coverage", "nunique", "ic", "icir_nw", "win_rate", "n_weeks",
                                  "gate_cov", "gate_nunique", "gate_ic", "gate_icir", "gate_winrate")
            if r.get(k) is not None and not pd.isna(r.get(k))
        }
        if SE.record_event(
            name, "screened", "pass" if passed else "fail",
            reason_code=reason_code,
            reason_text=str(r.get("reason") or "")[:500],
            metrics=metrics,
            thresholds={"gate_l1": l1_pass},
            engine="screen_library_factors.py",
            artifact_path=str(csv_path),
        ):
            n_event += 1
        meta_path = wh / name / "meta.json"
        if not meta_path.exists():
            continue
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001 单条脏 meta 不影响整批
            continue
        if str(meta.get("verdict") or ""):
            continue
        meta["verdict"] = "screened_pass" if passed else "fast_reject"
        meta["verdict_reason"] = str(r.get("reason") or reason_code or "")[:300]
        meta["verdict_source"] = "screen_library_factors.stage_one"
        meta["screened_at"] = pd.Timestamp.now().isoformat(timespec="seconds")
        try:
            meta_path.write_text(
                json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            n_verdict += 1
        except Exception as exc:  # noqa: BLE001
            print(f"  [落盘] {name} verdict 回写失败: {exc}")
    print(f"  [落盘] 事件 {n_event} 条 / verdict 回写 {n_verdict} 条")


def stage_two(args) -> int:
    """阶段二：对 L1 通过者补价格暴露 / 可交易性 / 行业市值正交指标。"""
    df = pd.read_csv(args.inp)
    cand = df[(df.status == "ok") & (df.gate_l1 == True)]  # noqa: E712
    print(f"  二阶段暴露复核：{len(cand)} 条 L1 通过者", flush=True)
    expr_map = {f["name"]: f for f in load_library_factors()}
    lite = LiteEval(n_instruments=args.n_instruments)
    lite.prepare()

    out = []
    for i, r in enumerate(cand.to_dict("records"), 1):
        fam, h = r["family"], int(r["horizon"])
        rec = dict(r)
        try:
            lite.use_horizon(h)
            node = G.parse(expr_map[r["name"]]["expr"])
            wide = G.evaluate(node, lite.panel, memo=lite._sub_cache)
            # quality/value 才做行业+市值正交；量价族正交后 IC 反而更强，不做
            indmv = None if fam in ("quality", "value") else []
            metrics, _ = lite.metrics_from_wide({r["name"]: wide}, horizon=h, indmv_names=indmv)
            m = metrics.iloc[0]
            for c in ("price_r2", "resid_keep", "indmv_ic", "indmv_icir",
                      "size_r2", "turnover", "ls_net_oos", "trade_ok", "exposure_ok"):
                if c in m.index:
                    v = m[c]
                    if isinstance(v, (int, float, np.floating)) and pd.notna(v):
                        rec[c] = round(float(v), 4)
                    else:
                        rec[c] = v
            print(f"  [{i}/{len(cand)}] {r['name']:26s} price_r2={rec.get('price_r2')} "
                  f"resid_keep={rec.get('resid_keep')} expo_ok={rec.get('exposure_ok')}", flush=True)
        except Exception as exc:  # noqa: BLE001 单条失败只记录
            rec["expo_error"] = f"{type(exc).__name__}: {exc}"[:160]
            print(f"  [{i}/{len(cand)}] {r['name']:26s} 暴露复核失败: {exc}", flush=True)
        out.append(rec)

    out_path = Path(args.out)
    pd.DataFrame(out).to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"\n  写出 {out_path}")
    return 0


def stage_three(args) -> int:
    """阶段三：对暴露+可交易性均通过的因子做冗余聚类，给出送审短名单。

    入参: args.inp = 阶段二结果 CSV；args.threshold = |Spearman corr| 冗余红线（默认 0.70）
    出参: 短名单 CSV（保留为每簇优先级最高者）与相关系数矩阵 CSV
    边界: 贪心聚类——按 |ICIR| 从高到低遍历，与任一已保留者 |corr| ≥ 阈值即剔除；
          只做候选内部去冗余，与已入池因子的同质门仍由 pre_admit_audit 负责。
    """
    df = pd.read_csv(args.inp)
    if "exposure_ok" in df.columns:
        df = df[(df.exposure_ok == True)]  # noqa: E712
    if "trade_ok" in df.columns:
        df = df[df.trade_ok == True]  # noqa: E712
    print(f"  冗余聚类输入 {len(df)} 条（暴露/可交易均过）", flush=True)

    expr_map = {f["name"]: f["expr"] for f in load_library_factors()}
    lite = LiteEval(n_instruments=args.n_instruments)
    lite.prepare()

    wides = {}
    for r in df.to_dict("records"):
        lite.use_horizon(int(r["horizon"]))
        node = G.parse(expr_map[r["name"]])
        wide = G.evaluate(node, lite.panel, memo=lite._sub_cache)
        wides[r["name"]] = wide.reindex(index=lite._label_wide.index,
                                       columns=lite._label_wide.columns)
    stacked = pd.DataFrame({n: w.stack() for n, w in wides.items()})
    corr = stacked.corr(method="spearman", min_periods=200)

    priority = df.assign(k=df.icir_nw.abs()).sort_values("k", ascending=False)["name"].tolist()
    keep, dropped = [], {}
    for name in priority:
        hit = None
        for k in keep:
            c = corr.loc[name, k]
            if abs(c) >= args.threshold:
                hit = (k, float(c))
                break
        if hit:
            dropped[name] = hit
        else:
            keep.append(name)

    print(f"  {len(df)} 条 → 保留 {len(keep)} 条（|corr| >= {args.threshold} 视为同源）")
    short = df[df.name.isin(keep)].copy()
    short["dup_of"] = short.name.map(lambda n: dropped.get(n, ("", 0.0))[1])
    short = short.sort_values(short.icir_nw.abs().name, key=lambda s: s.abs(), ascending=False)
    cols = [c for c in ("name", "family", "horizon", "coverage", "ic", "icir_nw", "win_rate",
                        "price_r2", "resid_keep", "indmv_ic", "indmv_icir", "size_r2", "trade_ok")
            if c in short.columns]
    out_path = Path(args.out)
    short[cols].to_csv(out_path, index=False, encoding="utf-8-sig")
    corr.to_csv(Path(args.corr_out) if args.corr_out else out_path.with_name(out_path.stem + "_corr.csv"),
                encoding="utf-8-sig")
    print(short[cols].to_string(index=False))
    print(f"\n  写出 {out_path}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="因子库未入池因子粗筛")
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 条（冒烟用）")
    ap.add_argument("--names", default="", help="逗号分隔的因子名，只跑这些")
    ap.add_argument("--n-instruments", type=int, default=500, help="抽样股票数（默认 500）")
    ap.add_argument("--out", default=str(ROOT / "factor_data" / "mining"
                                         / f"library_screen_{date.today():%Y%m%d}.csv"))
    ap.add_argument("--exposure", action="store_true", help="阶段二：补暴露/可交易性指标")
    ap.add_argument("--redundancy", action="store_true", help="阶段三：冗余聚类出送审短名单")
    ap.add_argument("--threshold", type=float, default=0.70, help="阶段三冗余红线 |corr|（默认 0.70）")
    ap.add_argument("--corr-out", default="", help="阶段三相关系数矩阵输出路径")
    ap.add_argument("--in", dest="inp", default="", help="阶段一/二结果 CSV（--exposure/--redundancy 必填）")
    args = ap.parse_args()

    if (args.exposure or args.redundancy) and not args.inp:
        print("--exposure / --redundancy 必须配合 --in 指定上一阶段结果 CSV", file=sys.stderr)
        return 2
    if args.exposure:
        return stage_two(args)
    if args.redundancy:
        return stage_three(args)
    return stage_one(args)


if __name__ == "__main__":
    raise SystemExit(main())
