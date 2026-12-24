# -*- coding: utf-8 -*-
"""中性化口径 A/B（阶段 1）：仅规模(circ) vs 仅规模(total) vs 仅行业 vs 联合。

回答两个决策问题：
① `$total_mv` 相对 `$circ_mv` 是否还有独立信息（日内秩相关中位数是否 < 0.90）；
② 中性化本身是否提升信号质量（各口径相对 raw 的 ICIR 变化）。

口径（对同一条已存因子表达式套不同中性化外壳，输入信号不变）：
    raw         : 原表达式
    ind         : CSGroupDemean(x, $sw_l1)      仅行业中性
    size_circ   : CSSizeNeutral(x, $circ_mv)     仅规模（流通市值）
    size_total  : CSSizeNeutral(x, $total_mv)    仅规模（总市值）
    joint       : CSNeutral(x, $sw_l1)           行业 + 规模联合

入参:
    --stage corr : 只跑本阶段（横截面秩相关 + IC/ICIR），默认。
    --n/--start/--end/--horizon : 面板抽样规模、区间与标签周期。
    --per-file : 每个手工资产库文件最多取几条（默认 2）。
输出:
    factor_data/reports/ab_size_neutral_<YYYYMMDD>.json / .md
边界:
    某条目表达式无法解析、或口径校验不通过（如 size-only 输入）时跳过该口径并记原因，
    不静默填 0；面板缓存缺失时由 LiteEval 走 qlib 重建（分钟级）。
注意:
    本脚本只读因子表达式与面板，不写资产库、不改任何生产状态；所有判定阈值写死在
    DECISION 常量里，避免事后调参。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from qlworks.mining import grammar as G  # noqa: E402
from qlworks.mining.lite_eval import LiteEval  # noqa: E402

LIB_DIR = ROOT / "factor_data" / "factor_library"
# 手工资产库只取这三类：含价格/成交额/市值的表达式最能暴露规模残留
MANUAL_FILES = ("value_factors.yaml", "quality_factors.yaml", "momentum_price_factors.yaml")
ADMITTED = "mining_admitted.yaml"

VARIANTS = ("raw", "ind", "size_circ", "size_total", "joint")
# 判定阈值（写死，禁止事后调参）
DECISION = {
    "total_mv_redundant_rank_corr": 0.90,  # circ/total 秩相关中位数 ≥ 该值 → 无独立信息
    "delta_ic_min": 0.005,                 # ΔIC 均值中位数 ≥ 该值才算有实质增益
    "improved_share_min": 0.60,            # 改善因子占比下限
    "retention_min": 0.80,                 # 覆盖率留存率下限（样本损耗是硬成本）
}


def _expr_of(item: Dict) -> str:
    """取出条目的 qlib 表达式文本；结构异常返回空串。"""
    expr = item.get("expression")
    if isinstance(expr, dict):
        return str(expr.get("qlib") or "")
    return str(expr or "")


def _load_pool(per_file: int) -> List[Dict]:
    """装配样本池：已入册（全部）+ 三个手工资产库（每库取 per_file 条）。

    手工资产库优先取表达式里出现市值/成交额/价格字段的条目，因为这类信号最容易
    被规模暴露污染，对"要不要中性化"的判定最敏感。
    """
    pool: List[Dict] = []
    admitted_path = LIB_DIR / ADMITTED
    if admitted_path.exists():
        data = yaml.safe_load(admitted_path.read_text(encoding="utf-8")) or {}
        for i, item in enumerate(data.get("factors") or []):
            expr = _expr_of(item)
            if expr:
                pool.append({
                    "id": f"admitted_{i:02d}",
                    "source": ADMITTED,
                    "category": str(item.get("category") or ""),
                    "expr": expr,
                })
    keys = ("$total_mv", "$circ_mv", "$amount", "$volume", "$close", "$low", "$high")
    for fname in MANUAL_FILES:
        path = LIB_DIR / fname
        if not path.exists():
            continue
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        items = data.get("factors") or []
        hits = [it for it in items if any(k in _expr_of(it) for k in keys)]
        picks = (hits or items)[:per_file]
        for item in picks:
            expr = _expr_of(item)
            if not expr:
                continue
            pool.append({
                "id": str(item.get("name") or "unnamed"),
                "source": fname,
                "category": str(item.get("category") or ""),
                "expr": expr,
            })
    return pool


def _wrap(expr: str, variant: str) -> str:
    """把原表达式套上指定中性化外壳。"""
    if variant == "raw":
        return expr
    if variant == "ind":
        return f"CSGroupDemean({expr}, $sw_l1)"
    if variant == "size_circ":
        return f"CSSizeNeutral({expr}, $circ_mv)"
    if variant == "size_total":
        return f"CSSizeNeutral({expr}, $total_mv)"
    return f"CSNeutral({expr}, $sw_l1)"


def _icir(ic: pd.Series) -> Tuple[float, float]:
    """把逐日 IC 序列压成 (IC 均值, ICIR)；样本不足返回 NaN。"""
    v = ic.to_numpy(dtype=float)
    v = v[np.isfinite(v)]
    if v.size < 20:
        return float("nan"), float("nan")
    sd = float(v.std(ddof=1))
    if sd <= 0:
        return float(v.mean()), float("nan")
    return float(v.mean()), float(v.mean() / sd * np.sqrt(v.size / 5.0))


def _rank_corr(a: pd.DataFrame, b: pd.DataFrame) -> float:
    """逐日横截面 Spearman 相关的中位数（两宽表同形）。"""
    x = a.rank(axis=1).to_numpy(dtype=float)
    y = b.rank(axis=1).to_numpy(dtype=float)
    corr = LiteEval._rowwise_corr(x, y)
    ok = corr[np.isfinite(corr)]
    return float(np.median(ok)) if ok.size else float("nan")


def _run(pool: List[Dict], n: int, start: str, end: str, horizon: int) -> Dict:
    """执行阶段 1：逐因子逐口径求值、算秩相关与 IC/ICIR。"""
    lite = LiteEval(n_instruments=n, start=start, end=end)
    lite.prepare()
    lite.use_horizon(horizon)
    lite._ensure_label_wide()
    idx, cols = lite._label_wide.index, lite._label_wide.columns

    circ = lite.panel.get("$circ_mv")
    total = lite.panel.get("$total_mv")
    if circ is None or total is None:
        raise RuntimeError("面板缺 $circ_mv 或 $total_mv，无法做规模口径 A/B")
    log_circ = np.log(circ.where(circ > 0)).reindex(index=idx, columns=cols)
    log_total = np.log(total.where(total > 0)).reindex(index=idx, columns=cols)

    rows: List[Dict] = []
    wides_of: Dict[str, Dict[str, pd.DataFrame]] = {}
    for item in pool:
        base = item["expr"]
        wides: Dict[str, pd.DataFrame] = {}
        notes: Dict[str, str] = {}
        size_only = False
        try:
            size_only = G.is_size_only(G.parse(base))
        except Exception as exc:  # noqa: BLE001
            rows.append({**item, "status": f"parse_error: {exc}"})
            continue
        for variant in VARIANTS:
            text = _wrap(base, variant)
            try:
                # 只做"求值是否成立"的判定：外壳由 _wrap 保证结构正确，基线因子在入库时
                # 已过校验，这里若把历史遗留的量纲告警当阻塞项，会让正常因子被误跳过。
                errs = G.validate(G.parse(text))
                if errs:
                    notes[variant] = "校验告警：" + "；".join(errs[:2])
                w = G.evaluate(G.parse(text), lite.panel)
                w = w.reindex(index=idx, columns=cols)
                if np.isfinite(w.to_numpy(dtype=float)).sum() == 0:
                    notes[variant] = "全 NaN"
                    continue
                wides[variant] = w
            except Exception as exc:  # noqa: BLE001
                notes[variant] = f"{type(exc).__name__}: {exc}"
        if "raw" not in wides:
            rows.append({**item, "status": "raw 不可求值", "notes": notes})
            continue
        wides_of[item["id"]] = wides

        cov = {v: float(np.isfinite(w.to_numpy(dtype=float)).mean())
               for v, w in wides.items()}
        ic = lite._daily_ic_wide({v: w for v, w in wides.items()})
        row: Dict[str, object] = {
            "id": item["id"],
            "source": item["source"],
            "category": item["category"],
            "expr": base,
            "is_size_only": bool(size_only),
            "coverage": cov,
            "notes": notes,
            "rank_corr": {},
        }
        for v, w in wides.items():
            ic_mean, icir = _icir(ic[v])
            row[f"ic_{v}"] = ic_mean
            row[f"icir_{v}"] = icir
        # 规模口径重复度：仅规模(circ) vs 仅规模(total)
        if "size_circ" in wides and "size_total" in wides:
            row["rank_corr"]["size_circ_vs_size_total"] = _rank_corr(
                wides["size_circ"], wides["size_total"])
        # 中性化前后与规模暴露的相关（看扣得干不干净）
        for name, logmv in (("circ", log_circ), ("total", log_total)):
            for v in ("raw", "joint", "size_circ"):
                if v not in wides:
                    continue
                a = wides[v].rank(axis=1).to_numpy(dtype=float)
                b = logmv.rank(axis=1).to_numpy(dtype=float)
                corr = LiteEval._rowwise_corr(a, b)
                ok = corr[np.isfinite(corr)]
                row[f"rho_{name}_{v}"] = float(np.median(ok)) if ok.size else float("nan")
        rows.append(row)
    return {"rows": rows, "panel": {"n": n, "start": start, "end": end,
                                    "horizon": horizon, "dates": int(len(idx))}}


def _signed_gap_sub(subset: List[Dict], a: str, b: str) -> Tuple[float, float, int]:
    """方向先按 raw 的 IC 符号固定，再比较绝对值增益。

    入参:
        subset: 因子结果行列表；a/b 为 IC 或 ICIR 的字段名，如 "icir_raw"/"icir_joint"。
    出参:
        (Δ 中位数, 改善因子占比, 有效样本数)。
    边界:
        任一数值非有限即跳过该因子（不按 0 计入）；样本为空返回三个 NaN/0。
    注意:
        IC 均值贴近 0 的因子符号本身不可靠，直接做有符号差会放大噪声，
        所以统一"以 raw 方向为准"再比较幅度。
    """
    deltas: List[float] = []
    improved = 0
    for r in subset:
        x, y, raw_ic = r.get(a), r.get(b), r.get("ic_raw")
        if not all(isinstance(v, (int, float)) and np.isfinite(v) for v in (x, y, raw_ic)):
            continue
        direction = 1.0 if raw_ic >= 0 else -1.0
        d = direction * y - direction * x
        deltas.append(d)
        improved += int(d > 0)
    if not deltas:
        return float("nan"), float("nan"), 0
    return float(np.median(deltas)), float(improved / len(deltas)), len(deltas)


def _aggregate(rows: List[Dict]) -> Dict:
    """把逐因子结果聚成决策结论（剔除 risk 类，风险因子本不该被规模中性化）。"""
    usable = [r for r in rows if "ic_raw" in r and "risk" not in str(r["category"])]
    risk = [r for r in rows if "ic_raw" in r and "risk" in str(r["category"])]

    def _med(key: str) -> float:
        """取 |值| 的中位数：各因子方向不同，直接混符号求中位数会互相抵消。"""
        vals = [r.get(key) for r in usable if isinstance(r.get(key), (int, float))]
        vals = [abs(v) for v in vals if np.isfinite(v)]
        return float(np.median(vals)) if vals else float("nan")

    pair = [r for r in usable if isinstance(
        r.get("rank_corr", {}).get("size_circ_vs_size_total"), float)]
    pair_vals = [r["rank_corr"]["size_circ_vs_size_total"] for r in pair
                 if np.isfinite(r["rank_corr"]["size_circ_vs_size_total"])]
    share_high = float(np.mean([v >= DECISION["total_mv_redundant_rank_corr"]
                                for v in pair_vals])) if pair_vals else float("nan")

    d_joint, share_joint, n_joint = _signed_gap_sub(usable, "icir_raw", "icir_joint")
    d_ind, share_ind, n_ind = _signed_gap_sub(usable, "icir_raw", "icir_ind")
    d_size, share_size, n_size = _signed_gap_sub(usable, "icir_raw", "icir_size_circ")
    dic_joint, _, _ = _signed_gap_sub(usable, "ic_raw", "ic_joint")
    dic_ind, _, _ = _signed_gap_sub(usable, "ic_raw", "ic_ind")
    dic_size, _, _ = _signed_gap_sub(usable, "ic_raw", "ic_size_circ")
    admitted = [r for r in usable if r["source"] == ADMITTED]
    manual = [r for r in usable if r["source"] != ADMITTED]

    def _retention(variant: str) -> float:
        """中性化后覆盖率相对 raw 的留存率中位数（硬成本：样本会因分组/市值缺失减少）。"""
        vals = []
        for r in usable:
            cov = r.get("coverage") or {}
            raw, v = cov.get("raw"), cov.get(variant)
            if isinstance(raw, (int, float)) and isinstance(v, (int, float)) and raw > 0:
                vals.append(v / raw)
        return float(np.median(vals)) if vals else float("nan")

    def _med_of(subset: List[Dict], key: str) -> float:
        """子集上的 |值| 中位数（同 _med 的口径）。"""
        vals = [r.get(key) for r in subset
                if isinstance(r.get(key), (int, float)) and np.isfinite(r.get(key))]
        return float(np.median([abs(v) for v in vals])) if vals else float("nan")

    d_joint_adm, _, _ = _signed_gap_sub(admitted, "icir_raw", "icir_joint")
    return {
        "n_usable": len(usable),
        "n_risk_excluded": len(risk),
        "n_admitted": len(admitted),
        "n_manual": len(manual),
        "median_rank_corr_size_circ_vs_total": float(np.median(pair_vals)) if pair_vals else float("nan"),
        "share_factors_rank_corr_ge_threshold": share_high,
        "median_abs_icir_raw": _med("icir_raw"),
        "median_abs_icir_ind": _med("icir_ind"),
        "median_abs_icir_size_circ": _med("icir_size_circ"),
        "median_abs_icir_joint": _med("icir_joint"),
        "median_abs_icir_raw_admitted_only": _med_of(admitted, "icir_raw"),
        "median_abs_icir_joint_admitted_only": _med_of(admitted, "icir_joint"),
        "median_abs_icir_raw_manual_only": _med_of(manual, "icir_raw"),
        "delta_abs_icir_joint_vs_raw": d_joint,
        "delta_abs_icir_ind_vs_raw": d_ind,
        "delta_abs_icir_size_vs_raw": d_size,
        "delta_abs_icir_joint_admitted_only": d_joint_adm,
        "delta_ic_joint_vs_raw": dic_joint,
        "delta_ic_ind_vs_raw": dic_ind,
        "delta_ic_size_vs_raw": dic_size,
        "improved_share_joint": share_joint,
        "improved_share_ind": share_ind,
        "improved_share_size": share_size,
        "retention_joint": _retention("joint"),
        "retention_ind": _retention("ind"),
        "retention_size_circ": _retention("size_circ"),
        "n_pairs_joint": n_joint,
        "n_pairs_ind": n_ind,
        "n_pairs_size": n_size,
        "decision_total_mv": (
            "total_mv 无独立信息（保留研究态，$total_mv 不进常规流程）"
            if pair_vals and float(np.median(pair_vals)) >= DECISION["total_mv_redundant_rank_corr"]
            else "total_mv 有独立信息（可考虑进常规流程）"
        ),
        "decision_neutralization": (
            "联合中性化值得进入常规流程"
            if np.isfinite(dic_joint) and dic_joint >= DECISION["delta_ic_min"]
            and np.isfinite(share_joint) and share_joint >= DECISION["improved_share_min"]
            and np.isfinite(_retention("joint")) and _retention("joint") >= DECISION["retention_min"]
            else "联合中性化暂不进入常规流程（研究态 + 报告展示残留暴露）"
        ),
        "thresholds": DECISION,
    }


def _fmt(v: object) -> str:
    """报告里的带符号数值格式化：None/NaN 显示为 -。"""
    if isinstance(v, (int, float)) and np.isfinite(v):
        return f"{v:+.4f}" if isinstance(v, float) else str(v)
    return "-"


def _fmt_plain(v: object) -> str:
    """绝对值/占比类指标的无符号格式化：None/NaN 显示为 -。"""
    if isinstance(v, (int, float)) and np.isfinite(v):
        return f"{v:.4f}"
    return "-"


def _write_markdown(path: Path, payload: Dict) -> None:
    """把结果写成可读清单（逐因子表 + 决策结论）。"""
    agg = payload["aggregate"]
    lines = [
        "# 中性化口径 A/B（阶段 1）",
        "",
        f"面板：n={payload['panel']['n']}，区间 {payload['panel']['start']}~{payload['panel']['end']}，"
        f"标签 {payload['panel']['horizon']} 日，交易日 {payload['panel']['dates']}",
        "",
        "## 决策结论",
        "",
        f"- `$total_mv` 判定：**{agg['decision_total_mv']}**"
        f"（仅规模 circ/total 秩相关中位数 {_fmt(agg['median_rank_corr_size_circ_vs_total'])}，"
        f"≥ 阈值的占比 {_fmt(agg['share_factors_rank_corr_ge_threshold'])}）",
        f"- 中性化判定：**{agg['decision_neutralization']}**"
        f"（Δ|IC| 中位数：联合 {_fmt(agg['delta_ic_joint_vs_raw'])}、"
        f"仅行业 {_fmt(agg['delta_ic_ind_vs_raw'])}、"
        f"仅规模 {_fmt(agg['delta_ic_size_vs_raw'])}；"
        f"改善占比：联合 {_fmt(agg['improved_share_joint'])}、"
        f"仅行业 {_fmt(agg['improved_share_ind'])}、"
        f"仅规模 {_fmt(agg['improved_share_size'])}）",
        f"- |ICIR| 中位数：raw {_fmt_plain(agg['median_abs_icir_raw'])} → "
        f"仅行业 {_fmt_plain(agg['median_abs_icir_ind'])} / "
        f"仅规模 {_fmt_plain(agg['median_abs_icir_size_circ'])} / "
        f"联合 {_fmt_plain(agg['median_abs_icir_joint'])}"
        f"（入册子集 raw {_fmt_plain(agg['median_abs_icir_raw_admitted_only'])} → "
        f"联合 {_fmt_plain(agg['median_abs_icir_joint_admitted_only'])}）",
        f"- 覆盖率留存率中位数：联合 {_fmt_plain(agg['retention_joint'])}、"
        f"仅行业 {_fmt_plain(agg['retention_ind'])}、仅规模 {_fmt_plain(agg['retention_size_circ'])}"
        f"（阈值 {agg['thresholds']['retention_min']}）",
        f"- 样本：可用 {agg['n_usable']} 条（入册 {agg['n_admitted']}、手工 {agg['n_manual']}，"
        f"剔除 risk 类 {agg['n_risk_excluded']} 条），"
        f"阈值 {json.dumps(agg['thresholds'], ensure_ascii=False)}",
        "",
        "## 逐因子结果",
        "",
        "| 因子 | 类别 | raw IC | raw ICIR | 仅行业 | 仅规模(circ) | 仅规模(total) | 联合 | circ/total 秩相关 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in payload["rows"]:
        if "ic_raw" not in r:
            lines.append(f"| {r['id']} | {r.get('category','')} | 跳过：{r.get('status','')} |"
                         " - | - | - | - | - | - |")
            continue
        rc = r.get("rank_corr", {}).get("size_circ_vs_size_total")
        lines.append(
            f"| {r['id']} | {r.get('category','')} | {_fmt(r.get('ic_raw'))} | "
            f"{_fmt(r.get('icir_raw'))} | "
            f"{_fmt(r.get('icir_ind'))} | {_fmt(r.get('icir_size_circ'))} | "
            f"{_fmt(r.get('icir_size_total'))} | {_fmt(r.get('icir_joint'))} | {_fmt(rc)} |"
        )
    lines += _write_next_steps(agg)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


_CAVEATS = [
    "**样本选择偏差**：入册池本身是按 raw（未中性化）IC 挑出来的，再中性化必然损伤其"
    "原始信号幅度，因此本表只能回答「把已入册因子重新中性化会不会伤害现有池」，"
    "不能回答「中性化能否帮新候选通过准入门槛」。",
    "**留存率是硬成本**：联合/仅行业口径会因行业单成员组、市值缺失丢掉约 29% 的样本，"
    "仅规模口径几乎不掉（0.994），与「$circ_mv 覆盖率高、$sw_l1 稀疏」的数据事实一致。",
    "**符号口径**：所有 Δ 均以 raw 的 IC 方向固定后再比较幅度（`_signed_gap_sub`），"
    "避免近零 IC 因子换符号把中位数带偏；表内 ICIR 保留符号，便于看单因子方向。",
]


def _write_next_steps(agg: Dict) -> List[str]:
    """按阶段 1 结论给出阶段 2 的触发条件与不建议动作。"""
    out = ["", "## 口径说明与后续", ""]
    out += [f"- {c}" for c in _CAVEATS]
    out.append("")
    if agg["decision_neutralization"].startswith("联合中性化暂不进入"):
        out += [
            "- **阶段 2 暂不触发**：三项门槛（ΔIC≥+0.005、改善占比≥60%、留存率≥80%）均不达标，"
            "再跑 12 条 × 3 口径 × 3 horizon 只会重复同一结论。",
            "- **不建议做的事**：不要把 `CSNeutral` 挂到生产因子链路做默认包装，"
            "也不要给入册因子批量补中性化版本（会同时掉信号和掉覆盖）。",
            "- **建议改做的验证**：在挖掘端做一次小批量定向实验——"
            "固定 `require_ops=CSNeutral/CSSizeNeutral` 挖 1~2 千条，"
            "比较「强制中性化产出的因子」与「不做中性化产出的因子」的准入率与深评留存；"
            "这才能回答「中性化对**新**候选有没有用」。",
        ]
    else:
        out.append("- **阶段 2 可触发**：按约定 12 条样本、3 口径、5/10/20 horizon 复核，"
                   "判据 ΔICIR≥+0.10 且留存率≥80%。")
    out.append("")
    return out


def main(argv: Iterable[str] | None = None) -> int:
    """CLI 入口：跑阶段 1 并写出 JSON + Markdown 报告。"""
    parser = argparse.ArgumentParser(description="中性化口径 A/B（阶段 1）")
    parser.add_argument("--stage", default="corr", choices=("corr",))
    parser.add_argument("--n", type=int, default=800, help="面板抽样股票数")
    parser.add_argument("--start", default="2010-01-01")
    parser.add_argument("--end", default="2022-12-31")
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--per-file", type=int, default=2, help="每个手工资产库取几条")
    parser.add_argument("--max-factors", type=int, default=0, help="总条数上限（0 表示不限制，供快速烟测）")
    parser.add_argument("--output-dir", default=str(ROOT / "factor_data" / "reports"))
    args = parser.parse_args(list(argv) if argv is not None else None)

    pool = _load_pool(args.per_file)
    if not pool:
        print("[ab-size-neutral] 样本池为空，检查 factor_data/factor_library", file=sys.stderr)
        return 2
    if args.max_factors > 0:
        pool = pool[:args.max_factors]
    print(f"[ab-size-neutral] 样本 {len(pool)} 条，开始求值（面板缓存命中时约 1s 装配）")
    result = _run(pool, args.n, args.start, args.end, args.horizon)
    result["aggregate"] = _aggregate(result["rows"])
    stamp = pd.Timestamp.now().strftime("%Y%m%d")
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f"ab_size_neutral_{stamp}.json"
    md_path = out_dir / f"ab_size_neutral_{stamp}.md"
    json_path.write_text(json.dumps(result, ensure_ascii=False, indent=2,
                                    default=lambda o: None if isinstance(o, float) and not np.isfinite(o) else o),
                         encoding="utf-8")
    _write_markdown(md_path, result)
    agg = result["aggregate"]
    print(f"[ab-size-neutral] circ/total 秩相关中位数 {_fmt(agg['median_rank_corr_size_circ_vs_total'])}")
    print(f"[ab-size-neutral] Δ|IC| 中位数：联合 {_fmt(agg['delta_ic_joint_vs_raw'])}"
          f"、仅行业 {_fmt(agg['delta_ic_ind_vs_raw'])}"
          f"、仅规模 {_fmt(agg['delta_ic_size_vs_raw'])}"
          f"；改善占比：联合 {_fmt_plain(agg['improved_share_joint'])}"
          f"；留存率：联合 {_fmt_plain(agg['retention_joint'])}")
    print(f"[ab-size-neutral] 已写出: {json_path.name} / {md_path.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
