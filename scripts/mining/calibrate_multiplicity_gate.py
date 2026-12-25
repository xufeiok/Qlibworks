"""calibrate_multiplicity_gate.py — 多重检验门（none / bonferroni / bhy）只读校准脚本。

[定位]
    在不修改生产账本与默认挖掘参数的前提下，只读扫描 trials.db 中已有历史试次，
    对比不同多重检验门在各 (family, horizon) 分组上的通过率与临界阈值，
    为 mine_factors.py 是否将 --multiplicity-gate 默认值从 none 切到 bhy/bonferroni
    提供实证依据。

[用法]
    $env:PYTHONPATH="src"
    python scripts/mining/calibrate_multiplicity_gate.py
    python scripts/mining/calibrate_multiplicity_gate.py --alpha 0.05 --output outputs/mult_calib.json
"""

from __future__ import annotations

import argparse
import json
import math
import sqlite3
import sys
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from qlworks.mining.ledger import Ledger  # noqa: E402
from qlworks.output_safety import is_safe_output_path  # noqa: E402


def _pvalue(icir, n_weeks) -> float:
    """由周频 ICIR 与有效周数计算双尾正态近似 p 值；无效样本返回 1.0。"""
    try:
        v = float(icir)
        nw = int(n_weeks or 0)
    except (TypeError, ValueError):
        return 1.0
    if not math.isfinite(v) or nw < 4:
        return 1.0
    return float(math.erfc(abs(v) * math.sqrt(float(nw)) / math.sqrt(2.0)))


def calibrate_ledger(ledger: Ledger, *, alpha: float = 0.05) -> Dict:
    """按 (family, horizon) 汇总 none / bonferroni / bhy 三种门的通过率。

    入参:
        ledger: 只读或测试用 Ledger 实例。
        alpha: 目标显著性/FDR 水平，默认 0.05。
    出参:
        包含各组计数、n_eff、t_crit、bonferroni 通过数、bhy 通过数与建议的字典。
    边界:
        仅读取 icir/n_weeks 有效且非 error/invalid/duplicate 的试次；不修改数据库。
    """
    rows = ledger.conn.execute(
        """SELECT family, COALESCE(horizon, 5) AS h, icir, n_weeks, verdict
             FROM trials
            WHERE verdict NOT IN ('error', 'invalid', 'duplicate')
              AND icir IS NOT NULL
              AND n_weeks IS NOT NULL
              AND n_weeks >= 4"""
    ).fetchall()
    groups: Dict[tuple[str, int], List[dict]] = {}
    for r in rows:
        key = (str(r["family"] or "other"), int(r["h"]))
        groups.setdefault(key, []).append(dict(r))

    report_groups: Dict[str, dict] = {}
    total_n = total_bonf = total_bhy = 0
    for (fam, h), items in sorted(groups.items()):
        pvals = [_pvalue(it.get("icir"), it.get("n_weeks")) for it in items]
        corr = ledger.correction_level(family=fam, horizon=h, alpha=float(alpha))
        t_crit = float(corr["t_crit"])
        p_bonf = float(math.erfc(t_crit / math.sqrt(2.0)))
        bonf_pass = sum(1 for p in pvals if p <= p_bonf)
        bhy_res = ledger.bhy_step_up(pvals, alpha=float(alpha), m_eff=corr.get("n_eff"))
        bhy_pass = int(bhy_res["k_rejected"])
        n = len(items)
        total_n += n
        total_bonf += bonf_pass
        total_bhy += bhy_pass
        report_groups[f"{fam}_{h}d"] = {
            "family": fam,
            "horizon": h,
            "n_trials": n,
            "n_eff": round(float(corr.get("n_eff") or 0.0), 2),
            "t_crit_bonferroni": round(t_crit, 4),
            "bonferroni_pass": bonf_pass,
            "bonferroni_rate": round(bonf_pass / n, 6) if n else 0.0,
            "bhy_pass": bhy_pass,
            "bhy_rate": round(bhy_pass / n, 6) if n else 0.0,
            "bhy_p_cutoff": round(float(bhy_res["p_cutoff"]), 8),
        }

    return {
        "alpha": float(alpha),
        "total_trials": total_n,
        "bonferroni_total_pass": total_bonf,
        "bonferroni_total_rate": round(total_bonf / total_n, 6) if total_n else 0.0,
        "bhy_total_pass": total_bhy,
        "bhy_total_rate": round(total_bhy / total_n, 6) if total_n else 0.0,
        "groups": report_groups,
        "recommendation": (
            "bhy" if total_bhy > 0 else "keep_none_until_more_history"
        ),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="只读校准多重检验门（none / bonferroni / bhy）")
    ap.add_argument("--db", default=str(ROOT / "factor_data" / "mining" / "trials.db"))
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--output", default="", help="可选 JSON 报告输出路径")
    args = ap.parse_args(argv)

    db_path = Path(args.db)
    if not db_path.exists():
        print(f"[校准] 账本不存在: {db_path}", file=sys.stderr)
        return 2
    # 只读 URI 打开，避免意外修改生产账本
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=30.0)
    conn.row_factory = sqlite3.Row
    led = Ledger.__new__(Ledger)
    led.path = db_path
    led.conn = conn
    try:
        report = calibrate_ledger(led, alpha=float(args.alpha))
    finally:
        conn.close()

    print(
        f"总试次={report['total_trials']} | "
        f"Bonferroni={report['bonferroni_total_pass']} ({report['bonferroni_total_rate']:.2%}) | "
        f"BHY={report['bhy_total_pass']} ({report['bhy_total_rate']:.2%}) | "
        f"建议={report['recommendation']}"
    )
    for key, g in report["groups"].items():
        print(
            f"  {key:<20} n={g['n_trials']:>6}  n_eff={g['n_eff']:>7.1f}  "
            f"bonf={g['bonferroni_pass']:>4} ({g['bonferroni_rate']:.2%})  "
            f"bhy={g['bhy_pass']:>4} ({g['bhy_rate']:.2%})"
        )
    if args.output:
        out_path = Path(args.output)
        if not is_safe_output_path(out_path, repo_root=ROOT):
            print(f"[校准] 拒绝写入生产数据目录: {out_path}", file=sys.stderr)
            return 2
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"[校准] 报告已写入: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
