# -*- coding: utf-8 -*-
"""汇总 2026-12-26 全链批次（61 条）逐因子落点结果。

入参: 无（读取仓库内日志与报告目录）
出参: factor_data/mining/full_chain_result_20261226.json 与 .csv，并向 stdout 打印摘要
边界: 仅解析文本日志与文件名，不改动任何评测产物
异常: 文件缺失时按空处理并在摘要中标注缺失项
"""
import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(r"E:\Quant\Qlibworks")
LOG = ROOT / "runtime" / "logs" / "fullchain_serial.log"
REPORTS = ROOT / "factor_data" / "reports"
BATCH = ROOT / "factor_data" / "mining" / "full_chain_final_20261226.txt"
OUT_JSON = ROOT / "factor_data" / "mining" / "full_chain_result_20261226.json"
OUT_CSV = ROOT / "factor_data" / "mining" / "full_chain_result_20261226.csv"
SINCE = "2026-12-26 23:50"


def load_batch() -> list[str]:
    return [l.strip() for l in BATCH.read_text(encoding="utf-8").splitlines() if l.strip()]


def new_reports_by_tier() -> dict[str, list[str]]:
    """按档位收集本次运行生成的报告对应因子名（报告文件名形如 name_start_end_ts.html）。"""
    import datetime as dt
    since = dt.datetime.fromisoformat(SINCE)
    out: dict[str, list[str]] = {}
    for tier in ("core", "satellite", "watch", "reject"):
        d = REPORTS / tier
        if not d.exists():
            continue
        names = []
        for f in d.glob("*.html"):
            if dt.datetime.fromtimestamp(f.stat().st_mtime) >= since:
                names.append(f.name.split("_2020-")[0] if "_2020-" in f.name else f.name.split("_")[0])
        out[tier] = sorted(set(names))
    return out


def parse_log() -> dict:
    """解析日志：准入队列、各因子准入三关结果、拒绝原因、失败因子。"""
    text = LOG.read_text(encoding="utf-8", errors="ignore")
    queue = [(int(i), n, t) for i, n, t in re.findall(r"\[admit (\d+)/(\d+)\] (\S+) \(tier=(\w+)\)", text) and []]
    queue = []
    for idx, tot, name, tier in re.findall(r"\[admit (\d+)/(\d+)\] (\S+) \(tier=(\w+)\)", text):
        queue.append({"name": name, "tier": tier})
    gates = {}
    for name, a, b, c in re.findall(r"\[准入\] (.+?):? [^\[\]]*?相关:([✓✗]) 边际:([✓✗]) 方向:([✓✗])", text):
        pass
    # 逐段推进：出现 "[admit i/N] name" 后紧跟该因子的 [准入]/[拒绝]/[观察池] 行
    blocks = re.split(r"\[admit \d+/\d+\] ", text)[1:]
    for blk in blocks:
        m = re.match(r"(\S+) \(tier=(\w+)\)", blk)
        if not m:
            continue
        name, tier = m.group(1), m.group(2)
        head = blk.split("\n")[0]
        rel = re.search(r"相关:([✓✗])", head) or re.search(r"相关:([✓✗])", blk[:400])
        rel_all = re.search(r"相关:([✓✗]) 边际:([✓✗]) 方向:([✓✗])", blk[:600])
        rej = re.search(r"\[拒绝\] " + re.escape(name) + r" 原因: (.+)", blk)
        watch = re.search(r"\[观察池\] " + re.escape(name), blk)
        skip = re.search(r"\[admit\] " + re.escape(name) + r": 评测档位=(\w+)", blk)
        gates[name] = {
            "tier": tier,
            "gate_flags": rel_all.groups() if rel_all else None,
            "reason": rej.group(1).strip() if rej else None,
            "outcome": ("watchlist" if watch else "reject_gate" if rej else
                        "stopped_at_deep_eval" if skip else "unknown"),
        }
    fails = re.findall(r"\[X\] (\S+) 失败: (.+)", text)
    summary = re.search(r"\[准入前审计\] 通过 (\d+) / 拦下 (\d+)", text)
    return {"queue": queue, "gates": gates, "fails": fails,
            "audit": summary.groups() if summary else None}


def main() -> None:
    batch = load_batch()
    tiers = new_reports_by_tier()
    log = parse_log()

    rows = []
    evaluated = {n for v in tiers.values() for n in v}
    pool = json.loads((ROOT / "factor_data" / "registry" / "candidate_pool.json")
                      .read_text(encoding="utf-8"))
    watchlist_names = {w.get("name") if isinstance(w, dict) else w
                       for w in pool.get("watchlist", [])}
    failed = {n for n, _ in log["fails"]}
    queue_names = {q["name"] for q in log["queue"]}
    for name in batch:
        tier = next((t for t, v in tiers.items() if name in v), None)
        if name in failed:
            reason = dict(log["fails"]).get(name, "")
            rows.append({"factor": name, "tier": None, "stop_stage": "深评(计算失败)",
                         "detail": reason})
            continue
        if tier is None:
            if name in watchlist_names:
                rows.append({"factor": name, "tier": "satellite",
                             "stop_stage": "准入(历史结论: 观察池)",
                             "detail": "已在 watchlist 且有历史深评结论，本次名单解析阶段跳过重评"})
            else:
                rows.append({"factor": name, "tier": None,
                             "stop_stage": "未进入评测(库定义/字段缺失)",
                             "detail": "不在本次评测名单内"})
            continue
        g = log["gates"].get(name)
        if tier in ("watch", "reject"):
            rows.append({"factor": name, "tier": tier, "stop_stage": "深评(档位不达准入线)",
                         "detail": f"tier={tier}，按机构范式不入池，先调因子"})
        elif g and g["outcome"] == "reject_gate":
            rows.append({"factor": name, "tier": tier, "stop_stage": "准入三关(拒绝)",
                         "detail": g["reason"] or ""})
        elif g and g["outcome"] == "watchlist":
            rows.append({"factor": name, "tier": tier, "stop_stage": "准入三关(边际共线→观察池)",
                         "detail": g["reason"] or "边际贡献未通过，进 watchlist 替补池"})
        elif name in queue_names:
            rows.append({"factor": name, "tier": tier, "stop_stage": "准入三关",
                         "detail": "见日志"})
        else:
            rows.append({"factor": name, "tier": tier, "stop_stage": "准入前同质审计(拦下)",
                         "detail": "准入前审计拦下，未进三关"})

    OUT_JSON.write_text(json.dumps({
        "batch_size": len(batch),
        "evaluated": len(evaluated),
        "tier_counts": {k: len(v) for k, v in tiers.items()},
        "admit_queue": len(log["queue"]),
        "audit": log["audit"],
        "stop_stage_counts": dict(Counter(r["stop_stage"] for r in rows)),
        "rows": rows,
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    with OUT_CSV.open("w", encoding="utf-8-sig", newline="") as f:
        f.write("因子,档位,停止环节,明细\n")
        for r in rows:
            detail = str(r["detail"]).replace('"', "'").replace("\n", " ")
            f.write(f'{r["factor"]},{r["tier"] or ""},{r["stop_stage"]},"{detail}"\n')

    print("批次:", len(batch), "| 已评测:", len(evaluated), "| 档位分布:", {k: len(v) for k, v in tiers.items()})
    print("准入队列:", len(log["queue"]), "| 准入前审计:", log["audit"])
    print("落点分布:", dict(Counter(r["stop_stage"] for r in rows)))
    print("计算失败:", [n for n, _ in log["fails"]])
    print("未进入评测:", [r["factor"] for r in rows if r["stop_stage"].startswith("未进入")])


if __name__ == "__main__":
    main()
