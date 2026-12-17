"""按 P0-2 新风控隔离规则，把 risk 家族挖掘因子从 alpha 候选池迁到风控备选池。

背景：M_D9D1045C（Corr((Slope($amount,5)+($high*$volume)), $total_mv, 10)，ICIR -5.70）
语义是"风险暴露结构"而非收益预测，混在 alpha 池会让下游按 alpha 配权。
定义已完整保存在 factor_data/registry/mining_risk_candidates.json，本次只调整归属。
"""
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(r"E:\Quant\Qlibworks")
sys.path.insert(0, str(ROOT / "src"))

POOL = ROOT / "factor_data" / "registry" / "candidate_pool.json"
RISK = ROOT / "factor_data" / "registry" / "mining_risk_candidates.json"
NAME = "M_D9D1045C"

bak = POOL.with_suffix(f".json.bak_{datetime.now():%Y%m%d_%H%M%S}")
shutil.copy2(POOL, bak)
data = json.loads(POOL.read_text(encoding="utf-8"))

target = [f for f in (data.get("factors") or []) if f.get("name") == NAME]
if not target:
    print(f"{NAME} 已不在 alpha 候选池，无需迁移")
else:
    rec = target[0]
    data["factors"] = [f for f in data["factors"] if f.get("name") != NAME]

    # 落风控备选池（保留完整定义与指标）
    risk = {"updated_at": datetime.now().isoformat(timespec="seconds"), "factors": []}
    if RISK.exists():
        try:
            risk = json.loads(RISK.read_text(encoding="utf-8"))
        except Exception:
            pass
    items = {f.get("name"): f for f in (risk.get("factors") or []) if isinstance(f, dict)}
    items[NAME] = {
        "name": NAME,
        "expression": "Corr((Slope($amount, 5) + ($high * $volume)), $total_mv, 10)",
        "family": "risk",
        "ic_mean": (rec.get("_metrics") or {}).get("ic_mean"),
        "icir_nw": (rec.get("_metrics") or {}).get("icir_nw"),
        "t_stat": round(abs((rec.get("_metrics") or {}).get("icir_nw") or 0) * (1455 / 252) ** 0.5, 3),
        "bonferroni_t_crit": 3.27,
        "tier_before_move": rec.get("tier"),
        "note": "风控备选：risk 家族挖掘因子，不参与 alpha 候选池配权（P0-2 隔离规则）",
        "stashed_at": risk.get("updated_at") or datetime.now().isoformat(timespec="seconds"),
    }
    risk["factors"] = list(items.values())
    risk["updated_at"] = datetime.now().isoformat(timespec="seconds")
    RISK.write_text(json.dumps(risk, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{NAME} 已移出 alpha 池 → {RISK.name}")

stats = data.setdefault("stats", {})
stats["total_candidates"] = len(data.get("factors") or [])
stats["admitted"] = sum(1 for f in (data.get("factors") or []) if f.get("status") == "admitted")
data["updated_at"] = datetime.now().isoformat(timespec="seconds")
POOL.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

print(f"\nalpha 候选池剩余 {len(data.get('factors') or [])} 条：")
for f in (data.get("factors") or []):
    print(f"  {f['name']:12s} {f.get('tier',''):10s} {f.get('category',''):10s} {f.get('meaning','')}")
print(f"watchlist {len(data.get('watchlist') or [])} 条")
for f in (data.get("watchlist") or []):
    print(f"  {f['name']:12s} {f.get('category',''):10s} {f.get('meaning','')}")
risk_all = json.loads(RISK.read_text(encoding="utf-8"))
print(f"风控备选池 {len(risk_all['factors'])} 条：")
for f in risk_all["factors"]:
    print(f"  {f['name']:12s} t={f.get('t_stat')}  {f.get('expression')}")