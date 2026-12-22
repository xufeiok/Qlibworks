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

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from qlworks.mining.bridge import atomic_write_text  # noqa: E402
from qlworks.asset_catalog import FactorAssetCatalog  # noqa: E402
from qlworks.evaluation.factor_stats import load_candidate_pool  # noqa: E402

POOL = ROOT / "factor_data" / "registry" / "candidate_pool.json"
RISK = ROOT / "factor_data" / "registry" / "mining_risk_candidates.json"
NAME = "M_D9D1045C"

bak = POOL.with_suffix(f".json.bak_{datetime.now():%Y%m%d_%H%M%S}")
shutil.copy2(POOL, bak)
data = load_candidate_pool(POOL, {})

target = [f for f in (data.get("factors") or []) if f.get("name") == NAME]
if not target:
    print(f"{NAME} 已不在 alpha 候选池，无需迁移")
else:
    rec = target[0]
    data["factors"] = [f for f in data["factors"] if f.get("name") != NAME]
    now = datetime.now().isoformat(timespec="seconds")
    data.setdefault("retired", [])
    data["retired"] = [f for f in data["retired"] if f.get("name") != NAME]
    data["retired"].append({
        "name": NAME,
        "expression": "Corr((Slope($amount, 5) + ($high * $volume)), $total_mv, 10)",
        "category": "risk",
        "retired_at": now,
        "retired_reason": "risk 家族迁移至风控备选池，不参与 alpha 候选池配权",
        "risk_stash_file": RISK.name,
    })

stats = data.setdefault("stats", {})
stats["total_candidates"] = len(data.get("factors") or [])
stats["admitted"] = sum(1 for f in (data.get("factors") or []) if f.get("status") == "admitted")
stats["retired"] = len(data.get("retired") or [])
data["updated_at"] = datetime.now().isoformat(timespec="seconds")

with FactorAssetCatalog(root=ROOT) as catalog:
    catalog.ensure_bootstrapped(ROOT)
    risk = catalog.export_risk_candidates()
    items = {f.get("name"): f for f in (risk.get("factors") or []) if isinstance(f, dict)}
    if target:
        rec = target[0]
        items[NAME] = {
            "name": NAME,
            "expression": "Corr((Slope($amount, 5) + ($high * $volume)), $total_mv, 10)",
            "family": "risk",
            "ic_mean": (rec.get("_metrics") or {}).get("ic_mean"),
            "icir_nw": (rec.get("_metrics") or {}).get("icir_nw"),
            "label_horizon": rec.get("label_horizon"),
            "bonferroni_t_crit": 3.27,
            "tier_before_move": rec.get("tier"),
            "note": "风控备选：risk 家族挖掘因子，不参与 alpha 候选池配权（P0-2 隔离规则）",
            "stashed_at": now,
            "moved_from": "candidate_pool",
            "moved_at": now,
        }
        risk["factors"] = list(items.values())
        risk["updated_at"] = now
        catalog.sync_candidate_pool(data, change_reason="move_risk_to_stash")
        catalog.sync_risk_candidates(risk, change_reason="move_risk_to_stash")
        pool_proj = catalog.export_candidate_pool((data.get("_meta") or {}).get("admit_thresholds") or {})
        risk_proj = catalog.export_risk_candidates()
        atomic_write_text(POOL, json.dumps(pool_proj, ensure_ascii=False, indent=2))
        atomic_write_text(RISK, json.dumps(risk_proj, ensure_ascii=False, indent=2))
        catalog.record_projection("candidate_pool", POOL)
        catalog.record_projection("risk_candidates", RISK)
        print(f"{NAME} 已移出 alpha 池 → {RISK.name}")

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
