"""P0-5 回撤 M_1F34B8C3：从候选池撤出，账本标记 fast_reject 并留审计证据。

撤回依据（可复现：scripts/mining/audit_price_exposure.py）：
  ① 完整式      IC +0.0198 / ICIR +8.41
  ③ 剔 log价格   IC +0.0050 / ICIR +0.74（保留 25.1%）
  ⑤ 剔价格+市值  IC +0.0040 / ICIR +0.59（保留 20.4%）
  → 约 75% 的 IC、91% 的 ICIR 来自分母 $low 的价格暴露
  与 log(价格) 横截面相关中位数 -0.515；与 log(市值) 仅 -0.117（且剔市值后 IC 反升），
  说明现有 size_r2 门对它无效，需要新增价格门（P0-4）。
"""
import json
import shutil
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys_path = str(ROOT / "src")
import sys
sys.path.insert(0, sys_path)

from qlworks.mining.ledger import Ledger
from qlworks.evaluation.factor_stats import load_candidate_pool, save_candidate_pool

NAME = "M_1F34B8C3"
FP = "1f34b8c36b324f69"
POOL = ROOT / "factor_data" / "registry" / "candidate_pool.json"

# 1) 备份候选池
bak = POOL.with_suffix(f".json.bak_{datetime.now():%Y%m%d_%H%M%S}")
shutil.copy2(POOL, bak)
print(f"候选池已备份 → {bak.name}")

data = load_candidate_pool(POOL, {})
before = len(data.get("factors") or [])
data["factors"] = [f for f in (data.get("factors") or []) if f.get("name") != NAME]
removed = before - len(data["factors"])

# 写入撤回记录，保留表达式与证据，便于日后复核或改造
data.setdefault("retired", [])
data["retired"] = [f for f in data["retired"] if f.get("name") != NAME]
data["retired"].append({
    "name": NAME,
    "expression": "($grossprofit_margin / $low)",
    "category": "quality",
    "retired_at": datetime.now().isoformat(timespec="seconds"),
    "retired_reason": "价格暴露伪装：剔除 log(价格) 后 IC 保留 25.1%、ICIR 保留 11%",
    "evidence": {
        "ic_full": 0.0198, "icir_full": 8.41,
        "ic_ex_price": 0.0050, "icir_ex_price": 0.74,
        "ic_ex_price_mv": 0.0040, "icir_ex_price_mv": 0.59,
        "corr_log_price_median": -0.515,
        "corr_log_mv_median": -0.117,
        "t_nw": 7.11,
        "note": "t 值远超 Bonferroni 3.27，本身显著；问题在信号来源而非统计强度",
    },
    "superseded_by": "建议改造：$grossprofit_margin 的价格+市值中性化残差（实测 ICIR 1.82）",
    "audit_script": "scripts/mining/audit_price_exposure.py",
})

stats = data.setdefault("stats", {})
stats["total_candidates"] = len(data["factors"])
stats["admitted"] = sum(1 for f in data["factors"] if f.get("status") == "admitted")
stats["retired"] = len(data["retired"])
data["updated_at"] = datetime.now().isoformat(timespec="seconds")
save_candidate_pool(data, POOL)
print(f"候选池：移除 {removed} 条，剩 {len(data['factors'])} 条；retired 队列 {len(data['retired'])} 条")

# 2) 账本回写
led = Ledger()
try:
    led.mark_verdict(FP, "fast_reject", commit=False,
                     deep_tier="retired",
                     extra={"retire_reason": "price_exposure",
                            "ic_ex_price_keep": "0.251",
                            "icir_ex_price_keep": "0.11",
                            "corr_log_price": "-0.515"})
    led.flush()
    row = led.conn.execute(
        "SELECT verdict, gate_json FROM trials WHERE fingerprint=?", (FP,)).fetchone()
    gj = json.loads(row["gate_json"] or "{}")
    print(f"账本：verdict={row['verdict']}  deep_tier(存于 gate_json)={gj.get('deep_tier')}")
    print(f"      gate_json 证据键: {[k for k in gj.get('extra', {})]}")
finally:
    led.close()

# 3) admitted 存档同步标记退役
from qlworks.mining import bridge
adm = bridge.load_admitted()
hit = [f for f in adm["factors"] if f["name"] == NAME]
print(f"admitted 存档中是否含该因子: {'是' if hit else '否（未存档，无需改）'}")

print("\n=== 候选池现状 ===")
for f in data["factors"]:
    print(f"  {f['name']:12s} {f.get('tier',''):10s} {f.get('category',''):10s} {f.get('meaning','')}")
