"""从 candidate_pool.json 回捞丢失在 mining_pending.yaml 覆盖中的因子定义，写入 mining_admitted.yaml。

背景：write_pending 整批覆盖导致 M_D9D1045C / M_52ECEE13 的表达式定义从 YAML 消失，
但 candidate_pool.json 的 meaning 字段仍留有表达式。本脚本按指纹幂等 upsert 回 admitted。
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from qlworks.mining import bridge
from qlworks.mining import grammar as G

pool = json.loads((ROOT / "factor_data" / "registry" / "candidate_pool.json").read_text(encoding="utf-8"))

records = list(pool.get("factors") or []) + list(pool.get("watchlist") or [])
pending_path = ROOT / "factor_data" / "factor_library" / "mining_pending.yaml"
import yaml
have = {(f.get("mining_meta") or {}).get("fingerprint")
        for f in (yaml.safe_load(pending_path.read_text(encoding="utf-8")).get("factors") or [])}

entries, evidence, skipped = [], {}, []
for rec in records:
    name = rec.get("name") or ""
    meaning = rec.get("meaning") or ""
    m = re.search(r"自动生成表达式[:：]\s*(.+)$", meaning)
    if not m:
        skipped.append(name)
        continue
    expr = m.group(1).strip()
    node = G.parse(expr)
    G.validate(node)          # 逆解析一遍，确认表达式仍在语法白名单内
    fp = G.fingerprint(node)
    if bridge.name_for(fp) != name:
        skipped.append(f"{name}(指纹不符:{bridge.name_for(fp)})")
        continue
    if fp in have:
        continue              # pending 里还在，无需回捞（但仍会进 admitted 存档）
    items = [{"fingerprint": fp, "node": node,
              "ic": (rec.get("_metrics") or {}).get("ic_mean"),
              "icir": (rec.get("_metrics") or {}).get("icir_nw"),
              "coverage": 1.0, "win_rate": 0.5}]
    entries.extend(bridge.build_entries(items, family=rec.get("category"), engine="mining_random"))
    evidence[fp] = {
        "tier": rec.get("tier"),
        "direction": rec.get("direction"),
        "ic_mean": rec.get("_metrics", {}).get("ic_mean"),
        "icir_nw": rec.get("_metrics", {}).get("icir_nw"),
        "admitted_at": rec.get("admitted_at"),
        "recovered_from": "candidate_pool.json",
    }

print(f"待回捞 {len(entries)} 条；跳过 {skipped}")
if entries:
    bridge.upsert_admitted(entries, evidence=evidence)
else:
    print("无需回捞")

data = bridge.load_admitted()
print("\n=== mining_admitted.yaml 现状 ===")
for f in data["factors"]:
    meta = f.get("mining_meta") or {}
    print(f"{f['name']:12s} {f.get('status',''):9s} {meta.get('family_inferred',''):15s} {f['expression']['qlib']}")