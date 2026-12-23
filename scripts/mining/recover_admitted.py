"""从 candidate_pool.json 回捞丢失在 mining_pending.yaml 覆盖中的因子定义。

只接受评估前已存在的方向元数据；缺失、非法或冲突时跳过记录，禁止使用
ICIR、IC 或其他评估期证据回填 expected_direction。
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from qlworks.evaluation.factor_stats import _factor_direction_metadata  # noqa: E402
from qlworks.mining import bridge  # noqa: E402
from qlworks.mining import grammar as G  # noqa: E402


def _pre_evaluation_direction(rec: dict) -> str | None:
    """只从候选池记录的预评估元数据提取方向。

    入参:
        rec: candidate_pool.json 单条记录。
    出参:
        positive/negative；缺失、非法或冲突返回 None。
    边界:
        不读取 _metrics、latest_icir、_screening 等评估期字段；旧记录仅含
        direction 且无来源标记时视为不可信，避免历史 IC 符号回流。
    异常:
        无；字段结构异常按缺失处理。
    注意:
        新准入条目由 factor_stats.admit_entry 写入 expected_direction 与
        direction_source=pre_evaluation_metadata。
    """
    metadata = {
        "expected_direction": rec.get("expected_direction"),
        "logic": rec.get("logic"),
        "mining_meta": rec.get("mining_meta"),
    }
    if rec.get("direction_source") == "pre_evaluation_metadata":
        metadata["direction"] = rec.get("direction")
    return _factor_direction_metadata(metadata)


def build_recovery_entries(records: list[dict]) -> tuple[list[dict], dict, list[str]]:
    """把候选池记录转换为方向合规的归档恢复条目。

    入参:
        records: candidate_pool 的 factors/watchlist 记录列表。
    出参:
        (可写入 admitted 的条目, evidence 映射, 跳过原因列表)。
    边界:
        仅解析可验证表达式与预评估方向；无合法方向或指纹不符的记录一律跳过，
        不调用 ICIR 回填方向。
    异常:
        单条记录解析异常转为跳过原因，不影响其余记录。
    注意:
        本函数不读写文件，便于离线反例测试。
    """
    entries: list[dict] = []
    evidence: dict = {}
    skipped: list[str] = []
    for rec in records:
        name = str(rec.get("name") or "")
        meaning = str(rec.get("meaning") or "")
        match = re.search(r"自动生成表达式[:：]\s*(.+)$", meaning)
        if not match:
            skipped.append(name)
            continue
        expr = match.group(1).strip()
        try:
            node = G.parse(expr)
            G.validate(node)
        except Exception as exc:
            skipped.append(f"{name}(表达式非法:{exc})")
            continue
        fp = G.fingerprint(node)
        if bridge.name_for(fp) != name:
            skipped.append(f"{name}(指纹不符:{bridge.name_for(fp)})")
            continue
        expected_direction = _pre_evaluation_direction(rec)
        if expected_direction is None:
            skipped.append(f"{name}(缺少或冲突的预评估方向)")
            continue
        metrics = rec.get("_metrics") or {}
        meta = rec.get("mining_meta") or {}
        items = [{
            "fingerprint": fp,
            "node": node,
            "ic": metrics.get("ic_mean"),
            "icir": metrics.get("icir_nw"),
            "coverage": 1.0,
            "win_rate": 0.5,
            "horizon": rec.get("label_horizon") or meta.get("label_horizon"),
            "expected_direction": expected_direction,
        }]
        entries.extend(bridge.build_entries(
            items, family=rec.get("category"), engine="mining_random"
        ))
        evidence[fp] = {
            "tier": rec.get("tier"),
            "expected_direction": expected_direction,
            "ic_mean": metrics.get("ic_mean"),
            "icir_nw": metrics.get("icir_nw"),
            "admitted_at": rec.get("admitted_at"),
            "recovered_from": "candidate_pool.json",
        }
    return entries, evidence, skipped


def main() -> int:
    """执行归档恢复；只读候选池与待评估清单，幂等更新 admitted 存档。"""
    pool = json.loads(
        (ROOT / "factor_data" / "registry" / "candidate_pool.json").read_text(
            encoding="utf-8"
        )
    )
    records = list(pool.get("factors") or []) + list(pool.get("watchlist") or [])
    pending_path = ROOT / "factor_data" / "factor_library" / "mining_pending.yaml"
    have = {
        (f.get("mining_meta") or {}).get("fingerprint")
        for f in (
            yaml.safe_load(pending_path.read_text(encoding="utf-8")).get("factors") or []
        )
    }
    all_entries, evidence, skipped = build_recovery_entries(records)
    entries = [
        entry for entry in all_entries
        if (entry.get("mining_meta") or {}).get("fingerprint") not in have
    ]
    print(f"待回捞 {len(entries)} 条；跳过 {skipped}")
    if entries:
        bridge.upsert_admitted(entries, evidence=evidence)
    else:
        print("无需回捞")

    data = bridge.load_admitted()
    print("\n=== mining_admitted.yaml 现状 ===")
    for item in data["factors"]:
        meta = item.get("mining_meta") or {}
        print(
            f"{item['name']:12s} {item.get('status',''):9s} "
            f"{meta.get('family_inferred',''):15s} {item['expression']['qlib']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
