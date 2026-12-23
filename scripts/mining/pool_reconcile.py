"""候选池断链对账：以统一资产目录为真值源，回填 candidate_pool.json 投影。

背景:
    候选池曾被整体清空一次（candidate_pool.json 的 version=v11_cleared，
    factors 归零），而已入池因子只留在 mining_admitted.yaml 存档里。
    下游训练（train_tree-doubao.py）读候选池取因子名单，池里没有 = 白挖。
    首次访问会自动把旧 JSON/YAML 迁入统一资产目录；此后以目录为准，
    本脚本把"已入池但池里找不到"的因子补回，幂等可反复执行。

判据:
    - mining_admitted.yaml 里 status=admitted 的因子 → 应出现在 pool["factors"]
    - 其余（watchlist / 非 admitted）→ 若池内两个列表都没有，补进 watchlist
    - 已在池内的条目一律不动，避免覆盖深评时写入的 eval_tags / 三关证据

用法:
    python scripts/mining/pool_reconcile.py           # 只体检，打印差异
    python scripts/mining/pool_reconcile.py --apply   # 实际写回

注意事项:
    - 回填条目的 admitted_at 记原存档时间；另加 _rebuilt 字段留痕，
      便于事后区分"正常入池"与"断链重建"。
    - 不重跑三关检验：该因子当初已通过准入，此处只补数据，不重审。
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from qlworks.evaluation.factor_stats import (  # noqa: E402
    admit_entry,
    load_candidate_pool,
    normalize_factor_family,
    save_candidate_pool,
)
from qlworks.mining.bridge import load_admitted  # noqa: E402

POOL_PATH = PROJECT_ROOT / "factor_data" / "registry" / "candidate_pool.json"
ADMIT_PATH = PROJECT_ROOT / "factor_data" / "factor_library" / "mining_admitted.yaml"

# 与 factor_screen.py 保持一致的准入窗口参数（admit_entry 不消费，仅写入 _meta）
_THRESHOLDS = {
    "corr_max": 0.75,
    "icir_improve_min": 0.05,
    "admission_cutoff_date": "2023-01-01",
    "admission_window_years": 3,
}


def _read_admitted(
    path: Path, *, allow_catalog_fallback: bool = False
) -> list:
    """读入池存档，返回因子条目列表。

    入参:
        path: admitted 存档路径。
        allow_catalog_fallback: 是否显式允许目录读取失败后回退 YAML。
    出参:
        有效因子条目列表；文件缺失返回空列表。
    边界:
        标准路径优先读统一资产目录；目录异常默认显式失败，禁止静默降级。
    异常:
        目录读取失败且未显式允许回退，或 YAML 解析失败时抛出 RuntimeError。
    注意:
        回退分支必须打印 WARNING，避免把降级结果误认为资产目录事实源。
    """
    if path.resolve() == ADMIT_PATH.resolve():
        try:
            return [
                f for f in (load_admitted().get("factors") or [])
                if isinstance(f, dict) and f.get("name")
            ]
        except Exception as exc:
            if not allow_catalog_fallback:
                raise RuntimeError(
                    f"统一资产目录读取失败，拒绝静默回退 YAML: {exc}"
                ) from exc
            print(
                "[WARNING][对账] 显式允许统一资产目录读取失败回退 YAML 存档"
                f"（{exc}）"
            )
    if not path.exists():
        return []
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except Exception as exc:
        raise RuntimeError(f"admitted 存档解析失败: {exc}") from exc
    return [f for f in (data.get("factors") or []) if isinstance(f, dict) and f.get("name")]


def _rebuild_entry(f: dict) -> dict | None:
    """把存档条目还原成候选池标准条目。

    入参:
        f: mining_admitted.yaml 的单条记录
        出参:
            admit_entry 结构的 dict；缺少深评指标或预评估方向元数据时返回 None。
    """
    meta = f.get("mining_meta") or {}
    ev = meta.get("deep_evidence") or {}
    ic_mean = ev.get("ic_mean")
    icir_nw = ev.get("icir_nw", f.get("latest_icir"))
    if ic_mean is None:
        return None

    expr = (f.get("expression") or {}).get("qlib") or ""
    factor_info = {
        "category": f.get("category") or meta.get("family_inferred") or "",
        "sub_category": f.get("sub_category") or "",
        "meaning": f.get("meaning") or "",
        "_source_file": "",
        "expression": {"qlib": expr},
        "horizon_profile": meta.get("horizon_profile") or {},
        "logic": dict(f.get("logic") or {}),
        "expected_direction": (
            f.get("expected_direction")
            or (f.get("logic") or {}).get("expected_direction")
            or meta.get("expected_direction")
            or ""
        ),
        "direction_source": (
            f.get("direction_source")
            or (f.get("logic") or {}).get("direction_source")
            or meta.get("direction_source")
            or "unknown_backfill"
        ),
        "mining_meta": dict(meta),
    }
    tier = ev.get("tier") or "satellite"
    entry = admit_entry(str(f["name"]), factor_info, {}, tier,
                        float(ic_mean), float(icir_nw or 0.0), eval_tags=None,
                        label_horizon=meta.get("label_horizon"))
    if entry is None:
        return None
    # 留痕：区分正常入池与断链重建
    entry["admitted_at"] = ev.get("admitted_at") or entry.get("admitted_at")
    entry["_rebuilt"] = {
        "at": datetime.now().isoformat(timespec="seconds"),
        "reason": "候选池被清空后从 mining_admitted.yaml 回填",
        "family": normalize_factor_family(f.get("category") or ""),
        "expression": expr,
    }
    return entry


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="候选池断链对账（幂等）")
    ap.add_argument("--apply", action="store_true", help="实际写回；缺省只打印差异")
    ap.add_argument(
        "--allow-catalog-fallback",
        action="store_true",
        help="显式允许统一资产目录读取失败时回退 YAML 并打印 WARNING",
    )
    args = ap.parse_args(argv)

    admitted = _read_admitted(
        ADMIT_PATH,
        allow_catalog_fallback=bool(args.allow_catalog_fallback),
    )
    pool = load_candidate_pool(POOL_PATH, _THRESHOLDS)

    in_factors = {str(f.get("name")) for f in (pool.get("factors") or []) if isinstance(f, dict)}
    in_watch = {str(f.get("name")) for f in (pool.get("watchlist") or []) if isinstance(f, dict)}
    in_retired = {str(f.get("name")) for f in (pool.get("retired") or []) if isinstance(f, dict)}

    print(f"[对账] 存档 {len(admitted)} 条 | 池 factors {len(in_factors)} 条 | "
          f"watchlist {len(in_watch)} 条 | retired {len(in_retired)} 条")

    to_factors, to_watch, skipped = [], [], []
    for f in admitted:
        name = str(f["name"])
        if name in in_factors or name in in_watch:
            skipped.append((name, "已在池内"))
            continue
        if name in in_retired:
            skipped.append((name, "已退役，不回填"))
            continue
        entry = _rebuild_entry(f)
        if entry is None:
            skipped.append((name, "存档缺深评 IC，无法重建"))
            continue
        if str(f.get("status") or "") == "admitted":
            to_factors.append(entry)
        else:
            to_watch.append(entry)

    for name, why in skipped:
        print(f"  · 跳过 {name}: {why}")
    for e in to_factors:
        print(f"  + 补入 factors   {e['name']}  tier={e['tier']} ic={e['_metrics']['ic_mean']:+.4f} "
              f"icir={e['_metrics']['icir_nw']:+.3f}")
    for e in to_watch:
        print(f"  + 补入 watchlist {e['name']}  tier={e['tier']}")

    if not to_factors and not to_watch:
        print("[对账] 无断链，候选池与存档一致")
        return 0

    if not args.apply:
        print(f"[对账] 待回填 factors={len(to_factors)} watchlist={len(to_watch)}；"
              f"加 --apply 写回")
        return 0

    pool["factors"] = list(pool.get("factors") or []) + to_factors
    pool["watchlist"] = list(pool.get("watchlist") or []) + to_watch
    stats = pool.setdefault("stats", {})
    stats["total_candidates"] = len(pool["factors"])
    stats["admitted"] = sum(1 for f in pool["factors"] if f.get("status") == "admitted")
    stats["watchlisted"] = len(pool["watchlist"])
    stats["retired"] = len(pool.get("retired") or [])
    pool.setdefault("_meta", {})["updated_at"] = datetime.now().isoformat(timespec="seconds")
    pool["updated_at"] = pool["_meta"]["updated_at"]
    save_candidate_pool(pool, POOL_PATH)
    print(f"[对账] 已写回：factors {len(pool['factors'])} 条，watchlist {len(pool['watchlist'])} 条")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
