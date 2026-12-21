# -*- coding: utf-8 -*-
"""
因子集合（Factor Set）解析统一入口。

功能概述：
- 训练脚本（train_tree-doubao / train_linear / train_icir）不再各自硬编码
  `candidate_pool.json` 路径，统一通过本模块把"因子集合文件"解析为结构化对象。
- 解析时从统一资产目录读取当前阶段监控快照：默认 active_only 保留 active
  与未监控因子、排除 watch；支持 prefer_active 与 off 策略，并按 as_of 做时点隔离。
- 支持两种集合格式：
  1) 候选池 JSON（Alpha Book，factor_data/registry/candidate_pool.json）：
     仅保留 status 为 admitted（或缺省）的因子，附带 category / ICIR 供组合层配额使用；
  2) 精选 CSV（select_factors.py 输出）：优先取 `factor_name` 列，否则取第 2 列因子名。

输入/输出：
- resolve_factor_set(spec) -> FactorSet | None
- validate_factor_set(factor_set, factor_files) -> None（因子名缺失抛 ValueError）
- list_factor_sets() -> list[str]

边界条件：
- spec 为 None/空 时返回 None，调用方回退到 factor_files 全量加载；
- spec 指向的文件不存在时抛 FileNotFoundError（不做静默回退，避免因子集无声漂移）；
- 集合内无可用因子时抛 ValueError。

性能/安全注意事项：
- 仅读取本地 JSON/CSV，不执行任何表达式；文件规模小，无性能压力。
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

# 项目根目录：src/qlworks/factors/registry.py -> parents[3]
PROJECT_ROOT = Path(__file__).resolve().parents[3]
REGISTRY_DIR = PROJECT_ROOT / "factor_data" / "registry"
# 自建因子组合目录：与候选池并列，供 --factor-set 直接引用
FACTOR_SETS_DIR = PROJECT_ROOT / "factor_data" / "factor_sets"
DEFAULT_FACTOR_SET = "factor_data/registry/candidate_pool.json"


@dataclass(frozen=True)
class FactorSet:
    """因子集合：训练/选股阶段唯一因子名单来源。"""

    path: Path
    version: str
    members: tuple[dict, ...]  # [{"name": str, "category": str, "icir": float | None}, ...]
    source_count: int = 0
    monitor_policy: str = "off"
    monitor_as_of: str = ""

    @property
    def names(self) -> list[str]:
        """按集合内顺序返回因子名列表。"""
        return [m["name"] for m in self.members]

    @property
    def monitor_counts(self) -> dict[str, int]:
        """返回当前成员按监控状态的计数。"""
        counts: dict[str, int] = {}
        for member in self.members:
            status = str(member.get("monitor_status") or "unmonitored")
            counts[status] = counts.get(status, 0) + 1
        return counts


def _resolve_path(spec: str | Path) -> Path:
    """相对路径按项目根解析，绝对路径原样返回。"""
    path = Path(spec)
    return path if path.is_absolute() else PROJECT_ROOT / path


def _read_json_set(path: Path) -> tuple[str, list[dict]]:
    """解析候选池 JSON（Alpha Book），仅保留准入因子。"""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    members: list[dict] = []
    seen: set[str] = set()
    for entry in data.get("factors") or []:
        name = entry.get("name")
        if not name or name in seen:
            continue
        # 候选池中未显式标注状态的历史条目视为已准入
        if entry.get("status") not in (None, "admitted"):
            continue
        icir = entry.get("latest_icir")
        if icir is None:
            icir = (entry.get("_screening") or {}).get("latest_icir")
        member = {
            "name": str(name),
            "category": str(entry.get("category") or ""),
            "icir": icir,
        }
        for key in ("label_horizon", "direction", "suggested_rebalance_days"):
            if entry.get(key) is not None:
                member[key] = entry[key]
        members.append(member)
        seen.add(str(name))
    return str((data.get("_meta") or {}).get("set_version") or ""), members


def _read_csv_set(path: Path) -> tuple[str, list[dict]]:
    """解析精选 CSV（select_factors.py 输出），无类别信息。"""
    df = pd.read_csv(path)
    if "factor_name" in df.columns:
        series = df["factor_name"]
    elif df.shape[1] >= 2:
        series = df.iloc[:, 1]
    elif df.shape[1] == 1:
        series = df.iloc[:, 0]
    else:
        series = pd.Series(dtype=object)

    members: list[dict] = []
    seen: set[str] = set()
    for value in series.tolist():
        name = str(value).strip()
        if not name or name == "nan" or name in seen:
            continue
        members.append({"name": name, "category": "", "icir": None})
        seen.add(name)
    return path.stem, members


def _normalize_monitor_policy(policy: str | dict | None) -> dict:
    """归一化监控筛选策略。

    默认策略 ``active_only``：保留监控 active 因子，排除明确 watch 因子；
    ``keep_unmonitored=True`` 时保留没有监控快照的新因子/自定义集合成员。
    """
    if policy is None:
        return {
            "enabled": True,
            "mode": "active_only",
            "keep_unmonitored": True,
        }
    if isinstance(policy, str):
        raw = {"mode": policy}
    elif isinstance(policy, dict):
        raw = dict(policy)
    else:
        raw = {}
    enabled = bool(raw.get("enabled", True))
    mode = str(raw.get("mode") or raw.get("policy") or "active_only").strip().lower()
    mode = {
        "active": "active_only",
        "prefer": "prefer_active",
        "disabled": "off",
        "none": "off",
    }.get(mode, mode)
    if not enabled or mode == "off":
        mode = "off"
    if mode not in ("active_only", "prefer_active", "off"):
        raise ValueError(
            f"未知 monitor_filter.mode={mode!r}，可选 active_only/prefer_active/off"
        )
    return {
        "enabled": mode != "off",
        "mode": mode,
        "keep_unmonitored": bool(raw.get("keep_unmonitored", True)),
    }


def _load_monitor_statuses(
    names: list[str],
    *,
    as_of: str | None = None,
    catalog_db: str | Path | None = None,
    catalog_root: str | Path | None = None,
) -> dict[str, dict]:
    """从统一资产目录读取截至 as_of 的最新监控快照。"""
    try:
        from qlworks.asset_catalog import FactorAssetCatalog

        root = Path(catalog_root) if catalog_root is not None else PROJECT_ROOT
        with FactorAssetCatalog(db_path=catalog_db, root=root) as catalog:
            catalog.ensure_bootstrapped(root)
            return catalog.get_monitor_statuses(names, as_of=as_of)
    except Exception as exc:
        print(f"[factor_set] 当前阶段监控读取失败，按未监控处理: {exc}")
        return {}


def apply_monitor_policy(
    factor_set: FactorSet | None,
    policy: str | dict | None = None,
    *,
    as_of: str | None = None,
    catalog_db: str | Path | None = None,
    catalog_root: str | Path | None = None,
) -> FactorSet | None:
    """按当前阶段监控状态筛选并排序因子集合。

    active_only: 只保留 active 和未监控/数据不足因子，明确排除 watch。
    prefer_active: 保留全部成员，但按 active → 未监控 → watch 排序。
    off: 保持原始名单顺序。
    """
    if factor_set is None:
        return None
    cfg = _normalize_monitor_policy(policy)
    mode = cfg["mode"]
    if mode == "off":
        return factor_set

    names = factor_set.names
    statuses = _load_monitor_statuses(
        names,
        as_of=as_of,
        catalog_db=catalog_db,
        catalog_root=catalog_root,
    )
    enriched: list[dict] = []
    for original in factor_set.members:
        member = dict(original)
        monitor = statuses.get(member["name"]) or {}
        member["monitor_status"] = str(monitor.get("status") or "unmonitored")
        member["monitor_ic_mean"] = monitor.get("ic_mean")
        member["monitor_icir_nw"] = monitor.get("icir_nw")
        member["monitor_window_end"] = monitor.get("window_end") or ""
        member["monitor_run_id"] = monitor.get("run_id") or ""
        enriched.append(member)

    keep_unmonitored = cfg["keep_unmonitored"]
    if mode == "active_only":
        kept = [
            m for m in enriched
            if m["monitor_status"] == "active"
            or (
                keep_unmonitored
                and m["monitor_status"] in ("unmonitored", "insufficient_data")
            )
        ]
    else:
        kept = enriched

    if not kept:
        counts = {}
        for member in enriched:
            st = member["monitor_status"]
            counts[st] = counts.get(st, 0) + 1
        raise ValueError(
            f"当前阶段监控过滤后无可用因子（policy={mode}, as_of={as_of or 'latest'}, "
            f"原始={len(enriched)}, 状态={counts}）"
        )

    priority = {"active": 0, "unmonitored": 1, "insufficient_data": 1, "watch": 2}
    kept.sort(key=lambda m: priority.get(m["monitor_status"], 1))
    return FactorSet(
        path=factor_set.path,
        version=factor_set.version,
        members=tuple(kept),
        source_count=factor_set.source_count or len(factor_set.members),
        monitor_policy=mode,
        monitor_as_of=str(as_of or "")[:10],
    )


def filter_factor_names_by_monitor(
    names: list[str],
    policy: str | dict | None = None,
    *,
    as_of: str | None = None,
    catalog_db: str | Path | None = None,
    catalog_root: str | Path | None = None,
) -> list[str]:
    """对纯因子名列表应用监控策略，供非 FactorSet 训练入口复用。"""
    source = FactorSet(
        path=Path("<memory>"),
        version="memory",
        members=tuple({"name": str(n), "category": "", "icir": None} for n in names),
        source_count=len(names),
    )
    picked = apply_monitor_policy(
        source,
        policy,
        as_of=as_of,
        catalog_db=catalog_db,
        catalog_root=catalog_root,
    )
    return picked.names if picked is not None else []


def resolve_factor_set(
    spec: str | Path | None,
    *,
    monitor_policy: str | dict | None = None,
    as_of: str | None = None,
    catalog_db: str | Path | None = None,
    catalog_root: str | Path | None = None,
) -> FactorSet | None:
    """解析因子集合文件；spec 为空时返回 None（调用方回退 factor_files 全量）。

    Args:
        spec: 集合文件路径（相对项目根或绝对路径），.json 候选池 / .csv 精选名单。
        monitor_policy: 当前阶段监控筛选策略；None 使用 active_only 默认策略。
        as_of: 监控快照时点；只使用 window_end 不晚于该日期的记录。
    Returns:
        FactorSet 或 None。
    Raises:
        FileNotFoundError: 文件不存在（不静默回退）。
        ValueError: 集合内无可用因子。
    """
    if not spec:
        return None
    path = _resolve_path(spec)
    if not path.exists():
        raise FileNotFoundError(f"因子集合文件不存在: {path}")

    if path.suffix.lower() == ".csv":
        version, members = _read_csv_set(path)
    else:
        version, members = _read_json_set(path)

    if not members:
        raise ValueError(f"因子集合内无可用因子: {path}")
    factor_set = FactorSet(
        path=path,
        version=version or path.stem,
        members=tuple(members),
        source_count=len(members),
    )
    return apply_monitor_policy(
        factor_set,
        monitor_policy,
        as_of=as_of,
        catalog_db=catalog_db,
        catalog_root=catalog_root,
    )


def validate_factor_set(factor_set: FactorSet, factor_files: str | list[str]) -> None:
    """校验集合内因子名均能在 YAML 因子库中找到，缺名直接报错。

    说明：FactorLibraryManager 对未命中的因子名是静默丢弃的，若不显式校验，
    训练端会悄悄少用因子，导致实验结果不可复现。

    Raises:
        ValueError: 存在无法解析的因子名（报文列出前 10 个）。
    """
    from qlworks.factors.manager import FactorLibraryManager

    packages = [factor_files] if isinstance(factor_files, str) else list(factor_files)
    _, found = FactorLibraryManager().get_expressions(packages, factor_names=factor_set.names)
    missing = [n for n in factor_set.names if n not in set(found)]
    if missing:
        preview = missing[:10]
        suffix = "..." if len(missing) > 10 else ""
        raise ValueError(
            f"因子集合 {factor_set.path.name} 中 {len(missing)} 个因子在 YAML 因子库中不存在: "
            f"{preview}{suffix}；请检查 factor_files={packages} 或更新集合文件"
        )


def _is_factor_set_file(path: Path) -> bool:
    """轻量判断 registry 目录下文件是否为因子集合。

    约定：候选池带 `_meta`（不带下划线的 meta 是因子主注册表 registry.json），
    或成员条目显式带 status 字段；据此排除 registry.json / lifecycle_log.json 等非集合文件。
    """
    if path.suffix.lower() == ".csv":
        return True
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            return False
        factors = data.get("factors") or []
        if not factors:
            return False
        return isinstance(data.get("_meta"), dict) or any("status" in e for e in factors if isinstance(e, dict))
    except Exception:
        return False


def list_factor_sets() -> list[str]:
    """列出 registry 与 factor_sets 目录下可用的因子集合文件（相对项目根路径）。"""
    results: list[str] = []
    for directory in (REGISTRY_DIR, FACTOR_SETS_DIR):
        if not directory.exists():
            continue
        results.extend(
            p.relative_to(PROJECT_ROOT).as_posix()
            for p in sorted(directory.iterdir())
            if p.is_file() and p.suffix.lower() in (".json", ".csv") and _is_factor_set_file(p)
        )
    return results
