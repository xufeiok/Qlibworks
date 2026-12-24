"""bridge.py — 落地桥：把快筛通过的候选写成因子库 YAML 与 factor-list。

[定位]
    挖掘器与既有 A/B/C 管线之间的唯一接缝。挖出来的表达式必须先变成
    标准 YAML 条目（expression.qlib 形式），才能被 batch_compute 全量计算、
    被 factor_screen 深评。这里不做任何"绕过准入"的捷径。

[能力]
    name_for(fp)               指纹 → 因子名（M_ + 前 8 位）
    write_pending(items, ...)  生成 factor_data/factor_library/mining_pending.yaml（批次清单，整批覆盖）
    upsert_admitted(...)       维护 factor_data/factor_library/mining_admitted.yaml（入池存档，只增不删）
    write_factor_list(...)     生成 factor-list JSON（供 --factor-list 消费）

[注意]
    1) 两个 YAML 语义不同，不可混用：
       - mining_pending.yaml  = 本批次待评估候选，整批覆盖，是中间产物；
       - mining_admitted.yaml = 已通过深评的因子存档，按 fingerprint 幂等 upsert，
                                只增不删（退役用 status 标记），是唯一权威定义源。
       早期只有 pending 一个文件，导致"入池因子的定义"被下一批覆盖抹掉
       （M_D9D1045C / M_52ECEE13 曾因此丢定义），入池必须同时写 admitted。
    2) 因子名只用指纹前缀，不做语义化命名；语义命名留到人工转正阶段，
       避免自动生成的"假理论"污染逻辑说明。
    3) mining_pending.yaml 不在 FAMILY_FILE 映射内，不会被 A 段自动纳入；只有显式
       --factor-list 才会进入深评，符合"配额制"的设计。mining_admitted.yaml 同理，
       需要参与计算时按策略名显式加载。
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import yaml

from qlworks.mining import grammar as G
from qlworks.mining import theory as T


def _project_root() -> Path:
    return Path(__file__).resolve().parents[3]


def atomic_write_text(path: Path, text: str) -> None:
    """原子写入文本文件，避免进程中断留下半截 YAML/JSON。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name, suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except Exception:
        try:
            os.unlink(tmp)
        except Exception:
            pass
        raise


# 兼容历史内部调用名。
_atomic_write_text = atomic_write_text


def load_queue_factor(name: str, mining_dir: Optional[str | Path] = None) -> Optional[Dict]:
    """从待深评队列 YAML 读取单个因子定义。

    入参:
        name: 因子名（M_ 前缀）。
        mining_dir: 队列目录；None 使用项目 factor_data/mining。
    出参:
        兼容 factor_screen 的因子定义字典；未找到返回 None。
    说明:
        必须保留 mining_meta、parameters 与 label_horizon，避免 20 日慢变量
        进入深评后被静默按 5 日标签重算；同时保留预评估 expected_direction，
        供组合净边际门按元数据确定方向。
    """
    base = Path(mining_dir) if mining_dir is not None else (_project_root() / "factor_data" / "mining")
    for filename, strategy_name in (("mining_queue.yaml", "mining_queue"),
                                    ("mining_pending.yaml", "mining_pending")):
        p = base / filename
        if not p.exists():
            continue
        try:
            cfg = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        except Exception:
            continue
        for fd in cfg.get("factors", []) or []:
            if not isinstance(fd, dict) or fd.get("name") != name:
                continue
            expr = fd.get("expression", "")
            duckdb_expr = ""
            if isinstance(expr, dict):
                duckdb_expr = str(expr.get("duckdb", ""))
                expr = str(expr.get("qlib", str(expr)))
            meta = fd.get("mining_meta") or {}
            params = fd.get("parameters") or {}
            try:
                horizon = int(
                    fd.get("label_horizon")
                    or meta.get("label_horizon")
                    or params.get("label_horizon")
                    or 5
                )
            except (TypeError, ValueError):
                horizon = 5
            logic = dict(fd.get("logic") or {})
            return {
                "name": name,
                "expr": str(expr),
                "duckdb_expr": duckdb_expr,
                "category": strategy_name,
                "_item_category": fd.get("category", ""),
                "sub_category": fd.get("sub_category", ""),
                "meaning": fd.get("meaning", ""),
                "_source_file": "",
                "logic": logic,
                "direction": fd.get("direction") or "",
                "expected_direction": (
                    fd.get("expected_direction")
                    or logic.get("expected_direction")
                    or meta.get("expected_direction")
                    or meta.get("direction")
                    or ""
                ),
                "mining_meta": dict(meta),
                "parameters": dict(params),
                "label_horizon": horizon,
            }
    return None


def extract_factor_expression(info: Optional[Dict]) -> str:
    """从因子定义字典中兼容提取 Qlib 表达式。

    入参:
        info: factor_screen / bridge 返回的因子定义字典。
    出参:
        规范化后的 Qlib 表达式字符串；缺失时返回空串。
    边界:
        同时兼容 ``expr`` 与 ``expression.qlib`` 两种历史结构。
    """
    if not isinstance(info, dict):
        return ""
    expr = info.get("expr")
    if isinstance(expr, str) and expr.strip():
        return expr.strip()
    expression = info.get("expression")
    if isinstance(expression, dict):
        qlib_expr = expression.get("qlib")
        if isinstance(qlib_expr, str) and qlib_expr.strip():
            return qlib_expr.strip()
    elif isinstance(expression, str) and expression.strip():
        return expression.strip()
    return ""


def name_for(fp: str) -> str:
    """指纹 → 因子名，保证唯一且可回溯到账本记录。"""
    return "M_" + fp[:8].upper()


# 家族推断用的字段/算子清单（与 factor_data/field_registry.yaml、grammar 白名单保持一致）
_FIN_FIELDS = {
    "$roe", "$roa", "$grossprofit_margin", "$netprofit_margin", "$debt_to_assets",
    "$current_ratio", "$eps", "$ocfps", "$netprofit_yoy", "$dt_netprofit_yoy",
    "$basic_eps_yoy", "$tr_yoy",
}
_SIZE_FIELDS = {"$total_mv", "$circ_mv"}
_LIQ_FIELDS = {"$amount", "$volume"}
_PRICE_FIELDS = {"$open", "$high", "$low", "$close"}
_RISK_OPS = {"Std", "Corr"}
# [C2] 2026-12-16 接入 ClickHouse 估值/资金流字段后的分派依据
_VALUE_FIELDS = {"$pe_ttm", "$pb", "$ps_ttm", "$dv_ttm"}
_FLOW_FIELDS = {"$money_flow", "$rzye"}
_TURNOVER_FIELDS = {"$turnover_rate"}


def family_fields(family: str) -> "set[str] | None":
    """定向挖掘的叶子字段池：给定家族，返回该家族应当使用的字段集合。

    入参:
        family: quality / value / sentiment / momentum_price / risk
    出参:
        set[str] 字段集合；None 表示不约束（auto / other / 未知家族）
    说明:
        [B2] 定向挖掘原先把生成结果"事后强标"成目标家族，导致
        Max(Rank($close,60),10) 这种纯价格因子被写成 quality 进待选池，
        家族语义与门槛全部错配。改为生成前锁字段池 + 生成后按 infer_family 校验。
        value 家族当前没有估值原料（无 pe/pb/bps），返回空集的字段交集，
        由调用方提示"先补字段"——这比强行拿财务字段冒充 value 诚实。
    """
    if family == "quality":
        return set(_FIN_FIELDS)
    if family == "value":
        # [C2] 估值原料已接入（pe_ttm/pb/ps_ttm/dv_ttm），value 不再空置
        return set(_VALUE_FIELDS)
    if family == "sentiment":
        # [2026-12-17] 去掉 _SIZE_FIELDS：infer_family 对"纯规模无价格"判 risk，
        # 实测带上 $circ_mv/$total_mv 时 200 条生成样本里 95 条（48%）生成完就被
        # 定性为 risk 并在定向过滤里丢弃，等于预算打对折；且纯规模表达式本就
        # 过不了 is_size_only/size_r2 门（市值伪装）。规模暴露交给 risk 族。
        return set(_LIQ_FIELDS) | set(_FLOW_FIELDS) | set(_TURNOVER_FIELDS)
    if family == "momentum_price":
        return set(_PRICE_FIELDS)
    if family == "risk":
        return set(_SIZE_FIELDS) | set(_PRICE_FIELDS)
    return None


def infer_family(node: G.Node) -> str:
    """按表达式形态推断质检家族（决定 A 段用哪套门槛）。

    入参:
        node: 已通过 grammar 校验的表达式树
    出参:
        quality / value / risk / sentiment / momentum_price 之一
    说明:
        这是"质检链分派"而不是语义命名：同一表达式挂到错误家族会被用错门槛
        （量价族 |ICIR| 门槛 0.40，规模类因子天然到不了），导致整批被误杀。
        规则按优先级：
            1) 含财务字段 → quality（慢变量，门槛最低但要求中性化后仍显著）
            2) 以波动/相关算子为主（Std/Corr）→ risk（不做 IC 强制，查区分度与稳定性）
            3) 只含规模字段（无价格）：
               - 同时含成交额/成交量 → sentiment（市值÷成交额=换手率倒数，属流动性/情绪）
               - 否则 → risk（纯规模是风险/风格暴露）
            4) 只含量能字段（无价格、无规模）→ sentiment（量比、成交额趋势）
            5) 其余（趋势、水平、日内收益）→ momentum_price
        推断结果写进 YAML 的 mining_meta.family_inferred，转正时由人工复核。

    [规则修订 2026-12-15]
        旧规则有两个实质错判，已按实证修正：
        a) 旧规则要求 size 与 liquidity **同时**出现才判 value。结果换手率倒数
           （$total_mv/$amount）被判 value，套上 value 的 |ICIR|>=0.50 与强制行业+市值
           中性化，成为误杀来源。
        b) 纯规模（Log($circ_mv)）被判 momentum_price，与库里既有归属冲突：
           factor_screen 的 risk.direction_map 已登记 circ_mv=neg、total_mv_log=neg，
           说明规模本来就按风险/风格因子管理。
        另：sentiment 此前**不可能被推断出来**（旧规则只有 4 个返回分支），
        而 FAMILY_DEFS 有 5 族、sentiment 的 quota(4,6) 长期闲置。

    [为什么不产出 value]（2026-12-16 已过时，保留说明演变）
        旧字段空间没有估值原料（无 pb/pe/bps），value 长期空置。
        C2 接入 $pe_ttm/$pb/$ps_ttm/$dv_ttm 后已具备判 value 的原料，
        规则改为"含估值字段 → value"，且优先于财务字段——
        估值因子若被套上 quality 的门槛（0.015/0.30 + 强制行业市值中性化）
        会系统性误杀，因为价值溢价本身高度依赖行业暴露。
    """
    ops = set()
    fields = set()

    def walk(n: G.Node) -> None:
        if n.op:
            ops.add(str(n.op))
        if n.field:
            fields.add(str(n.field))
        for c in n.args:
            walk(c)

    walk(node)
    # [C2] 估值字段优先：纯估值因子必须走 value 门槛，不能被往后判成量价族
    if fields & _VALUE_FIELDS:
        return "value"
    if fields & _FIN_FIELDS:
        return "quality"
    if ops & _RISK_OPS:
        return "risk"
    # [C2] 资金流 / 融资余额 / 换手率 → sentiment（流动性、情绪维度）
    if fields & (_FLOW_FIELDS | _TURNOVER_FIELDS):
        return "sentiment"
    has_size = bool(fields & _SIZE_FIELDS)
    has_liq = bool(fields & _LIQ_FIELDS)
    has_price = bool(fields & _PRICE_FIELDS)
    if has_size and not has_price:
        return "sentiment" if has_liq else "risk"
    if has_liq and not has_price and not has_size:
        return "sentiment"
    return "momentum_price"


def _theory_draft(node: G.Node, engine: str) -> str:
    """生成自动挖掘候选的经济含义初稿。

    入参:
        node: 因子 AST（权威定义）；engine: 挖掘引擎名（gp/random/...），用于溯源标注。
    出参:
        中文描述：结构翻译 + 引擎溯源 + "需人工复核"的边界提示。
    边界:
        AST 为空或翻译失败时退化为仅含溯源标注的一句话，不返回空串
        （资产表 theory 字段不允许留空，避免下游把空值当成"无需解释"）。
    注意:
        文案是机器初稿，人工转正时应按实测表现改写；不宣称任何收益预期。
    """
    body = T.describe_theory(node) or "结构未识别"
    return f"{body}（自动挖掘候选：{engine or 'random'} 生成，机器初稿；转正前需人工复核经济含义）"


def _guess_return_source(node: G.Node) -> str:
    """从表达式里挑一个字段作为 return_source（语义元数据，不参与计算）。"""
    found: List[str] = []

    def walk(n: G.Node) -> None:
        if n.field:
            found.append(n.field)
        for c in n.args:
            walk(c)

    walk(node)
    for name in ("$close", "$amount", "$volume", "$circ_mv"):
        if name in found:
            return name.lstrip("$")
    return found[0].lstrip("$") if found else "close"


def build_entries(items: Sequence[Dict], family: Optional[str] = None,
                  engine: str = "template") -> List[Dict]:
    """把候选转成因子库条目（dict 列表）。

    入参:
        items: [{fingerprint, node, ic, icir, win_rate, coverage}, ...]
        family: 强制家族名；None 表示逐条按形态推断（推荐，避免门槛错配）
        engine: 生成引擎标识
    出参:
        YAML 条目列表
    """
    from qlworks.evaluation.factor_stats import _factor_direction_metadata

    entries: List[Dict] = []
    for it in items:
        node: G.Node = it["node"]
        fp = it["fingerprint"]
        expr = G.to_qlib(node)
        depth, nodes = G.complexity(node)
        ic = it.get("ic")
        icir = it.get("icir")
        fam = family or infer_family(node)
        label_horizon = int(it.get("horizon") or 5)
        horizon_profile = it.get("horizon_profile") or {}
        expected_direction = _factor_direction_metadata(it)
        direction_source = str(it.get("direction_source") or "").strip()
        suggested_rebalance = (
            horizon_profile.get("suggested_rebalance_days") or label_horizon
        )
        params = {
            # 回看按 AST 静态推断（窗口嵌套累加、Ref 带符号），
            # 不再用 max(常量) 近似：Mean(Mean($close,20),20) 真实需要 38 天。
            "lookback": G.longest_back_rolling(node),
            "lookback_days": G.back_rolling_days(node),
            "freq": "daily",
            "label_horizon": label_horizon,
            "suggested_rebalance_days": suggested_rebalance,
        }
        mining_meta = {
            "fingerprint": fp,
            "engine": engine,
            "family_inferred": fam,
            "depth": depth,
            "nodes": nodes,
            "fast_ic": round(float(ic), 5) if ic is not None else None,
            "fast_icir": round(float(icir), 4) if icir is not None else None,
            "fast_win_rate": round(
                float(1.0 - float(it.get("win_rate") or 0)) if (icir or 0) < 0
                else float(it.get("win_rate") or 0), 4),
            "fast_coverage": round(float(it.get("coverage") or 0), 4),
            # 标签周期：5=常规量价；20=慢变量家族专用；深评/准入按该周期复算。
            "label_horizon": label_horizon,
            "suggested_rebalance_days": suggested_rebalance,
            "fast_ic_5d": (round(float(it["ic_5d"]), 5)
                           if it.get("ic_5d") is not None else None),
        }
        for key in ("panel_version", "label_version"):
            if it.get(key):
                mining_meta[key] = str(it[key])
        if it.get("experiment_id"):
            mining_meta["experiment_id"] = str(it["experiment_id"])
        if isinstance(it.get("experiment_identity"), dict) and it["experiment_identity"]:
            mining_meta["experiment_identity"] = dict(it["experiment_identity"])
        if horizon_profile:
            mining_meta["horizon_profile"] = horizon_profile
        logic = {
            "return_source": _guess_return_source(node),
            # 自动生成的候选没有人工写好的经济学假设：这里按 AST 结构生成机器初稿
            # （数据面/加工链/信号读数），人工转正时在此基础上改写，而不是从空白开始。
            "theory": _theory_draft(node, engine),
        }
        if expected_direction is not None:
            logic["expected_direction"] = expected_direction
        entry = {
            "name": name_for(fp),
            "version": "0.1-auto",
            "category": f"自动挖掘-{fam}",
            "sub_category": f"mining_{engine}",
            # AST 是权威定义；expression.qlib 是可由它重新生成的派生产物。
            "ast": G.node_to_dict(node),
            "ast_schema": G.AST_SCHEMA_VERSION,
            "grammar_version": G.GRAMMAR_VERSION,
            "expression": {"qlib": expr},
            "logic": logic,
            "parameters": params,
            "data_source": "qlib",
            "meaning": f"自动生成表达式：{expr}",
            "ref": "auto-mining",
            "mining_meta": mining_meta,
        }
        if expected_direction is not None:
            entry["expected_direction"] = expected_direction
        if direction_source:
            entry["direction_source"] = direction_source
        entries.append(entry)
    return entries


def _consts(node: G.Node) -> List[G.Node]:
    out: List[G.Node] = []
    if node.const is not None:
        out.append(node)
    for c in node.args:
        out.extend(_consts(c))
    return out


def write_pending(entries: Sequence[Dict], path: Optional[str] = None,
                  note: str = "") -> str:
    """写出 mining_pending.yaml（批次清单，整批覆盖）。

    [注意] 该文件是中间产物，被下一批覆盖是设计意图。任何"已入池"的因子
    必须同步 upsert_admitted()，否则定义会在下一批消失。
    [2026-12-17 P1] 落点从 factor_data/factor_library/ 改到 factor_data/mining/：
    factor_library 下的每个 *.yaml 都会被 FactorLibraryManager.list_strategies()
    当作正式策略文件，batch_compute --all / sync_factors --all 会把未放行的
    pending/queue 因子一并算全量并写 warehouse。mining 目录不参与全量扫描。

    出参:
        写入的文件路径。
    """
    p = Path(path) if path else (_project_root() / "factor_data" / "mining" / "mining_pending.yaml")
    header = {
        "strategy_name": "mining_pending",
        "strategy_name_cn": "自动挖掘待评估候选",
        "description": "由 src/qlworks/mining 产出，仅供 --factor-list / --category 临时消费，不参与正式家族聚合。",
        "note": note or "整批覆盖写入；已入池因子请确认已写入 mining_admitted.yaml。",
        "factors": list(entries),
    }
    _atomic_write_text(p, yaml.safe_dump(header, allow_unicode=True, sort_keys=False))
    return str(p)


ADMITTED_FILENAME = "mining_admitted.yaml"


def _admitted_path(path: Optional[str] = None) -> Path:
    return Path(path) if path else (
        _project_root() / "factor_data" / "factor_library" / ADMITTED_FILENAME)


def _catalog_root_for_admitted(path: Optional[str] = None) -> Optional[Path]:
    """标准 factor_data/factor_library/mining_admitted.yaml 启用统一目录。"""
    p = _admitted_path(path).resolve()
    expected = ("factor_data", "factor_library", ADMITTED_FILENAME)
    if len(p.parts) >= 3 and tuple(p.parts[-3:]) == expected:
        return p.parents[2]
    return None


def load_admitted(path: Optional[str] = None) -> Dict:
    """读取入池存档；文件不存在时返回空骨架（不抛异常）。"""
    p = _admitted_path(path)
    catalog_root = _catalog_root_for_admitted(path)
    if catalog_root is not None:
        from qlworks.asset_catalog import FactorAssetCatalog

        with FactorAssetCatalog(root=catalog_root) as catalog:
            catalog.ensure_bootstrapped(catalog_root)
            archive = catalog.export_admitted_archive()
            if archive.get("factors") or not p.exists():
                return archive
    if not p.exists():
        return {"strategy_name": "mining_admitted", "factors": []}
    data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    data.setdefault("factors", [])
    return data


def upsert_admitted(entries: Sequence[Dict], path: Optional[str] = None,
                    status: str = "admitted",
                    evidence: Optional[Dict[str, Dict]] = None,
                    reactivate_retired: bool = False,
                    run_id: str = "") -> str:
    """把已通过深评的因子写入统一资产目录，并重建 mining_admitted.yaml 投影。

    入参:
        entries:  build_entries() 产出的条目列表（必须含 mining_meta.fingerprint）
        status:   入池状态，默认 admitted；退役传 retired（保留定义，不删条目）
        evidence: {fingerprint: {...}} 深评证据，合并进 mining_meta.deep_evidence
        reactivate_retired: 是否允许把已退役因子恢复为 status；默认 False
    出参:
        兼容投影文件路径。
    说明:
        标准目录结构下先更新 factor_data/mining/trials.db 资产目录，再生成 YAML；
        幂等：同 fingerprint 已存在时只更新状态与证据，不重复追加。
        已存在且 status 为 retired 的，除非本次显式传 status="admitted"，否则不回滚。
    """
    from qlworks.evaluation.factor_stats import _factor_direction_metadata

    if str(status or "").strip().lower() in ("admitted", "admit"):
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            if _factor_direction_metadata(entry) is None:
                raise ValueError(
                    "归档 admitted 条目缺少合法预评估方向: "
                    + str(entry.get("name") or "<unknown>")
                )
    p = _admitted_path(path)
    catalog_root = _catalog_root_for_admitted(path)
    if catalog_root is not None:
        from qlworks.asset_catalog import FactorAssetCatalog

        with FactorAssetCatalog(root=catalog_root) as catalog:
            catalog.ensure_bootstrapped(catalog_root)
            archive = catalog.upsert_admitted_entries(
                entries,
                status=status,
                evidence=evidence,
                reactivate_retired=reactivate_retired,
                run_id=run_id,
            )
            _atomic_write_text(
                p, yaml.safe_dump(archive, allow_unicode=True, sort_keys=False)
            )
            catalog.record_projection("admitted_archive", p)
        print(f"[admitted] 已同步统一资产目录并重建 {p}（共 {len(archive.get('factors') or [])} 条）")
        return str(p)

    data = load_admitted(path)
    data.setdefault("strategy_name", "mining_admitted")
    data.setdefault("strategy_name_cn", "自动挖掘已入池因子存档")
    data.setdefault("description",
                    "已通过深评的挖掘因子权威定义源，只增不删；退役用 status 标记。")
    data.setdefault("note", "由 src/qlworks/mining/bridge.upsert_admitted 维护，请勿手工整批覆盖。")
    data.setdefault("factors", [])

    ev = evidence or {}
    by_fp = {}
    for i, f in enumerate(data["factors"]):
        fp = (f.get("mining_meta") or {}).get("fingerprint")
        if fp:
            by_fp[fp] = i

    added = updated = 0
    for e in entries:
        meta = e.get("mining_meta") or {}
        fp = meta.get("fingerprint")
        if not fp:
            continue
        extra_ev = ev.get(fp) or {}
        if fp in by_fp:
            cur = data["factors"][by_fp[fp]]
            cur.setdefault("mining_meta", {}).update(meta)
            if extra_ev:
                cur["mining_meta"].setdefault("deep_evidence", {}).update(extra_ev)
            if cur.get("status") != "retired" or reactivate_retired:
                cur["status"] = status
            updated += 1
        else:
            item = dict(e)
            item["status"] = status
            if extra_ev:
                item.setdefault("mining_meta", {})["deep_evidence"] = dict(extra_ev)
            data["factors"].append(item)
            by_fp[fp] = len(data["factors"]) - 1
            added += 1

    for factor in data["factors"]:
        if str(factor.get("status") or "").strip().lower() in ("admitted", "admit"):
            if _factor_direction_metadata(factor) is None:
                raise ValueError(
                    "归档 admitted 条目缺少合法预评估方向: "
                    + str(factor.get("name") or "<unknown>")
                )
    _atomic_write_text(p, yaml.safe_dump(data, allow_unicode=True, sort_keys=False))
    print(f"[admitted] 新增 {added} 条，更新 {updated} 条，当前共 {len(data['factors'])} 条 → {p}")
    return str(p)


def write_factor_list(names, family: str = "other",
                      path: Optional[str] = None, extra: Optional[Dict] = None) -> str:
    """写出 factor-list JSON（read_factor_list 兼容格式）。

    入参:
        names: 因子名列表；或 {家族名: [因子名]} 字典（按家族分组写入）
        family: names 为列表时使用的家族键
        extra: 额外元数据
    出参:
        写入的文件路径。
    """
    import json

    if isinstance(names, dict):
        groups = {str(k): list(v) for k, v in names.items()}
    else:
        groups = {family: list(names)}
    p = Path(path) if path else (_project_root() / "factor_data" / "mining" / "pending_factors.json")
    payload = {
        "source": "qlworks.mining",
        "candidates_by_family": groups,
        "meta": extra or {},
    }
    _atomic_write_text(p, json.dumps(payload, ensure_ascii=False, indent=2))
    return str(p)
