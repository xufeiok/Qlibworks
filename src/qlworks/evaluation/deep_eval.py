# -*- coding: utf-8 -*-
"""
deep_eval.py — 单因子深评编排核心（机构"厚核心薄脚本"，2026-10-12 从 run_eval.py 迁移）

深评流水线（对齐 Citadel Alpha Lab 仓库优先 / AQR 完整评测）：
  仓库优先读取（无数据则 ClickHouse 实时计算）→ 股票池过滤 → 标签合并 →
  数据质量（标签可交易性过滤 / volume+change_pct / mkt_cap+industry）→
  FactorEvaluator 完整评测（IC / 分层回测 / 衰减分析 / 稳健性子池 / walk-forward）→ 返回结果。

下游唯一调用方：factor_screen.py（唯一评测入口脚本）的 --deep-eval / --admit 模式。
run_eval.py 已冻结至 scripts/_archive/（2026-10-12 单脚本化）。

与 factor_stats.py 分工：本模块负责"深评编排"（数据准备 + 评测器调用）；
factor_stats.py 负责"统计核心"（IC/ICIR/相关/三关/候选池）。统计口径统一在 factor_stats。
"""
from __future__ import annotations

import hashlib
import logging
import time
from pathlib import Path
from typing import Mapping, Optional

import pandas as pd

logger = logging.getLogger("deep_eval")

# 深评计算失败清单：{"name","expr","error"}。由 evaluate_factor_list 的异常分支收集，
# factor_screen 在每轮深评结束后消费并回写账本 reject，防止计算失败的 to_warehouse 死循环重评。
EVAL_FAILURES: list[dict] = []

_DEEP_CACHE_VERSION = "deep_eval_cache_v2"


def _deep_cache_root() -> Path:
    """返回深评标签/暴露持久化缓存目录。"""
    return Path(__file__).resolve().parents[3] / "factor_data" / "mining" / "cache" / "deep_eval"


def _condition_cache_key(
    *,
    qlib_data_dir: Path,
    pool: str,
    start_time: str,
    end_time: str,
    horizon: int,
    filter_enabled: bool,
    eligibility_enabled: bool = True,
) -> str:
    """构造深评条件缓存键；覆盖股票池、区间、周期、过滤开关与 Qlib 数据版本。"""
    from .factor_stats import qlib_source_signature

    from qlworks.pipeline_config import FILTER_NEW_STOCKS, FILTER_ST

    source_sig = qlib_source_signature(Path(qlib_data_dir), str(pool))
    payload = "|".join([
        _DEEP_CACHE_VERSION,
        str(pool),
        str(start_time)[:10],
        str(end_time)[:10],
        str(int(horizon)),
        "1" if filter_enabled else "0",
        "1" if eligibility_enabled else "0",
        f"{int(FILTER_ST)}:{int(FILTER_NEW_STOCKS)}",
        source_sig,
    ])
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:20]


def _cache_file(kind: str, horizon: int, key: str) -> Path:
    """返回深评标签或暴露缓存文件路径。"""
    prefix = "label" if kind == "label" else "aux"
    return _deep_cache_root() / f"deep_{prefix}_h{int(horizon)}_{key}.parquet"


def _read_cache_frame(
    path: Path,
    log: Optional[logging.Logger] = None,
    expected_index: Optional[pd.Index] = None,
) -> Optional[pd.DataFrame]:
    """读取深评缓存；损坏或索引不匹配时返回 None 并回退重算。"""
    if not path.exists():
        return None
    try:
        frame = pd.read_parquet(path)
        if frame is None or frame.empty:
            return None
        if expected_index is not None and not frame.index.equals(expected_index):
            if log:
                log.warning(f"[缓存] {path.name} 索引与当前标签不一致，丢弃重算")
            return None
        return frame
    except Exception as exc:
        if log:
            log.warning(f"[缓存] {path.name} 读取失败，丢弃重算: {exc}")
        return None


def _write_cache_frame(
    frame: pd.DataFrame,
    path: Path,
    log: Optional[logging.Logger] = None,
) -> None:
    """原子写入深评缓存；写失败不影响本次结果。"""
    try:
        from .factor_store import _atomic_write_parquet

        _atomic_write_parquet(frame, path, compression="zstd")
    except Exception as exc:
        if log:
            log.warning(f"[缓存] {path.name} 写入失败（不影响本次结果）: {exc}")


def build_label_spec(horizon: int) -> tuple[str, str]:
    """按持有期构造标签表达式与标签名。

    入参:
        horizon: 持有交易日数，例如 5 或 20。
    出参:
        (qlib 标签表达式, 标签列名)。
    注意:
        5 日标签直接复用 pipeline_config 的单一事实源，避免字符串漂移；
        其他周期采用同一 T+1 开盘买入口径。
    """
    h = max(int(horizon or 5), 1)
    if h == 5:
        from qlworks.pipeline_config import LABEL_EXPR, LABEL_NAME
        return LABEL_EXPR, LABEL_NAME
    return f"Ref($close, -{h}) / Ref($open, -1) - 1", f"LABEL_{h}D"


def factor_label_horizon(factor: dict) -> int:
    """从因子定义中读取标签周期，缺省为 5 日。

    入参:
        factor: 因子库或挖掘队列条目。
    出参:
        正整数标签周期。
    说明:
        优先读取显式 label_horizon，其次 mining_meta，再其次 parameters，
        兼容旧队列没有该字段的情况。
    """
    for value in (
        factor.get("label_horizon"),
        (factor.get("mining_meta") or {}).get("label_horizon"),
        (factor.get("parameters") or {}).get("label_horizon"),
    ):
        try:
            h = int(value)
        except (TypeError, ValueError):
            continue
        if h > 0:
            return h
    return 5


def build_eval_experiment_identity(
    factor: Mapping[str, object],
    *,
    horizon: int,
    pool: str,
    start_time: str,
    end_time: str,
    identity_manifest: Optional[Mapping[str, object]] = None,
    source_sig: str = "",
    cost_model_version: Optional[str] = None,
):
    """为深评构造统一实验身份。

    入参:
        factor: 因子定义，含 expr 与 mining_meta（可携带原挖掘身份）。
        horizon: 当前深评标签周期。
        pool/start_time/end_time: 股票池与评估窗口。
        identity_manifest: 运行时数据快照清单。
        source_sig: Qlib 数据源签名。
        cost_model_version: 当前深评成本模型版本；省略时沿用原身份或默认模型。
    出参:
        ExperimentIdentity；表达式缺失时返回 None。
    边界:
        searcher/universe_version 承接原搜索来源，engine 固定 factor_screen，
        trial_kind 显式标为 deep_eval，使深评与快速挖掘身份隔离但可追溯。
    异常:
        身份构造参数非法时向上抛出，不生成降级身份。
    注意:
        面板版本、标签版本与窗口全部进入摘要，任一变化都产生新 experiment_id。
    """
    from qlworks.experiment_identity import (
        build_experiment_identity,
        expression_fingerprint,
    )
    from qlworks.evaluation.weekly_ic import WEEKLY_IC_VERSION
    from qlworks.pipeline_config import DEFAULT_COST_MODEL, ELIGIBILITY_VERSION

    f = dict(factor or {})
    mining_meta = dict(f.get("mining_meta") or {})
    prev = dict(
        mining_meta.get("experiment_identity")
        or f.get("experiment_identity")
        or {}
    )
    expr = f.get("expr") or f.get("expression") or ""
    if isinstance(expr, Mapping):
        expr = expr.get("qlib") or ""
    fp = expression_fingerprint(
        str(expr or ""),
        str(mining_meta.get("fingerprint") or f.get("fingerprint") or ""),
    )
    if not fp:
        return None
    manifest = dict(identity_manifest or {})
    h = max(int(horizon or 5), 1)
    panel_version = str(
        f.get("panel_version")
        or mining_meta.get("panel_version")
        or prev.get("panel_version")
        or ""
    )
    label_version = str(
        f.get("label_version")
        or mining_meta.get("label_version")
        or prev.get("label_version")
        or f"LABEL_{h}D"
    )
    universe_version = str(
        f.get("universe_version")
        or mining_meta.get("universe_version")
        or prev.get("universe_version")
        or f"{pool}:pit"
    )
    searcher = str(
        prev.get("searcher")
        or mining_meta.get("searcher")
        or mining_meta.get("engine")
        or f.get("searcher")
        or "manual"
    )
    return build_experiment_identity(
        fp,
        data_snapshot_id=str(manifest.get("data_snapshot_id") or ""),
        qlib_source_sig=str(source_sig or ""),
        panel_version=panel_version,
        label_version=label_version,
        cost_model_version=str(
            cost_model_version
            or prev.get("cost_model_version")
            or DEFAULT_COST_MODEL.version()
        ),
        eligibility_version=str(
            prev.get("eligibility_version") or ELIGIBILITY_VERSION
        ),
        engine="factor_screen",
        window_start=start_time,
        window_end=end_time,
        horizon=h,
        universe_version=universe_version,
        searcher=searcher,
        trial_kind="deep_eval",
        weekly_ic_version=WEEKLY_IC_VERSION,
    )


def meta_val(meta: dict, key: str, default=None):
    """兼容新旧 meta 格式读取（data_range / 顶层 / statistics / end_date）。"""
    dr = meta.get("data_range", {}) if meta else {}
    if key in dr and dr[key]:
        return dr[key]
    if meta and key in meta and meta[key]:
        return meta[key]
    stats = meta.get("statistics", {}) if meta else {}
    if key in stats and stats[key]:
        return stats[key]
    if key == "last_date":
        return dr.get("end_date", default)
    return default


def load_pool_stocks(pool_name: str, instruments_dir: Path,
                     log: Optional[logging.Logger] = None) -> set:
    """从 instruments 目录加载指定股票池代码（已过滤过期条目）。"""
    pool_file = instruments_dir / f"{pool_name}.txt"
    if not pool_file.exists():
        if log:
            log.warning(f"股票池文件不存在: {pool_name}.txt")
        return set()
    stocks = set()
    with open(pool_file, encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if parts:
                stocks.add(parts[0])
    if log:
        log.info(f"[股票池] {pool_name}: {len(stocks)} 只股票")
    return stocks


def read_factor_list(path: str, log: Optional[logging.Logger] = None) -> list:
    """读取因子名单。

    支持三种格式：
      txt —— 每行一个因子名（# / // 注释行跳过）
      csv —— 优先 factor_name 列，否则第一列
      json —— A 模块候选清单（family_candidates_*.json：平铺 candidates_by_family 或 final_names）
    """
    p = Path(path)
    if not p.exists():
        if log:
            log.error(f"因子名单文件不存在: {path}")
        return []
    text = p.read_text(encoding="utf-8", errors="ignore")
    names = []
    if p.suffix.lower() == ".csv":
        import csv
        import io
        rows = list(csv.reader(io.StringIO(text)))
        if rows and rows[0] and "factor_name" in rows[0]:
            idx = rows[0].index("factor_name")
        else:
            idx = 0
        for r in rows[1:]:
            if r and r[idx].strip():
                names.append(r[idx].strip())
    elif p.suffix.lower() == ".json":
        import json as _json
        try:
            data = _json.loads(text)
        except Exception as e:
            if log:
                log.error(f"因子名单 JSON 解析失败: {e}")
            return []
        # A 模块候选清单：candidates_by_family 优先，其次平铺 final_names
        if isinstance(data, dict):
            by_family = data.get("candidates_by_family") or {}
            if isinstance(by_family, dict):
                for fam in sorted(by_family):
                    names.extend(by_family[fam] or [])
            elif isinstance(by_family, list):
                names.extend(by_family)
            flat = data.get("final_names") or []
            if isinstance(flat, list):
                names.extend(flat)
        elif isinstance(data, list):
            names.extend(data)
        # 去重保序
        seen = set()
        names = [n for n in names if not (n in seen or seen.add(n))]
    else:
        for line in text.splitlines():
            line = line.strip()
            if line and not line.startswith(("#", "//")):
                names.append(line)
    return names


def enrich_with_extra_fields(df: pd.DataFrame, start_time, end_time,
                             qlib_data_dir: Path,
                             log: Optional[logging.Logger] = None) -> pd.DataFrame:
    """合并 circ_mv（流通市值）+ sw_l1（申万一级行业）到 df。

    路径 A：Qlib（$circ_mv / $sw_l1 + SW 映射解码）；
    路径 B：ClickHouse 后备（QuantDataAPI）。供场景压力测试与控制变量对冲使用。
    """
    if not isinstance(df.index, pd.MultiIndex):
        if log:
            log.warning("[补充字段] DataFrame 非 MultiIndex，跳过")
        return df

    instruments = df.index.get_level_values("instrument").unique().tolist()
    qlib_mc_ok = False

    # ── 路径 A：Qlib ──
    try:
        import qlib
        from qlib.config import REG_CN
        from qlib.config import C as _QCLIB_CONFIG
        from qlib.data import D
        qlib.init(
            provider_uri=str(qlib_data_dir),
            region=REG_CN,
            joblib_backend="threading",
            mute_warning=True,
        )
        _QCLIB_CONFIG.dataloader_workers = 1

        fields = ["$circ_mv", "$sw_l1"]
        col_names = ["circ_mv", "sw_l1"]
        extra = D.features(instruments, fields, str(start_time)[:10], str(end_time)[:10])
        if not extra.empty:
            if isinstance(extra.columns, pd.MultiIndex):
                extra.columns = [c[0] for c in extra.columns]
            keep = [f for f in fields if f in extra.columns]
            if keep:
                extra = extra[keep].copy()
                if "$sw_l1" in extra.columns:
                    mapping_path = qlib_data_dir / "sw_industry_mapping.json"
                    if mapping_path.exists():
                        try:
                            import json
                            with open(mapping_path, encoding="utf-8") as f:
                                id_map = json.load(f)
                            reverse_map = {v: k for k, v in id_map.get("l1", {}).items()}
                            if reverse_map:
                                mapped = extra["$sw_l1"].map(reverse_map)
                                match_rate = mapped.notna().sum() / max(len(mapped), 1)
                                if match_rate > 0.1:
                                    extra["$sw_l1"] = mapped
                                elif log:
                                    log.info(f"[补充字段] 行业编码映射匹配率仅 {match_rate:.1%}，保留原始数值")
                        except Exception:
                            pass
                if df.index.names != extra.index.names:
                    extra = extra.swaplevel()
                extra = extra.reindex(df.index)
                extra.columns = col_names
                df["circ_mv"] = extra["circ_mv"]
                df["sw_l1"] = extra["sw_l1"]

                n_valid_mc = int(df["circ_mv"].notna().sum())
                n_valid_ind = int(df["sw_l1"].notna().sum())
                mc_ok = n_valid_mc > len(df) * 0.1
                if log:
                    log.info(f"[补充字段] Qlib: circ_mv={n_valid_mc:,}行有效({mc_ok}), sw_l1={n_valid_ind:,}行有效 "
                             f"(共{len(instruments)}只股票)")

                from qlworks.evaluation.sw_mapping import decode_sw_series
                ind_ok = n_valid_ind > len(df) * 0.1
                is_numeric_ind = True
                if ind_ok:
                    decoded = decode_sw_series(df["sw_l1"], level=1)
                    n_mapped = decoded.str.startswith("未知(").sum() if len(decoded) > 0 else len(decoded)
                    mapped_ratio = 1 - n_mapped / max(len(decoded), 1)
                    if mapped_ratio > 0.5:
                        df["sw_l1"] = decoded
                        is_numeric_ind = False
                        if log:
                            log.info(f"[补充字段] SW_L1 解码: {1-n_mapped:,}/{len(decoded)} 行成功 ({mapped_ratio:.1%})")
                    elif log:
                        log.info(f"[补充字段] SW_L1 解码覆盖率不足 ({mapped_ratio:.1%})")

                if is_numeric_ind or not ind_ok:
                    try:
                        alt_extra = D.features(instruments, ["$industry"],
                                               str(start_time)[:10], str(end_time)[:10])
                        if not alt_extra.empty:
                            if isinstance(alt_extra.columns, pd.MultiIndex):
                                alt_extra.columns = [c[0] for c in alt_extra.columns]
                            if df.index.names != alt_extra.index.names:
                                alt_extra = alt_extra.swaplevel()
                            alt_extra = alt_extra.reindex(df.index)
                            df["sw_l1"] = alt_extra.iloc[:, 0]
                            n_valid_ind = int(df["sw_l1"].notna().sum())
                            ind_ok = n_valid_ind > len(df) * 0.1
                            is_numeric_ind = False
                            if log:
                                log.info(f"[补充字段] 回退 $industry: {n_valid_ind:,}行有效")
                    except Exception:
                        pass

                if mc_ok:
                    if log:
                        log.info(f"[补充字段] Qlib circ_mv 有效 ({n_valid_mc:,}行)，直接保留")
                else:
                    if log:
                        log.warning(f"[补充字段] Qlib circ_mv 不足 ({n_valid_mc:,}行)，后续 ClickHouse 补充")

                if mc_ok and ind_ok and not is_numeric_ind:
                    if log:
                        log.info(f"[补充字段] Qlib 全达标: circ_mv={n_valid_mc:,}, sw_l1={n_valid_ind:,} → 直接使用")
                    return df
                qlib_mc_ok = mc_ok
                if log:
                    ind_note = f"sw_l1={'数值编码' if is_numeric_ind else '不足'}({n_valid_ind:,}行)"
                    log.info(f"[补充字段] Qlib circ_mv={'有效' if mc_ok else '不足'}, {ind_note} → 仅对 sw_l1 用 ClickHouse 补充")
    except ImportError:
        if log:
            log.info("[补充字段] Qlib 未安装，切换到 ClickHouse 路径...")
    except Exception as e:
        if log:
            log.warning(f"[补充字段] Qlib 路径失败: {e}，切换到 ClickHouse 路径...")

    # ── 路径 B：ClickHouse 后备（仅补充缺失） ──
    try:
        from qlworks.data import QuantDataAPI
        api = QuantDataAPI()
        ch_sql = f"""SELECT p.ts_code AS instrument, p.trade_date AS datetime,
               CAST(i.circ_mv AS DOUBLE) AS circ_mv,
               sw.l1_name AS sw_l1
        FROM daily_prices p
        LEFT JOIN daily_indicators i ON p.ts_code=i.ts_code AND p.trade_date=i.trade_date
        LEFT JOIN sw_industry_members sw
          ON p.ts_code=sw.ts_code
         AND toDate(sw.in_date) <= toDate(p.trade_date)
         AND (sw.out_date IS NULL
              OR toString(sw.out_date) IN ('', '1970-01-01', '0000-00-00')
              OR toDate(sw.out_date) >= toDate(p.trade_date))
        WHERE p.trade_date>='{start_time}' AND p.trade_date<='{end_time}'
        ORDER BY p.ts_code, p.trade_date, sw.in_date"""
        raw = api.query(ch_sql)
        if raw is not None and not raw.empty:
            raw["datetime"] = pd.to_datetime(raw["datetime"])
            raw = raw.drop_duplicates(subset=["instrument", "datetime"], keep="last")
            raw = raw.set_index(["instrument", "datetime"])
            raw = raw.reindex(df.index)
            ch_has_sw = "sw_l1" in raw.columns and raw["sw_l1"].notna().any()
            if ch_has_sw:
                df["sw_l1"] = raw["sw_l1"]
                if log:
                    log.info(f"[补充字段] ClickHouse: sw_l1覆盖完成 (非空{raw['sw_l1'].notna().sum():,}行)")
            if not qlib_mc_ok and "circ_mv" in raw.columns:
                df["circ_mv"] = raw["circ_mv"]
                if log:
                    log.info(f"[补充字段] ClickHouse: circ_mv覆盖完成 (非空{raw['circ_mv'].notna().sum():,}行)")
            elif qlib_mc_ok and log:
                log.info(f"[补充字段] 保留 Qlib circ_mv，不做 ClickHouse 覆盖")
            if log:
                log.info(f"[补充字段] ClickHouse: circ_mv={int(df['circ_mv'].notna().sum()):,}行有效, "
                         f"sw_l1={int(df['sw_l1'].notna().sum()):,}行有效 (共{len(instruments)}只股票)")
    except Exception as e:
        if log:
            log.warning(f"[补充字段] ClickHouse 加载失败: {e}")

    return df


def _load_aux_frame(index: pd.Index, start_time, end_time,
                    qlib_data_dir: Path,
                    log: Optional[logging.Logger] = None) -> pd.DataFrame:
    """按完整标签索引一次性加载深评辅助字段。

    入参:
        index: 目标 (instrument, datetime) MultiIndex。
        start_time/end_time: 评估区间。
        qlib_data_dir: Qlib 数据目录。
    出参:
        含 circ_mv、sw_l1、volume、amount、change_pct、entry_gap 的 DataFrame
        （按需尽力加载）。
    说明:
        同一 horizon 的所有因子共享同一份标签索引，因此只加载一次，避免
        N 个因子重复拉取 Qlib / ClickHouse 暴露字段。
    """
    base = pd.DataFrame(index=index)
    base = enrich_with_extra_fields(base, start_time, end_time, qlib_data_dir, log)
    try:
        import qlib as _q
        from qlib.config import REG_CN as _REG_CN
        from qlib.config import C as _QCLIB_CONFIG
        from qlib.data import D as _D

        _q.init(
            provider_uri=str(qlib_data_dir),
            region=_REG_CN,
            joblib_backend="threading",
            mute_warning=True,
        )
        _QCLIB_CONFIG.dataloader_workers = 1
        instruments = index.get_level_values("instrument").unique().tolist()
        extra = _D.features(
            instruments,
            [
                "$volume",
                "$amount",
                "$close / Ref($close, 1) - 1",
                "Ref($open, -1) / $close - 1",
            ],
            str(start_time)[:10],
            str(end_time)[:10],
        )
        if extra is not None and not extra.empty:
            if isinstance(extra.columns, pd.MultiIndex):
                extra.columns = extra.columns.droplevel(1)
            extra = extra.rename(columns={
                "$volume": "volume",
                "$amount": "amount",
                "$close / Ref($close, 1) - 1": "change_pct",
                "Ref($open, -1) / $close - 1": "entry_gap",
            })
            if extra.index.names != base.index.names:
                extra = extra.swaplevel()
            extra = extra.reindex(base.index)
            for col in (
                "volume", "amount", "change_pct", "entry_gap",
            ):
                if col in extra.columns:
                    base[col] = extra[col]
    except Exception as exc:
        if log:
            log.warning(f"[数据质量] 执行/质量辅助字段批量加载失败: {exc}")
    return base


def load_portfolio_context(
    index: pd.Index,
    start_time,
    end_time,
    qlib_data_dir: Path,
    log: Optional[logging.Logger] = None,
) -> Optional[pd.DataFrame]:
    """加载可实施组合净边际评估所需市场上下文。

    入参:
        index: 准入原始标签索引，须为 (instrument, datetime) MultiIndex。
        start_time/end_time: 与准入窗口一致的起止日期。
        qlib_data_dir: Qlib 数据目录，供辅助字段和共享资格掩码读取。
        log: 可选日志器。
    出参:
        含 industry/volume/change_pct/amount/entry_gap 的面板；辅助数据全缺失
        时返回 None。
    边界:
        本函数只加载市场字段，不判断资格；最终 ST、IPO、退市、停牌及涨跌停
        约束由共享 build_ashare_mask 在组合模拟器中统一执行。
    异常:
        辅助字段加载异常由 _load_aux_frame 内部记录并返回空列，由净边际门
        fail-closed 处理，不在本函数伪造默认状态。
    注意:
        amount 缺失时保留 NaN；普通净边际门不依赖资金参与率，提供 aum 与
        max_participation 时才要求 amount 覆盖有效。entry_gap 是信号日 T 对齐的
        T+1 开盘跳空，供共享掩码判断开盘涨跌停；不加载 T+1 收盘高低点等未来字段。
    """
    aux = _load_aux_frame(index, start_time, end_time, qlib_data_dir, log)
    if aux is None or aux.empty:
        return None
    context = pd.DataFrame(index=index)
    if "sw_l1" in aux.columns:
        context["industry"] = (
            aux["sw_l1"].reindex(index).fillna("Unknown").astype(str)
        )
    else:
        context["industry"] = "Unknown"
    for col in ("volume", "change_pct", "amount", "entry_gap"):
        if col in aux.columns:
            context[col] = pd.to_numeric(
                aux[col].reindex(index), errors="coerce"
            ).astype(float)
        else:
            context[col] = float("nan")
    return context


def summarize_timings(results: list) -> dict:
    """汇总单个因子的阶段耗时，供"每条 5-10 分钟"这类口径用实测数字替代估算。

    入参:
        results: evaluate_factor_list 的返回列表；每条可含 timings 字典
            {load, eval, other, total}（秒）。
    出参:
        {"n": 成功条数, "total_s": 合计, "avg_total_s": 均值,
         "p50_total_s": 中位, "avg": {load, eval, other},
         "slowest": [(name, total), ...] 至多 3 条}
    边界:
        缺 timings 的条目（历史结果或异常路径）不计入 n，不影响其余统计。
    异常:
        无；空列表返回 n=0 与零值。
    """
    rows = [r for r in results if isinstance(r.get("timings"), dict)]
    if not rows:
        return {"n": 0, "total_s": 0.0, "avg_total_s": 0.0, "p50_total_s": 0.0,
                "avg": {"load": 0.0, "eval": 0.0, "other": 0.0}, "slowest": []}
    totals = sorted(float(r["timings"].get("total") or 0.0) for r in rows)
    n = len(totals)
    keys = ("load", "eval", "other")
    return {
        "n": n,
        "total_s": round(sum(totals), 1),
        "avg_total_s": round(sum(totals) / n, 1),
        "p50_total_s": round(totals[n // 2], 1),
        "avg": {k: round(sum(float(r["timings"].get(k) or 0.0) for r in rows) / n, 1)
                for k in keys},
        "slowest": sorted(
            ((r.get("name"), round(float(r["timings"].get("total") or 0.0), 1)) for r in rows),
            key=lambda x: x[1], reverse=True,
        )[:3],
    }


def evaluate_factor_list(
    factors: list[dict],
    *,
    start_time: str,
    end_time: str,
    pool: str = "main_board",
    recompute: bool = False,
    walk_forward: bool = False,
    report_extras: bool = True,
    apply_eligibility_filter: bool = True,
    qlib_data_dir: Path,
    instruments_dir: Path,
    log: Optional[logging.Logger] = None,
) -> list[dict]:
    """对因子列表执行完整深评（仓库优先 → 数据质量 → FactorEvaluator 评测）。

    Args:
        factors: [{"name","expr","duckdb_expr","category",...}]
        start_time/end_time: 评测区间
        pool: 股票池（默认 main_board，与训练端对齐）
        recompute: 强制从 ClickHouse 重算（否则仓库优先）
        walk_forward: 启用 Walk-Forward 滚动外推验证
        report_extras: 是否计算报告专用的稳健性/持有期/统计检验附加项；
            准入模式可关闭，不改变 IC/ICIR/评分和准入结果
        qlib_data_dir: qlib 数据目录
        instruments_dir: instruments 目录

    Returns:
        [{"name","result","tier","ic_mean","icir_nw","report_dir"}]（按输入顺序，跳过无数据的）
    """
    log = log or logger
    from qlworks.evaluation import FactorStore, DEFAULT_CONFIG
    from dataclasses import replace
    from qlworks.evaluation.runner import FactorEvaluator
    from qlworks.config import QLIB_DATA_DIR
    from qlworks.pipeline_config import (
        FILTER_LIMIT_UPDOWN,
        FILTER_NEW_STOCKS,
        FILTER_ST,
        filter_df_by_instrument_periods,
    )
    from qlworks.runtime_manifest import collect_runtime_manifest
    from .factor_stats import attach_weekly_ic_stats
    from .factor_stats import qlib_source_signature

    if qlib_data_dir is None:
        qlib_data_dir = QLIB_DATA_DIR
    if instruments_dir is None:
        instruments_dir = qlib_data_dir / "instruments"

    store = FactorStore()
    base_config = replace(
        DEFAULT_CONFIG,
        instruments=pool,
        start_time=start_time,
        end_time=end_time,
    )
    evaluators: dict[int, FactorEvaluator] = {}
    label_cache: dict[int, Optional[pd.DataFrame]] = {}
    aux_cache: dict[int, Optional[pd.DataFrame]] = {}
    results = []
    pool_stocks = load_pool_stocks(pool, instruments_dir, log)
    identity_manifest = collect_runtime_manifest(data_cutoff=end_time)
    source_sig = qlib_source_signature(Path(qlib_data_dir), str(pool))

    for i, f in enumerate(factors, 1):
        name = f["name"]
        expr = f["expr"]
        # 表达式文本透传给报告，用于展示"本因子用了哪些算子、每个怎么算"
        factor_expr = str(expr) if not isinstance(expr, Mapping) else str(expr.get("qlib") or "")
        horizon = factor_label_horizon(f)
        label_expr, label_name = build_label_spec(horizon)
        if horizon not in evaluators:
            config_h = replace(
                DEFAULT_CONFIG,
                instruments=pool,
                start_time=start_time,
                end_time=end_time,
                label_expr=label_expr,
                label_name=label_name,
                label_horizon=horizon,
                wf_purge_days=max(
                    int(getattr(DEFAULT_CONFIG, "wf_purge_days", 5) or 0),
                    int(horizon),
                ),
            )
            evaluators[horizon] = FactorEvaluator(config_h)
        evaluator = evaluators[horizon]
        config = evaluator.config
        log.info(f"\n[{i}/{len(factors)}] {name}")
        # 阶段计时：加载（仓库/scratch 取数 + 池过滤 + 标签/暴露合并）与评测（IC/分层/稳健性）分开记，
        # 这样"每条深评 5-10 分钟"的冷启动开销能落到具体阶段，而不是靠估算。
        t_factor_start = time.perf_counter()

        try:
            # [Citadel Alpha Lab] 正式仓库优先；缺失或未批准保留时只在 scratch 计算。
            warehouse_meta = store.get_warehouse_meta(name)
            wh_start = meta_val(warehouse_meta, "first_date", "") if warehouse_meta else ""
            wh_end = meta_val(warehouse_meta, "last_date", "") if warehouse_meta else ""
            official_available = (
                not recompute
                and store.has_warehouse_data(name, start_time, end_time)
            )
            duckdb_expr = f.get("duckdb_expr", "")
            if official_available:
                total_rows_val = (
                    meta_val(warehouse_meta, "total_records", 0)
                    or meta_val(warehouse_meta, "total_rows", 0)
                )
                log.info(f"{name} 从正式仓库读取 ({wh_start} ~ {wh_end}, {total_rows_val:,} 行)")
                df = store.load_from_warehouse(name, start_time, end_time)
                storage_source = "warehouse"
            else:
                reason = (
                    "强制重算" if recompute
                    else "正式仓库缺失、未保留数据或日期覆盖不足"
                )
                log.info(f"{name} {reason}，写入深评临时区 scratch 计算...")
                store.compute_to_scratch(
                    name, expr, start_time, end_time,
                    duckdb_expr=duckdb_expr,
                    semantic_meta=f,
                    force=bool(recompute),
                )
                df = store.load_from_scratch(name, start_time, end_time)
                storage_source = "scratch"
            if df is None or df.empty:
                log.warning(f"{name} 无数据，跳过")
                continue
            df = df.rename(columns={"value": name})

            # 股票池过滤
            if pool_stocks:
                n_before = len(df)
                df = df[df.index.get_level_values("instrument").isin(pool_stocks)]
                df = filter_df_by_instrument_periods(
                    df, instruments=pool,
                    start_time=start_time, end_time=end_time,
                )
                log.info(f"[股票池] {pool} 过滤: {n_before:,} → {len(df):,} 行 "
                         f"({df.index.get_level_values('instrument').nunique()} 只)")
                if df.empty:
                    log.warning(f"{name}: 股票池 {pool} 过滤后无数据，跳过")
                    continue

            # 标签合并
            label_col = evaluator.config.label_name
            if horizon not in label_cache:
                cond_key = _condition_cache_key(
                    qlib_data_dir=qlib_data_dir,
                    pool=pool,
                    start_time=start_time,
                    end_time=end_time,
                    horizon=horizon,
                    filter_enabled=bool(FILTER_LIMIT_UPDOWN),
                    eligibility_enabled=bool(apply_eligibility_filter),
                )
                label_path = _cache_file("label", horizon, cond_key)
                df_label = _read_cache_frame(label_path, log=log)
                if df_label is not None and label_col not in df_label.columns:
                    df_label = None
                if df_label is None:
                    df_label = evaluator._load_labels(start_time, end_time)
                    if df_label is not None and FILTER_LIMIT_UPDOWN:
                        from qlworks.factors.filter_utils import filter_untradeable_labels

                        if label_col in df_label.columns:
                            inst_list = (
                                df_label.index.get_level_values("instrument").unique().tolist()
                            )
                            try:
                                label_clean = filter_untradeable_labels(
                                    df_label[[label_col]].copy(),
                                    inst_list,
                                    str(start_time)[:10],
                                    str(end_time)[:10],
                                    horizon=horizon,
                                    filter_st=FILTER_ST,
                                    data_dir=Path(qlib_data_dir),
                                )
                                if label_clean is None or label_clean.empty:
                                    raise RuntimeError("过滤结果为空")
                                df_label = label_clean
                            except Exception as exc:
                                raise RuntimeError(
                                    f"标签可交易性过滤失败（horizon={horizon}）: {exc}"
                                ) from exc
                    if df_label is not None and label_col in df_label.columns:
                        _write_cache_frame(df_label[[label_col]], label_path, log=log)
                else:
                    log.info(f"[缓存] 深评标签命中 horizon={horizon}: {label_path.name}")
                label_cache[horizon] = df_label
                if df_label is not None and not df_label.empty:
                    aux_path = _cache_file("aux", horizon, cond_key)
                    aux = _read_cache_frame(
                        aux_path, log=log, expected_index=df_label.index
                    )
                    if aux is None:
                        aux = _load_aux_frame(
                            df_label.index, start_time, end_time, qlib_data_dir, log
                        )
                        if aux is not None and not aux.empty:
                            _write_cache_frame(aux, aux_path, log=log)
                    else:
                        log.info(f"[缓存] 深评暴露命中 horizon={horizon}: {aux_path.name}")
                    aux_cache[horizon] = aux
                else:
                    aux_cache[horizon] = None
            df_label = label_cache[horizon]
            if df_label is not None:
                if apply_eligibility_filter and label_col in df_label.columns:
                    from qlworks.factors.filter_utils import (
                        build_tradeable_mask,
                        mask_label_frame_by_tradeable_mask,
                    )

                    inst_list = (
                        df_label.index.get_level_values("instrument").unique().tolist()
                    )
                    trade_mask = build_tradeable_mask(
                        inst_list,
                        df_label.index.get_level_values("datetime").unique(),
                        filter_new_stocks=FILTER_NEW_STOCKS,
                        filter_st=FILTER_ST,
                        data_dir=Path(qlib_data_dir),
                    )
                    df_label = mask_label_frame_by_tradeable_mask(
                        df_label[[label_col]], trade_mask, label_col
                    )
                    label_cache[horizon] = df_label
                df = df.join(df_label, how="inner")

            # 复用同 horizon 的辅助字段，避免每个因子重复拉取暴露与交易性数据。
            aux = aux_cache.get(horizon)
            if aux is not None:
                aux_view = aux.reindex(df.index)
                for col in ("circ_mv", "sw_l1", "volume", "change_pct"):
                    if col in aux_view.columns:
                        df[col] = aux_view[col]
            else:
                df = enrich_with_extra_fields(df, start_time, end_time, qlib_data_dir, log)

            # [AQR] 完整评测流水线
            t_load_end = time.perf_counter()
            if walk_forward:
                result = evaluator.walk_forward_evaluate(
                    name, df.reset_index(),
                    config_override={"category": f.get("category", "satellite")},
                    report_extras=report_extras,
                    factor_expr=factor_expr,
                )
            else:
                result = evaluator.evaluate(
                    name, df.reset_index(),
                    category=f.get("category", "satellite"),
                    report_extras=report_extras,
                    factor_expr=factor_expr,
                )
            t_eval_end = time.perf_counter()
            if isinstance(result, dict):
                result["ic_stats"] = attach_weekly_ic_stats(
                    result.get("ic_stats") or {}
                )
            mining_meta = f.get("mining_meta") or {}
            experiment_id = ""
            experiment_identity: dict = {}
            identity_obj = build_eval_experiment_identity(
                f,
                horizon=horizon,
                pool=pool,
                start_time=start_time,
                end_time=end_time,
                identity_manifest=identity_manifest,
                source_sig=source_sig,
                cost_model_version=config.transaction_cost_model().version(),
            )
            if identity_obj is not None:
                experiment_id = identity_obj.experiment_id
                experiment_identity = identity_obj.to_dict()
                result["experiment_id"] = experiment_id
                result["experiment_identity"] = experiment_identity
            q = result["qual_result"]
            try:
                meta_patch = {"evaluation_tier": q.get("tier", "")}
                if storage_source == "scratch":
                    store.inject_scratch_meta(name, meta_patch)
                else:
                    store.inject_warehouse_meta(name, meta_patch)
            except Exception as exc:
                log.warning(f"[仓库元数据] {name} 深评等级回写失败: {exc}")
            icon = {"core": "[OK]", "satellite": "[~]", "archive": "[ ]"}.get(q["tier"], "[ ]")
            cur_meta = (
                store.get_scratch_meta(name) if storage_source == "scratch"
                else store.get_warehouse_meta(name)
            ) or {}
            total_str = meta_val(cur_meta, "total_records", 0) or meta_val(cur_meta, "total_rows", 0)
            if total_str:
                total_str = f"{total_str:,}"
            last_dt = meta_val(cur_meta, "last_date", "?")
            last_rows = f"({total_str}行, 至{last_dt})" if not recompute else ""
            print(f"  {icon} 等级={q['tier']:10s} IC={result['ic_stats']['ic_mean']:.4f} "
                  f"ICIR={result['ic_stats']['icir']:.2f} 评分={q['composite_score']:.1f} {last_rows}")
            # 深评结论进事件流水（只增不改）：谁评的、什么档位、IC/ICIR/评分、证据报告在哪
            try:
                from qlworks.mining import stage_events as _SE

                _tier = str(q.get("tier") or "")
                _SE.record_event(
                    name,
                    "deep_eval",
                    "pass" if _tier in ("core", "satellite") else "fail",
                    reason_code=f"tier_{_tier}" if _tier not in ("core", "satellite") else "",
                    reason_text=(
                        f"评测档位={_tier}"
                        + ("（非 core/satellite，不入候选池）" if _tier not in ("core", "satellite") else "")
                    ),
                    metrics={
                        "tier": _tier,
                        "ic_mean": result["ic_stats"].get("ic_mean"),
                        "icir_nw": result["ic_stats"].get("icir_nw") or result["ic_stats"].get("icir"),
                        "composite_score": q.get("composite_score"),
                        "storage_source": storage_source,
                    },
                    thresholds={"horizon": result.get("horizon")},
                    engine="factor_screen.py --deep-eval",
                    run_id=str(result.get("experiment_id") or ""),
                )
            except Exception as _exc:  # noqa: BLE001 旁路审计不得打断评测
                log.warning(f"[阶段事件] {name} 深评结论落库失败: {_exc}")
            _t_total = time.perf_counter() - t_factor_start
            _t_load = t_load_end - t_factor_start
            _t_eval = t_eval_end - t_load_end
            _t_other = _t_total - _t_load - _t_eval
            timings = {
                "load": round(_t_load, 2), "eval": round(_t_eval, 2),
                "other": round(max(_t_other, 0.0), 2), "total": round(_t_total, 2),
            }
            print(f"    耗时 {_t_total:.1f}s（加载 {_t_load:.1f}s / 评测 {_t_eval:.1f}s / "
                  f"记账等 {_t_other:.1f}s）")

            results.append({
                "name": name,
                "result": result,
                "tier": q["tier"],
                "ic_mean": result["ic_stats"].get("ic_mean"),
                "icir_nw": result["ic_stats"].get("icir_nw") or result["ic_stats"].get("icir"),
                "factor_info": f,
                "label_horizon": horizon,
                "storage_source": storage_source,
                "experiment_id": experiment_id,
                "experiment_identity": experiment_identity,
                "timings": timings,
            })
        except Exception as e:
            print(f"  [X] {name} 失败: {e}")
            import traceback
            traceback.print_exc()
            # 记录失败供 factor_screen 回写账本 reject（expr 取不到时留空）：
            # 否则计算失败的 to_warehouse 永远留在队列里被反复重评。
            EVAL_FAILURES.append({"name": name, "expr": "", "error": str(e)})

    _ts = summarize_timings(results)
    if _ts["n"]:
        log.info(
            f"[耗时] {_ts['n']} 条合计 {_ts['total_s']}s，均值 {_ts['avg_total_s']}s / "
            f"中位 {_ts['p50_total_s']}s；其中加载 {_ts['avg']['load']}s、"
            f"评测 {_ts['avg']['eval']}s（均值）。最慢: {_ts['slowest']}"
        )
        print(f"[耗时] {_ts['n']} 条均值 {_ts['avg_total_s']}s（加载 {_ts['avg']['load']}s / "
              f"评测 {_ts['avg']['eval']}s），中位 {_ts['p50_total_s']}s")
    print(f"\n完成! 报告: {base_config.report_dir}")
    return results
