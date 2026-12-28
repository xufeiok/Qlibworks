"""
因子数据存储层 — 统一数据仓库 + 增量追加

架构：
  factor_data/warehouse/{因子名}/
    ├── data.parquet          ← 单文件存储，涵盖全部年份
    └── meta.json             ← 最后计算日期、行数等元信息

  factor_data/qualified_factors/{tier}/{年份}/{因子名}.parquet
    ← 软链/引用，由评测结果驱动，不存实际数据

使用方式：
  # 首次批量计算
  store.compute_to_warehouse("KDJ_K", expr, "2018-01-01", "2025-12-31")

  # 每周增量追加
  store.append_to_warehouse("KDJ_K", expr, "2026-01-01")

  # 评测时读取
  df = store.load_from_warehouse("KDJ_K", "2020-01-01", "2025-12-31")
"""

import hashlib
import json
import logging
import os
import re
import shutil
import sqlite3
import tempfile
import time
from pathlib import Path
from typing import Optional, List, Dict, Tuple, Set
import numpy as np
import pandas as pd

from qlworks.pipeline_config import (
    INSTRUMENTS,
    resolve_instrument_codes,
    filter_df_by_instrument_periods,
)

logger = logging.getLogger(__name__)

_CHUNK_YEARS = 1
_WARMUP_YEARS = 1  # 滚动因子预热年数：计算区间前置一年数据，保证跨年滚动窗口可续接
_WAREHOUSE_DATA_FILE = "data.parquet"  # 单文件仓库的数据文件名
WAREHOUSE_META_SCHEMA_VERSION = "1.0"
_WAREHOUSE_SEMANTIC_KEYS = (
    "version", "category", "sub_category", "expression",
    "function_description", "theory_background", "applicable_conditions",
    "reference", "lifecycle_stage", "meaning", "usage_scenario",
    "strategy_hint", "fingerprint", "family", "label_horizon",
    "source", "verdict", "evaluation_tier", "mining_meta",
    "storage_state", "data_retained", "expires_at", "scratch_created_at",
    "data_removed_at", "data_removed_reason", "archived_data_bytes",
)
_F32_SAFE = 3.0e38  # float32 安全上限（留 10% 余量）
_F32_SENTINEL = 3.6893488147419103e19  # Qlib/旧链路出现过的异常哨兵值
# 基准指数：供 GTJA191 Alpha149/181/182 等「相对基准」类因子使用（来自 index_daily 表）
BENCHMARK_INDEX = "000300.SH"


def _scratch_instrument_signature(instruments: Optional[List[str]]) -> str:
    """生成股票池签名，用于阻止不同股票池复用同一 scratch 数据。

    入参:
        instruments: 股票代码列表；None 表示不限定股票池。
    出参:
        股票池 SHA1 前 16 位；None 返回空字符串。
    边界:
        股票代码忽略大小写、顺序和重复项。
    """
    if instruments is None:
        return ""
    codes = sorted({
        str(code).strip().lower()
        for code in instruments
        if str(code).strip()
    })
    if not codes:
        return ""
    return hashlib.sha1("\n".join(codes).encode("utf-8")).hexdigest()[:16]


def _atomic_write_json(path: Path, payload: dict) -> None:
    """原子写入 JSON，避免仓库元数据写入中断留下截断文件。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(
        prefix=path.name, suffix=".tmp", dir=str(path.parent)
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False, indent=2)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _atomic_write_parquet(df: pd.DataFrame, path: Path, compression: str = "zstd") -> None:
    """原子写入 Parquet，避免仓库/缓存文件只写一半。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(
        prefix=path.stem, suffix=path.suffix or ".parquet", dir=str(path.parent)
    )
    os.close(fd)
    try:
        df.to_parquet(tmp, compression=compression)
        os.replace(tmp, path)
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def read_warehouse_parquet(
    path: Path,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    columns: Optional[List[str]] = None,
) -> pd.DataFrame:
    """读取 warehouse Parquet，优先把日期过滤和列裁剪下推到 Arrow。

    入参:
        path: 单因子 data.parquet 路径。
        start_date / end_date: 可选闭区间日期范围。
        columns: 可选数据列；索引列由 Pandas 元数据自动补齐。
    出参:
        DataFrame；索引保持原样，范围过滤后可能为空。
    边界:
        后端不支持 filters 时回退到整列读取后在 Pandas 侧过滤；读取失败由调用方处理。
    """
    filters = []
    if start_date:
        filters.append(("datetime", ">=", pd.Timestamp(start_date)))
    if end_date:
        filters.append(("datetime", "<=", pd.Timestamp(end_date)))
    kwargs = {}
    if columns is not None:
        kwargs["columns"] = list(columns)
    if filters:
        kwargs["filters"] = filters
    try:
        return pd.read_parquet(path, **kwargs)
    except (TypeError, ValueError):
        # 旧 Parquet 后端或不支持索引列过滤时保持正确性，退化到浅过滤。
        fallback_kwargs = {}
        if columns is not None:
            fallback_kwargs["columns"] = list(columns)
        df = pd.read_parquet(path, **fallback_kwargs)
        if isinstance(df.index, pd.MultiIndex) and "datetime" in df.index.names:
            dt = df.index.get_level_values("datetime")
            if start_date:
                df = df[dt >= pd.Timestamp(start_date)]
                dt = df.index.get_level_values("datetime")
            if end_date:
                df = df[dt <= pd.Timestamp(end_date)]
        return df


def _sanitize_values(df: pd.DataFrame, col: str = "value") -> pd.DataFrame:
    """
    因子值消毒：处理 Inf/NaN/float32 溢出。
    
    在 astype('float32') 之前调用，确保：
    1. inf/-inf → NaN
    2. 旧链路异常哨兵值 → NaN
    3. 超过 ±3e38 的极端值 → NaN
    4. 所有值可安全转换为 float32
    """
    df[col] = df[col].replace([np.inf, -np.inf], np.nan)
    sentinel_mask = np.isclose(
        df[col].abs(),
        _F32_SENTINEL,
        rtol=1e-7,
        atol=0.0,
        equal_nan=False,
    )
    df.loc[sentinel_mask, col] = np.nan
    df.loc[df[col].abs() >= _F32_SAFE, col] = np.nan
    return df

# daily_indicators 表的日频字段（与 OHLCV 同频，直接 JOIN 可用）
DAILY_INDICATOR_FIELDS = {
    'pe', 'pe_ttm', 'pb', 'ps', 'ps_ttm',
    'total_mv', 'circ_mv', 'dv_ttm',
    'turnover_rate',
}

# financial_indicators 表的季频字段（稀疏，需向前填充到日频）
# 以下字段经 DESCRIBE financial_indicators 验证，逐个确认存在
FINANCIAL_FIELDS = {
    'roe', 'roa', 'grossprofit_margin', 'netprofit_margin',
    'debt_to_assets', 'current_ratio', 'eps', 'ocfps',
    'netprofit_yoy', 'dt_netprofit_yoy', 'basic_eps_yoy',
    'tr_yoy',
    'ar_turn',
}  # 仅保留 ClickHouse financial_indicators 实际存在的字段；inv_turn 表内不存在，由 Tushare 专用脚本补齐

# cashflow_statement + income_statement 补充字段（用于 ocf_to_netprofit 等复合因子）
# 这些字段通过 LEFT JOIN 从其他表获取
EXTRA_FINANCIAL_TABLES = {
    'n_cashflow_act': ('cashflow_statement', 'n_cashflow_act', 'ann_date'),
    'n_income_attr_p': ('income_statement', 'n_income_attr_p', 'ann_date'),
    'stk_holdernumber': ('stk_holdernumber', 'holder_num', 'ann_date'),
    # ClickHouse pledge_stat 实际字段为 ts_code/end_date/pledge_ratio，无 ann_date。
    'pledge_ratio': ('pledge_stat', 'pledge_ratio', 'end_date'),
}

# 综合所有字段来源，用于判断因子类型
ALL_KNOWN_FIELDS = DAILY_INDICATOR_FIELDS | FINANCIAL_FIELDS | set(EXTRA_FINANCIAL_TABLES.keys())
_DAILY_PRICE_FIELDS = {
    "open", "high", "low", "close", "volume", "vol", "amount",
    "vwap", "pre_close", "change_pct",
} | DAILY_INDICATOR_FIELDS
_FINANCIAL_ALL_FIELDS = FINANCIAL_FIELDS | set(EXTRA_FINANCIAL_TABLES.keys())


def _has_mixed_daily_financial_fields(expr: Optional[str]) -> bool:
    """判断表达式是否同时引用日频量价/估值字段与季频财务字段。

    入参:
        expr: Qlib 或已经初步转换的 DuckDB 表达式。
    出参:
        同时含两类字段时返回 True。
    说明:
        当前财务 DuckDB 路径只注册财务表，普通 DuckDB 路径只注册日频表；
        混合表达式没有统一 SQL 视图，应在进入 DuckDB 前回退 Qlib。
    """
    if not expr:
        return False
    tokens = set(re.findall(r"\$?([A-Za-z_][A-Za-z0-9_]*)", str(expr)))
    return bool(tokens & _FINANCIAL_ALL_FIELDS) and bool(tokens & _DAILY_PRICE_FIELDS)


# _qlib_to_duckdb 翻译产物允许出现的 SQL 函数；其余函数名视为未翻译，回退 Qlib。
_SQL_TRANSLATED_FUNCS = {
    "LAG", "LEAD", "AVG", "STDDEV", "MIN", "MAX", "SUM",
    "ABS", "SIGN", "LN", "NULLIF", "OVER",
}
# Qlib 表达式中会翻译成 SQL 窗口函数的滚动/滞后算子。
_QLIB_WINDOW_OP_RE = re.compile(
    r"\b(?:Ref|Mean|Std|Min|Max|Sum|Delta|Ts_Max)\s*\(", re.IGNORECASE
)
# 窗口聚合函数名（用于检查滚动算子是否残留为非法 SQL）。
_SQL_WINDOW_FUNC_RE = re.compile(
    r"\b(?:LAG|LEAD|AVG|STDDEV|MIN|MAX|SUM)\s*\(", re.IGNORECASE
)


def _theory_draft_from_expr(expr: str, engine: str) -> str:
    """由表达式生成自动挖掘候选的经济含义初稿（warehouse meta 用）。

    入参:
        expr: Qlib 表达式文本；engine: 挖掘引擎名，用于溯源标注。
    出参:
        中文描述（数据面/加工链/信号读数 + 溯源）；表达式空或不可解析时退回纯溯源句。
    边界:
        只做结构翻译，不判断优劣、不给收益预期；不抛异常
        （资产元数据写入不能被文案生成拖垮）。
    """
    text = (expr or "").strip()
    body = ""
    if text:
        try:
            from qlworks.mining import theory as T

            body = T.describe_theory_expr(text)
        except Exception:
            body = ""
    if not body:
        body = f"表达式结构未识别：{text}" if text else "表达式缺失"
    return f"{body}（自动挖掘候选：{engine} 生成，机器初稿；转正前需人工复核经济含义）"


def _is_financial_expression(expr: Optional[str]) -> bool:
    """判断表达式是否引用季频财务字段。

    入参:
        expr: Qlib 或 DuckDB 表达式。
    出参:
        引用任一财务字段返回 True。
    """
    if not expr:
        return False
    tokens = set(re.findall(r"\$?([A-Za-z_][A-Za-z0-9_]*)", str(expr)))
    return bool(tokens & _FINANCIAL_ALL_FIELDS)


def _has_window_sql(expr: Optional[str]) -> bool:
    """判断 DuckDB 表达式是否包含窗口函数（OVER 子句）。"""
    return bool(re.search(r"\bOVER\s*\(", str(expr or ""), re.IGNORECASE))


def _has_qlib_window_op(expr: Optional[str]) -> bool:
    """判断 Qlib 表达式是否含滚动/滞后算子（会翻译成窗口函数）。"""
    return bool(_QLIB_WINDOW_OP_RE.search(str(expr or "")))


def _paren_pairs(sql: str) -> Optional[dict]:
    """建立 SQL 括号配对表。

    入参:
        sql: SQL 文本。
    出参:
        {'open_to_close': {开括号下标: 闭括号下标}, 'close_to_open': {...}}；
        括号不配平返回 None（调用方应避免误判手写复杂表达式）。
    """
    open_to_close: dict = {}
    stack: List[int] = []
    for idx, ch in enumerate(sql):
        if ch == "(":
            stack.append(idx)
        elif ch == ")":
            if not stack:
                return None
            open_to_close[stack.pop()] = idx
    if stack:
        return None
    return {
        "open_to_close": open_to_close,
        "close_to_open": {v: k for k, v in open_to_close.items()},
    }


def _has_nested_window_sql(sql: Optional[str]) -> bool:
    """判断 SQL 是否出现窗口函数嵌套（SQL 引擎不允许）。

    入参:
        sql: 翻译产物或显式 duckdb_expr。
    出参:
        OVER 定义内或所属函数参数内含另一个 OVER 时返回 True。
    注意:
        括号不配平的手写 CTE 表达式按合法处理，避免误伤。
    """
    s = str(sql or "")
    if not s or not _has_window_sql(s):
        return False
    pairs = _paren_pairs(s)
    if pairs is None:
        return False
    open_to_close = pairs["open_to_close"]
    close_to_open = pairs["close_to_open"]
    over_re = re.compile(r"\bOVER\s*\(", re.IGNORECASE)
    for m in over_re.finditer(s):
        paren = m.end() - 1
        end = open_to_close.get(paren)
        if end is None:
            continue
        # 1) OVER 窗口定义内部再出现 OVER
        if over_re.search(s[paren:end]):
            return True
        # 2) 该窗口函数自身参数内含另一个 OVER
        j = m.start() - 1
        while j >= 0 and s[j].isspace():
            j -= 1
        if j >= 0 and s[j] == ")":
            arg_open = close_to_open.get(j)
            if arg_open is not None and over_re.search(s[arg_open + 1:j]):
                return True
    return False


def _has_untranslated_sql_func(sql: Optional[str]) -> bool:
    """判断翻译产物是否残留未支持的函数调用。

    入参:
        sql: _qlib_to_duckdb 的翻译产物。
    出参:
        存在不在白名单内的函数名（如残留 Min(/Sum(/Quantile(）返回 True。
    """
    for name in re.findall(r"\b([A-Za-z_]\w*)\s*\(", str(sql or "")):
        if name.upper() not in _SQL_TRANSLATED_FUNCS:
            return True
    return False


def _has_window_func_without_over(sql: Optional[str]) -> bool:
    """判断翻译产物中是否存在未带 OVER 的窗口聚合调用。

    入参:
        sql: _qlib_to_duckdb 的翻译产物（不含 FILTER/GROUP BY 结构）。
    出参:
        存在 LAG/AVG/STDDEV/MIN/MAX/SUM 调用且右括号后未紧跟 OVER 时返回 True。
    说明:
        典型场景 Min(Sum(Std($close, 250), 250), 20) 只翻译了内层 Std，
        外层 Qlib 算子残留为 Min(Sum(...))，DuckDB 会报窗口嵌套错误。
    """
    s = str(sql or "")
    if not s:
        return False
    pairs = _paren_pairs(s)
    if pairs is None:
        return False
    open_to_close = pairs["open_to_close"]
    for m in _SQL_WINDOW_FUNC_RE.finditer(s):
        end = open_to_close.get(m.end() - 1)
        if end is None:
            continue
        if not re.match(r"OVER\b", s[end + 1:].lstrip(), re.IGNORECASE):
            return True
    return False


class FactorStore:
    """因子数据仓库：统一存储 + 增量追加 + 快速读取。"""

    def __init__(self, config=None):
        if config is None:
            from .config import DEFAULT_CONFIG
            config = DEFAULT_CONFIG
        self.config = config
        self.warehouse_dir = Path(config.warehouse_dir)
        self.factors_dir = Path(config.factors_dir)
        self.cache_dir = Path(config.cache_dir)
        self.scratch_dir = self.warehouse_dir.parent / "mining" / "scratch"
        for d in [self.warehouse_dir, self.factors_dir, self.cache_dir]:
            d.mkdir(parents=True, exist_ok=True)
        self.scratch_dir.mkdir(parents=True, exist_ok=True)
        self._qlib_inited = False
        self._registry_tier_cache: Optional[dict] = None

    # ──────────── 仓库接口（公有） ────────────

    def list_warehouse_factors(self) -> List[str]:
        """列出仓库中所有因子名。"""
        return sorted(d.name for d in self.warehouse_dir.iterdir()
                      if d.is_dir()
                      and (d / "meta.json").exists()
                      and (d / _WAREHOUSE_DATA_FILE).exists())

    def get_warehouse_meta(self, name: str) -> Optional[dict]:
        """获取仓库中某个因子的元数据。"""
        p = self._warehouse_meta_path(name)
        if p.exists():
            with open(p, encoding="utf-8") as f:
                return json.load(f)
        return None

    def reconcile_warehouse_status(
        self,
        *,
        records: Optional[Dict[str, dict]] = None,
        write: bool = True,
    ) -> Dict[str, dict]:
        """按仓库实际目录重建状态快照，合并已有明细统计。"""
        status_path = self._warehouse_status_path()
        existing: Dict[str, dict] = {}
        if status_path.exists():
            try:
                loaded = json.loads(status_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    existing = loaded
            except Exception:
                existing = {}

        computed = records or {}
        status_map: Dict[str, dict] = {}
        for folder in sorted(self.warehouse_dir.iterdir()):
            if not folder.is_dir():
                continue
            name = folder.name
            base = existing.get(name)
            record = dict(base) if isinstance(base, dict) else {}
            detail = computed.get(name)
            if isinstance(detail, dict):
                record.update(detail)
            status_map[name] = self._build_warehouse_status_record(name, record)

        if write:
            _atomic_write_json(status_path, status_map)
        return status_map

    def get_warehouse_years(self, name: str) -> List[int]:
        """获取仓库中某个因子已有的年份列表。

        单文件存储下优先读取 meta.json 的 data_range.years（快速），
        meta 缺失时回退到扫描数据文件的日期索引。
        """
        meta = self.get_warehouse_meta(name)
        data_path = self._warehouse_data_path(name)
        if meta and meta.get("data_retained", True) is not False and data_path.exists():
            years = (meta.get("data_range") or {}).get("years")
            if years:
                return sorted(int(y) for y in years)
        if not data_path.exists():
            return []
        df = self._load_warehouse_data(name)
        if df is None or df.empty:
            return []
        return sorted({int(y) for y in df.index.get_level_values("datetime").year})

    def has_warehouse_data(
        self,
        name: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> bool:
        """判断正式 warehouse 是否有覆盖请求区间的数据文件。"""
        data_path = self._warehouse_data_path(name)
        if not data_path.exists():
            return False
        meta = self.get_warehouse_meta(name) or {}
        if meta.get("data_retained", True) is False:
            return False
        dr = meta.get("data_range") or {}
        first_date = str(dr.get("first_date") or "")
        last_date = str(dr.get("last_date") or "")
        if start_date and first_date and first_date > str(start_date)[:10]:
            return False
        if end_date and last_date and last_date < str(end_date)[:10]:
            return False
        return True

    def inject_warehouse_meta(self, name: str, yaml_meta: dict):
        """
        向已有 warehouse 因子注入 YAML 语义元数据。
        
        不影响数据覆盖范围等自动计算的字段，只补充：version, category, sub_category,
        expression, function_description, theory_background, applicable_conditions,
        reference, lifecycle_stage, meaning, usage_scenario, strategy_hint.

        Args:
            name: 因子名
            yaml_meta: 从 YAML 因子库提取的元数据字典
        """
        existing = self.get_warehouse_meta(name) or {}
        meta = self._merge_warehouse_meta(existing, yaml_meta or {}, name)
        has_data = self._warehouse_data_path(name).exists()
        meta["storage_state"] = "warehouse" if has_data else "metadata_only"
        meta["data_retained"] = bool(has_data)

        p = self._warehouse_meta_path(name)
        _atomic_write_json(p, meta)
        self._update_warehouse_status_entry(name)

        logger.info(f"[仓库] 已注入 YAML 元数据到 {name}")

    def _trial_meta_for_warehouse(
        self,
        name: str,
        fingerprint: str = "",
        expr: str = "",
    ) -> dict:
        """只读查询挖掘账本，返回该因子可用于 warehouse meta 的血缘字段。"""
        db_path = self.warehouse_dir.parent / "mining" / "trials.db"
        if not db_path.exists():
            return {}
        conn = None
        try:
            conn = sqlite3.connect(
                f"file:{db_path.resolve().as_posix()}?mode=ro", uri=True
            )
            conn.row_factory = sqlite3.Row
            row = None
            fp_prefix = str(fingerprint or "").strip().lower()
            if not fp_prefix and str(name).startswith("M_"):
                fp_prefix = str(name)[2:].lower()
            if fp_prefix:
                row = conn.execute(
                    """SELECT fingerprint, expr_qlib, family, horizon, verdict,
                              gate_json, panel_version, label_version
                       FROM trials WHERE lower(fingerprint) LIKE ?
                       ORDER BY rowid DESC LIMIT 1""",
                    (fp_prefix + "%",),
                ).fetchone()
            if row is None and expr:
                row = conn.execute(
                    """SELECT fingerprint, expr_qlib, family, horizon, verdict,
                              gate_json, panel_version, label_version
                       FROM trials WHERE expr_qlib = ?
                       ORDER BY rowid DESC LIMIT 1""",
                    (str(expr),),
                ).fetchone()
            if row is None:
                return {}
            gate = {}
            try:
                gate = json.loads(row["gate_json"] or "{}")
            except Exception:
                gate = {}
            return {
                "fingerprint": row["fingerprint"] or "",
                "expr_qlib": row["expr_qlib"] or "",
                "family": row["family"] or "",
                "horizon": row["horizon"],
                "verdict": row["verdict"] or "",
                "evaluation_tier": gate.get("deep_tier") or "",
                "panel_version": row["panel_version"] or "",
                "label_version": row["label_version"] or "",
            }
        except Exception:
            return {}
        finally:
            if conn is not None:
                conn.close()

    def _registry_tier_for_name(self, name: str) -> str:
        """从 registry.json 读取评测档位，作为账本 gate_json 缺失时的回退。"""
        if self._registry_tier_cache is None:
            tiers: dict[str, str] = {}
            registry_path = self.warehouse_dir.parent / "registry" / "registry.json"
            try:
                data = json.loads(registry_path.read_text(encoding="utf-8")) or {}
                rows = data.get("factors") or []
                if isinstance(rows, dict):
                    rows = list(rows.values())
                for item in rows:
                    if isinstance(item, dict) and item.get("name"):
                        tiers[str(item["name"])] = str(item.get("tier") or "")
            except Exception:
                tiers = {}
            self._registry_tier_cache = tiers
        return str(self._registry_tier_cache.get(name) or "")

    def _build_semantic_meta(
        self,
        name: str,
        expr: str = "",
        duckdb_expr: str = "",
        semantic_meta: Optional[dict] = None,
    ) -> dict:
        """把计算表达式、账本血缘和已有语义整理成统一的 warehouse meta 字段。"""
        existing = self.get_warehouse_meta(name) or {}
        src = dict(semantic_meta or {})
        mining_meta = {}
        for value in (existing.get("mining_meta"), src.get("mining_meta")):
            if isinstance(value, dict):
                mining_meta.update(value)

        fp = str(
            src.get("fingerprint")
            or mining_meta.get("fingerprint")
            or existing.get("fingerprint")
            or ""
        )
        trial = self._trial_meta_for_warehouse(name, fp, expr)
        qlib_expr = str(expr or "").strip()
        if not qlib_expr:
            expr_existing = existing.get("expression")
            if isinstance(expr_existing, dict):
                qlib_expr = str(expr_existing.get("qlib") or "").strip()
            elif isinstance(expr_existing, str):
                qlib_expr = expr_existing.strip()
        qlib_expr = qlib_expr or str(trial.get("expr_qlib") or "").strip()
        fp = fp or str(trial.get("fingerprint") or "")
        if not fp and qlib_expr:
            try:
                from qlworks.mining import grammar as G

                fp = G.fingerprint(G.parse(qlib_expr))
            except Exception:
                fp = ""

        family = str(
            src.get("family")
            or existing.get("family")
            or mining_meta.get("family_inferred")
            or trial.get("family")
            or ""
        )
        horizon = (
            src.get("label_horizon")
            if src.get("label_horizon") is not None
            else None
        )
        if horizon is None:
            horizon = mining_meta.get("label_horizon")
        if horizon is None:
            horizon = trial.get("horizon")
        if horizon is None:
            horizon = existing.get("label_horizon")
        try:
            horizon = int(horizon) if horizon is not None else None
        except (TypeError, ValueError):
            horizon = None

        expression = {}
        if isinstance(existing.get("expression"), dict):
            expression.update(existing["expression"])
        if qlib_expr:
            expression["qlib"] = qlib_expr
        if duckdb_expr:
            expression["duckdb"] = str(duckdb_expr)

        engine = str(
            mining_meta.get("engine")
            or src.get("engine")
            or ("random" if name.startswith("M_") else "")
        )
        meaning = str(
            existing.get("meaning")
            or src.get("meaning")
            or (f"自动生成表达式：{qlib_expr}" if qlib_expr else "")
        )
        category = str(
            existing.get("category")
            or src.get("category")
            or (f"自动挖掘-{family}" if name.startswith("M_") and family else "")
        )
        sub_category = str(
            existing.get("sub_category")
            or src.get("sub_category")
            or engine
            or ("mining_random" if name.startswith("M_") else "")
        )
        theory = str(
            existing.get("theory_background")
            or src.get("theory_background")
            or (
                _theory_draft_from_expr(qlib_expr, engine or "random")
                if name.startswith("M_") else ""
            )
        )
        applicable = existing.get("applicable_conditions") or src.get("applicable_conditions")
        if not applicable and name.startswith("M_"):
            applicable = {
                "market": "中国A股市场",
                "frequency": "daily",
                "expected_direction": "unknown",
            }
        if fp:
            mining_meta.setdefault("fingerprint", fp)
        if engine:
            mining_meta.setdefault("engine", engine)
        if family:
            mining_meta.setdefault("family_inferred", family)
        if horizon is not None:
            mining_meta.setdefault("label_horizon", horizon)
        if trial.get("panel_version"):
            mining_meta.setdefault("panel_version", trial["panel_version"])
        if trial.get("label_version"):
            mining_meta.setdefault("label_version", trial["label_version"])

        return {
            "fingerprint": fp,
            "expression": expression,
            "family": family,
            "category": category,
            "sub_category": sub_category,
            "label_horizon": horizon,
            "meaning": meaning,
            "function_description": str(
                existing.get("function_description")
                or src.get("function_description")
                or meaning
            ),
            "theory_background": theory,
            "applicable_conditions": applicable or {},
            "reference": str(
                existing.get("reference")
                or src.get("reference")
                or ("auto-mining" if name.startswith("M_") else "")
            ),
            "version": str(
                existing.get("version")
                or src.get("version")
                or ("0.1-auto" if name.startswith("M_") else "auto")
            ),
            "lifecycle_stage": str(
                existing.get("lifecycle_stage")
                or src.get("lifecycle_stage")
                or "exploration"
            ),
            "source": str(
                existing.get("source")
                or src.get("source")
                or ("mining" if name.startswith("M_") else "evaluation")
            ),
            "verdict": str(
                existing.get("verdict")
                or trial.get("verdict")
                or src.get("verdict")
                or ""
            ),
            "evaluation_tier": str(
                src.get("evaluation_tier")
                or trial.get("evaluation_tier")
                or self._registry_tier_for_name(name)
                or existing.get("evaluation_tier")
                or ""
            ),
            "mining_meta": mining_meta,
        }

    def _merge_warehouse_meta(self, existing: dict, semantic: dict, name: str) -> dict:
        """合并统一语义字段，并确保所有必要键存在。"""
        meta = dict(existing or {})
        optional_operational = {
            "scratch_created_at", "expires_at", "data_removed_at",
            "data_removed_reason", "archived_data_bytes",
        }
        for key in _WAREHOUSE_SEMANTIC_KEYS:
            value = (semantic or {}).get(key)
            if value not in (None, "", {}, []):
                meta[key] = value
            elif key not in meta:
                if key in optional_operational:
                    continue
                if key == "storage_state":
                    meta[key] = "warehouse"
                elif key == "data_retained":
                    meta[key] = True
                else:
                    meta[key] = (
                        "" if key not in ("expression", "applicable_conditions", "mining_meta")
                        else {}
                    )
        meta["factor_name"] = name
        meta["meta_schema_version"] = WAREHOUSE_META_SCHEMA_VERSION
        if "data_version" not in meta:
            meta["data_version"] = "3.0"
        return meta

    def backfill_warehouse_meta(
        self,
        pattern: str = "M_*",
        *,
        apply: bool = True,
    ) -> Dict[str, int]:
        """从账本回填既有 warehouse meta；默认只处理 M_* 挖掘因子。"""
        stats = {
            "scanned": 0,
            "expression_found": 0,
            "updated": 0,
            "would_update": 0,
            "unchanged": 0,
            "skipped": 0,
            "errors": 0,
        }
        for meta_path in sorted(self.warehouse_dir.glob(f"{pattern}/meta.json")):
            stats["scanned"] += 1
            name = meta_path.parent.name
            try:
                existing = json.loads(meta_path.read_text(encoding="utf-8")) or {}
                semantic = self._build_semantic_meta(name, semantic_meta=existing)
                expr = (semantic.get("expression") or {}).get("qlib") or ""
                if expr:
                    stats["expression_found"] += 1
                merged = self._merge_warehouse_meta(existing, semantic, name)
                if merged == existing:
                    stats["unchanged"] += 1
                    continue
                if apply:
                    _atomic_write_json(meta_path, merged)
                    stats["updated"] += 1
                else:
                    stats["would_update"] += 1
            except Exception:
                stats["errors"] += 1
        return stats

    def _scratch_dir(self, name: str) -> Path:
        """返回单因子临时深评目录。"""
        return self.scratch_dir / name

    def _scratch_data_path(self, name: str) -> Path:
        return self._scratch_dir(name) / _WAREHOUSE_DATA_FILE

    def _scratch_meta_path(self, name: str) -> Path:
        return self._scratch_dir(name) / "meta.json"

    def get_scratch_data_path(self, name: str) -> Path:
        """返回单因子 scratch 数据文件路径，供训练缓存注册 parquet 元信息。"""
        return self._scratch_data_path(name)

    def get_scratch_meta(self, name: str) -> Optional[dict]:
        p = self._scratch_meta_path(name)
        if not p.exists():
            return None
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return None

    def _touch_scratch_meta(
        self,
        name: str,
        *,
        ttl_days: float = 14.0,
        hit: bool = False,
    ) -> None:
        """刷新 scratch 访问时间并按 TTL 滚动续期。

        入参:
            name: 因子名。
            ttl_days: 本次访问后的保留天数。
            hit: 是否计入一次缓存命中。
        边界:
            meta 缺失或损坏时不创建新 meta；写入失败由调用方决定是否忽略。
        """
        meta = self.get_scratch_meta(name)
        if not meta:
            return
        now = pd.Timestamp.now()
        if hit:
            meta["cache_hits"] = int(meta.get("cache_hits") or 0) + 1
        meta["last_accessed_at"] = now.strftime("%Y-%m-%d %H:%M:%S")
        meta["expires_at"] = (
            now + pd.Timedelta(days=max(float(ttl_days), 0.0))
        ).strftime("%Y-%m-%d %H:%M:%S")
        meta["updated_at"] = now.strftime("%Y-%m-%d %H:%M:%S")
        _atomic_write_json(self._scratch_meta_path(name), meta)

    def save_training_cache_frame(
        self,
        name: str,
        df: pd.DataFrame,
        expr: str,
        start_date: str,
        end_date: str,
        *,
        instruments: Optional[List[str]] = None,
        freq: str = "day",
        ttl_days: float = 14.0,
        semantic_meta: Optional[dict] = None,
    ) -> Dict[int, int]:
        """把训练回退因子原子写入 scratch，供后续训练直接复用。

        入参:
            name: 因子名。
            df: 索引为 (instrument, datetime)、含 value 列的因子数据。
            expr: Qlib 表达式，用于阻止表达式变更后误用旧缓存。
            start_date/end_date: 本次计算覆盖的请求区间。
            instruments: 计算使用的股票池列表；None 表示不限定。
            freq: 数据频率，默认 day。
            ttl_days: 缓存有效期；高频命中会滚动续期。
            semantic_meta: 可选语义元数据。
        出参:
            {年份: 行数}。
        异常:
            索引或列不符合约定时抛出 ValueError；磁盘写入异常向上抛出。
        注意:
            只写临时目录，不创建正式 warehouse 数据文件。
        """
        if df is None or df.empty:
            return {}
        frame = df.copy()
        if frame.index.names != ["instrument", "datetime"]:
            if {"instrument", "datetime"}.issubset(frame.index.names):
                frame = frame.reorder_levels(["instrument", "datetime"])
            else:
                raise ValueError("训练缓存数据必须使用 (instrument, datetime) MultiIndex")
        if "value" not in frame.columns:
            if len(frame.columns) != 1:
                raise ValueError("训练缓存数据缺少 value 列")
            frame = frame.rename(columns={frame.columns[0]: "value"})
        frame = frame[["value"]].copy()

        inst_level = frame.index.get_level_values("instrument").astype(str).str.lower()
        frame.index = pd.MultiIndex.from_arrays(
            [inst_level, frame.index.get_level_values("datetime")],
            names=["instrument", "datetime"],
        )
        frame = _sanitize_values(frame.astype({"value": "float32"}), "value").sort_index()
        if frame.empty:
            return {}

        meta_existing = self.get_scratch_meta(name) or {}
        expression = meta_existing.get("expression") or {}
        same_expr = str(expression.get("qlib") or "").strip() == str(expr or "").strip()
        hits = int(meta_existing.get("cache_hits") or 0) if same_expr else 0

        self._scratch_dir(name).mkdir(parents=True, exist_ok=True)
        _atomic_write_parquet(
            frame, self._scratch_data_path(name), compression="zstd"
        )

        now = pd.Timestamp.now()
        years = sorted({
            int(year) for year in frame.index.get_level_values("datetime").year
        })
        semantic = self._build_semantic_meta(
            name, expr=expr, semantic_meta=semantic_meta
        )
        meta = self._merge_warehouse_meta(meta_existing, semantic, name)
        meta.update({
            "factor_name": name,
            "meta_schema_version": WAREHOUSE_META_SCHEMA_VERSION,
            "data_version": "3.0",
            "storage_state": "scratch",
            "data_retained": True,
            "cache_kind": "training_fallback",
            "cache_freq": str(freq or "day"),
            "cache_range": {
                "start_date": str(start_date)[:10],
                "end_date": str(end_date)[:10],
            },
            "cache_universe_sha1": _scratch_instrument_signature(instruments),
            "cache_hits": hits,
            "scratch_created_at": now.strftime("%Y-%m-%d %H:%M:%S"),
            "last_accessed_at": now.strftime("%Y-%m-%d %H:%M:%S"),
            "expires_at": (
                now + pd.Timedelta(days=max(float(ttl_days), 0.0))
            ).strftime("%Y-%m-%d %H:%M:%S"),
            "updated_at": now.strftime("%Y-%m-%d %H:%M:%S"),
            "data_range": {
                "years": years,
                "first_date": frame.index.get_level_values("datetime").min().strftime("%Y-%m-%d"),
                "last_date": frame.index.get_level_values("datetime").max().strftime("%Y-%m-%d"),
                "total_records": len(frame),
                "unique_stocks": frame.index.get_level_values("instrument").nunique(),
            },
        })
        _atomic_write_json(self._scratch_meta_path(name), meta)
        return {
            int(year): int(
                (frame.index.get_level_values("datetime").year == year).sum()
            )
            for year in years
        }

    def load_training_cache(
        self,
        name: str,
        expr: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        *,
        instruments: Optional[List[str]] = None,
        freq: str = "day",
        ttl_days: float = 14.0,
        refresh_ttl: bool = True,
    ) -> Optional[pd.DataFrame]:
        """读取训练回退因子的有效 scratch 缓存。

        入参:
            name: 因子名。
            expr: 当前表达式；必须与缓存完全一致。
            start_date/end_date: 本次请求区间；缓存区间必须完整覆盖。
            instruments: 当前股票池；必须与缓存股票池签名一致。
            freq: 数据频率。
            ttl_days: 命中后的滚动有效期。
            refresh_ttl: 是否在命中时更新 TTL 和命中次数。
        出参:
            命中时返回按日期和股票池裁剪后的 DataFrame；未命中返回 None。
        边界:
            TTL 到期、表达式变更、区间不足、股票池不一致或文件损坏均按未命中处理。
        """
        meta = self.get_scratch_meta(name)
        data_path = self._scratch_data_path(name)
        if not meta or not data_path.exists():
            return None
        expression = meta.get("expression") or {}
        if str(expression.get("qlib") or "").strip() != str(expr or "").strip():
            return None
        if str(meta.get("cache_freq") or "day") != str(freq or "day"):
            return None

        cache_range = meta.get("cache_range") or {}
        cached_start = str(cache_range.get("start_date") or "")[:10]
        cached_end = str(cache_range.get("end_date") or "")[:10]
        req_start = str(start_date or "")[:10]
        req_end = str(end_date or "")[:10]
        if req_start and (not cached_start or cached_start > req_start):
            return None
        if req_end and (not cached_end or cached_end < req_end):
            return None

        if instruments is not None:
            if meta.get("cache_universe_sha1") != _scratch_instrument_signature(instruments):
                return None

        expires = str(meta.get("expires_at") or "")
        if not expires:
            return None
        try:
            if pd.Timestamp(expires) <= pd.Timestamp.now():
                return None
        except Exception:
            return None

        df = self._load_scratch_data(name, start_date, end_date)
        if df is None or df.empty:
            return None
        if instruments is not None:
            allowed = {str(code).lower() for code in instruments}
            inst_level = df.index.get_level_values("instrument").astype(str).str.lower()
            df = df.loc[inst_level.isin(allowed)]
            if df.empty:
                return None

        if refresh_ttl:
            try:
                self._touch_scratch_meta(name, ttl_days=ttl_days, hit=True)
            except Exception:
                # 续期失败不影响本次读取，过期清理由后续运行处理。
                pass
        return df.sort_index()

    def inject_scratch_meta(self, name: str, patch: dict) -> None:
        """更新临时深评元数据，不创建或修改正式 warehouse 数据。"""
        self._scratch_dir(name).mkdir(parents=True, exist_ok=True)
        existing = self.get_scratch_meta(name) or {}
        meta = self._merge_warehouse_meta(existing, patch or {}, name)
        data_path = self._scratch_data_path(name)
        meta["storage_state"] = "scratch"
        meta["data_retained"] = bool(data_path.exists())
        if data_path.exists():
            meta.setdefault(
                "expires_at",
                (pd.Timestamp.now() + pd.Timedelta(days=14)).strftime("%Y-%m-%d %H:%M:%S"),
            )
        _atomic_write_json(self._scratch_meta_path(name), meta)

    def _load_scratch_data(
        self,
        name: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> Optional[pd.DataFrame]:
        p = self._scratch_data_path(name)
        if not p.exists():
            return None
        try:
            df = read_warehouse_parquet(
                p, start_date=start_date, end_date=end_date, columns=["value"]
            )
        except Exception:
            return None
        if df is None or df.empty:
            return None
        return df.sort_index()

    def load_from_scratch(
        self,
        name: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> Optional[pd.DataFrame]:
        """读取深评临时数据，口径与正式 warehouse 一致并应用 PIT 主板过滤。"""
        df = self._load_scratch_data(name, start_date, end_date)
        if df is None or df.empty:
            return None
        df = filter_df_by_instrument_periods(
            df,
            instruments=INSTRUMENTS,
            start_time=start_date,
            end_time=end_date,
        )
        return None if df is None or df.empty else df.sort_index()

    def compute_to_scratch(
        self,
        name: str,
        expr: str,
        start_date: str,
        end_date: str,
        *,
        stocks: Optional[List[str]] = None,
        duckdb_expr: Optional[str] = None,
        semantic_meta: Optional[dict] = None,
        force: bool = False,
        ttl_days: int = 14,
    ) -> Dict[int, int]:
        """把深评所需区间写入临时目录，不进入正式 warehouse。"""
        meta_existing = self.get_scratch_meta(name) or {}
        data_path = self._scratch_data_path(name)
        dr = meta_existing.get("data_range") or {}
        expression = meta_existing.get("expression") or {}
        same_expr = str(expression.get("qlib") or "") == str(expr or "")
        covers = (
            str(dr.get("first_date") or "")[:10] <= str(start_date)[:10]
            and str(dr.get("last_date") or "")[:10] >= str(end_date)[:10]
        )
        stored_universe = str(meta_existing.get("cache_universe_sha1") or "")
        same_universe = stored_universe == _scratch_instrument_signature(stocks)
        expires = str(meta_existing.get("expires_at") or "")
        not_expired = True
        if expires:
            try:
                not_expired = pd.Timestamp(expires) > pd.Timestamp.now()
            except Exception:
                not_expired = False
        if (
            not force
            and data_path.exists()
            and same_expr
            and covers
            and same_universe
            and not_expired
        ):
            years = {int(y) for y in dr.get("years") or []}
            df = self._load_scratch_data(name)
            if df is not None:
                ys = df.index.get_level_values("datetime").year
                return {int(y): int((ys == y).sum()) for y in sorted(years)}

        compute_start = f"{int(str(start_date)[:4]) - _WARMUP_YEARS}-01-01"
        df = self._compute(
            name, expr, compute_start, end_date, stocks,
            duckdb_expr=duckdb_expr,
        )
        if df is None or df.empty:
            return {}
        if df.index.names != ["instrument", "datetime"]:
            df = df.set_index(["instrument", "datetime"])
        dt = df.index.get_level_values("datetime")
        df = df[(dt >= pd.Timestamp(start_date)) & (dt <= pd.Timestamp(end_date))]
        if df.empty:
            return {}
        df = _sanitize_values(df.astype({"value": "float32"}), "value").sort_index()
        self._scratch_dir(name).mkdir(parents=True, exist_ok=True)
        _atomic_write_parquet(df, data_path, compression="zstd")

        years = sorted({int(y) for y in df.index.get_level_values("datetime").year})
        semantic = self._build_semantic_meta(
            name, expr=expr, duckdb_expr=duckdb_expr or "",
            semantic_meta=semantic_meta,
        )
        meta = self._merge_warehouse_meta(meta_existing, semantic, name)
        now = pd.Timestamp.now()
        meta.update({
            "factor_name": name,
            "meta_schema_version": WAREHOUSE_META_SCHEMA_VERSION,
            "data_version": "3.0",
            "storage_state": "scratch",
            "data_retained": True,
            "cache_kind": "deep_eval",
            "cache_freq": "day",
            "cache_range": {
                "start_date": str(start_date)[:10],
                "end_date": str(end_date)[:10],
            },
            "cache_universe_sha1": _scratch_instrument_signature(stocks),
            "last_accessed_at": now.strftime("%Y-%m-%d %H:%M:%S"),
            "scratch_created_at": now.strftime("%Y-%m-%d %H:%M:%S"),
            "expires_at": (
                now + pd.Timedelta(days=max(int(ttl_days), 0))
            ).strftime("%Y-%m-%d %H:%M:%S"),
            "updated_at": now.strftime("%Y-%m-%d %H:%M:%S"),
            "data_range": {
                "years": years,
                "first_date": df.index.get_level_values("datetime").min().strftime("%Y-%m-%d"),
                "last_date": df.index.get_level_values("datetime").max().strftime("%Y-%m-%d"),
                "total_records": len(df),
                "unique_stocks": df.index.get_level_values("instrument").nunique(),
            },
        })
        _atomic_write_json(self._scratch_meta_path(name), meta)
        return {
            int(y): int((df.index.get_level_values("datetime").year == y).sum())
            for y in years
        }

    def ensure_warehouse_range(
        self,
        name: str,
        expr: str,
        start_date: str,
        end_date: str,
        *,
        semantic_meta: Optional[dict] = None,
    ) -> Dict[int, int]:
        """确保正式资产覆盖完整区间；已覆盖时不重复计算。"""
        if self.has_warehouse_data(name, start_date, end_date):
            self._update_warehouse_meta(
                name,
                semantic_meta=self._build_semantic_meta(
                    name, expr=expr, semantic_meta=semantic_meta
                ),
            )
            return {}
        return self.compute_to_warehouse(
            name, expr, start_date, end_date,
            overwrite=False, semantic_meta=semantic_meta,
        )

    def materialize_from_scratch(
        self,
        name: str,
        expr: str,
        *,
        full_start: Optional[str] = None,
        full_end: Optional[str] = None,
        semantic_meta: Optional[dict] = None,
    ) -> Dict[str, int | bool]:
        """把已通过准入的临时数据转为正式 warehouse，并补齐完整区间。"""
        scratch_df = self._load_scratch_data(name)
        wrote = 0
        if scratch_df is not None and not scratch_df.empty:
            years = sorted({int(y) for y in scratch_df.index.get_level_values("datetime").year})
            self.save_warehouse_frame(
                name,
                scratch_df,
                replace_years=set(years),
                dedup_keep="last",
                semantic_meta=semantic_meta,
            )
            wrote = len(scratch_df)
        if full_start and full_end:
            self.ensure_warehouse_range(
                name, expr, full_start, full_end, semantic_meta=semantic_meta
            )
        self.inject_warehouse_meta(
            name,
            {
                "storage_state": "warehouse",
                "data_retained": True,
                "expires_at": "",
            },
        )
        target = self._scratch_dir(name).resolve()
        root = self.scratch_dir.resolve()
        if target.parent == root and target.exists():
            shutil.rmtree(target, ignore_errors=True)
        return {"materialized_rows": int(wrote), "scratch_removed": not target.exists()}

    def cleanup_scratch(
        self,
        *,
        max_age_days: float = 14.0,
        dry_run: bool = True,
    ) -> Dict[str, object]:
        """清理超过 TTL 的深评临时数据。"""
        now = time.time()
        deleted = 0
        stale_files = []
        freed = 0
        if self.scratch_dir.exists():
            for d in sorted(self.scratch_dir.iterdir()):
                if not d.is_dir():
                    continue
                data_path = d / _WAREHOUSE_DATA_FILE
                meta = self.get_scratch_meta(d.name) or {}
                expired = False
                expires = str(meta.get("expires_at") or "")
                if expires:
                    try:
                        expired = pd.Timestamp(expires) <= pd.Timestamp.now()
                    except Exception:
                        expired = False
                if not expired and data_path.exists():
                    expired = (now - data_path.stat().st_mtime) > max_age_days * 86400.0
                if not expired:
                    continue
                size = sum(
                    p.stat().st_size for p in d.iterdir() if p.is_file()
                ) if d.exists() else 0
                freed += size
                stale_files.append(d.name)
                if not dry_run:
                    shutil.rmtree(d, ignore_errors=True)
                    deleted += 1
        return {
            "scratch_dir": str(self.scratch_dir),
            "stale": len(stale_files),
            "deleted": deleted,
            "freed_bytes": int(freed),
            "freed_mb": round(freed / 1024.0 / 1024.0, 2),
            "files": stale_files,
        }

    def compact_warehouse_storage(
        self,
        protected_names: Set[str],
        *,
        pattern: str = "M_*",
        apply: bool = True,
    ) -> Dict[str, object]:
        """移除未获批准因子在正式 warehouse 中的数据，仅保留 meta 与血缘。"""
        candidates = []
        freed = 0
        status_path = self.warehouse_dir.parent / "warehouse_status.json"
        status_map = None
        if status_path.exists():
            try:
                status_map = json.loads(status_path.read_text(encoding="utf-8")) or {}
            except Exception:
                status_map = None
        for d in sorted(self.warehouse_dir.glob(pattern)):
            if not d.is_dir() or d.name in set(protected_names or set()):
                continue
            data_path = d / _WAREHOUSE_DATA_FILE
            if not data_path.exists():
                continue
            size = data_path.stat().st_size
            candidates.append((d.name, size))
            freed += size
            if apply:
                data_path.unlink()
                meta = self.get_warehouse_meta(d.name) or {}
                meta.update({
                    "storage_state": "metadata_only",
                    "data_retained": False,
                    "data_removed_at": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "data_removed_reason": "未被准入/训练集合/风控池选为正式资产",
                    "archived_data_bytes": int(size),
                })
                _atomic_write_json(d / "meta.json", meta)
                if isinstance(status_map, dict):
                    dr = meta.get("data_range") or {}
                    status_map[d.name] = {
                        "status": "metadata_only",
                        "data_retained": False,
                        "years": dr.get("years") or [],
                        "start_date": dr.get("first_date") or "",
                        "end_date": dr.get("last_date") or "",
                        "total_records": int(dr.get("total_records") or 0),
                        "archived_data_bytes": int(size),
                        "archived_at": meta["data_removed_at"],
                    }
        if apply and isinstance(status_map, dict):
            _atomic_write_json(status_path, status_map)
        return {
            "pattern": pattern,
            "protected": sorted(protected_names or set()),
            "candidates": len(candidates),
            "removed": len(candidates) if apply else 0,
            "freed_bytes": int(freed),
            "freed_mb": round(freed / 1024.0 / 1024.0, 2),
            "names": [n for n, _ in candidates],
        }

    def compute_to_warehouse(self, name: str, expr: str,
                               start_date: str, end_date: str,
                               stocks: Optional[List[str]] = None,
                               overwrite: bool = False,
                               duckdb_expr: Optional[str] = None,
                               semantic_meta: Optional[dict] = None) -> Dict[int, int]:
        """
        计算因子全量数据并写入仓库（按年分文件）。
        首次批量生成用这个方法。之后增量用 append_to_warehouse().

        Args:
            name: 因子名
            expr: Qlib 表达式
            start_date/end_date: 日期范围
            stocks: 可选股票代码列表
            overwrite: 是否覆盖已有年份
            duckdb_expr: DuckDB 表达式（YAML 中定义的 duckdb 字段），优先使用

        Returns:
            {年份: 行数} 字典
        """
        existing_years = set(self.get_warehouse_years(name))
        target_years = set(range(int(start_date[:4]), int(end_date[:4]) + 1))

        years_needed = target_years - existing_years if not overwrite else target_years
        if not years_needed:
            semantic = self._build_semantic_meta(
                name, expr=expr, duckdb_expr=duckdb_expr or "",
                semantic_meta=semantic_meta,
            )
            self._update_warehouse_meta(name, semantic_meta=semantic)
            logger.info(f"[仓库] {name} 所有年份已存在，跳过。需覆盖请用 overwrite=True")
            return {}

        # 连续计算：从最早目标年份的前 _WARMUP_YEARS 年起算，使 Ref/Sum/Mean/Std
        # 等滚动因子在跨年处能读取上一年数据，避免年初断窗；预热年份写入前丢弃。
        min_year = min(years_needed)
        compute_start = f"{min_year - _WARMUP_YEARS}-01-01"
        logger.info(
            f"[仓库] 计算 {name} {compute_start} ~ {end_date}"
            f"（预热 {_WARMUP_YEARS} 年，目标年份 {sorted(years_needed)}）"
        )
        df = self._compute(name, expr, compute_start, end_date, stocks, duckdb_expr=duckdb_expr)
        if df is None or df.empty:
            logger.warning(f"[仓库] {name} 无数据")
            return {}

        if df.index.names != ["instrument", "datetime"]:
            df = df.set_index(["instrument", "datetime"])
        df = df.sort_index()

        # 丢弃预热区间，仅保留目标年份
        df_years = df.index.get_level_values("datetime").year
        df = df[df_years.isin(years_needed)]
        if df.empty:
            logger.warning(f"[仓库] {name} 目标年份无数据")
            return {}

        semantic = self._build_semantic_meta(
            name, expr=expr, duckdb_expr=duckdb_expr or "",
            semantic_meta=semantic_meta,
        )
        stats = self.save_warehouse_frame(
            name, df, replace_years=years_needed, semantic_meta=semantic
        )
        for year in sorted(stats):
            logger.info(f"[仓库] {name} {year}: {stats[year]} 行")
        return stats

    def batch_compute(self, factors: List[Tuple[str, str]],
                       start_date: str, end_date: str,
                       stocks: Optional[List[str]] = None,
                       overwrite: bool = False,
                       warmup_years: int = _WARMUP_YEARS) -> Dict[str, Dict[int, int]]:
        """
        批量计算多个价格类因子（共享同一份 OHLCV 数据），大幅减少 ClickHouse 查询次数。

        Args:
            factors: [(因子名, duckdb_表达式), ...] 列表
            start_date/end_date: 日期范围（结果只保留该区间）
            stocks: 可选股票列表
            overwrite: 是否覆盖已有年份
            warmup_years: 向前回退年数做预热，保证滚动窗口跨年续接（默认 1 年）

        Returns:
            {因子名: {年份: 行数}} 字典
        """
        if not factors:
            return {}

        existing_all = True
        to_compute = []
        target_years = set(range(int(start_date[:4]), int(end_date[:4]) + 1))
        for name, ds in factors:
            existing_years = set(self.get_warehouse_years(name))
            if overwrite or not target_years.issubset(existing_years):
                to_compute.append((name, ds))
                existing_all = False

        if existing_all and not overwrite:
            logger.info("[批量] 所有因子已存在，跳过")
            return {}

        try:
            import duckdb
            from qlworks.data import QuantDataAPI
        except ImportError:
            return {}

        api = QuantDataAPI()
        sd, ed = start_date, end_date
        # 预热：查询区间向前回退 warmup_years 年，使滚动窗口在跨年处可读取上一年数据；
        # 结果写回时再过滤掉预热区间。
        query_start = (
            pd.Timestamp(sd) - pd.DateOffset(years=warmup_years)
        ).strftime("%Y-%m-%d")

        # Split into 3-year chunks to avoid single massive query timeout
        n_chunks = (int(ed[:4]) - int(query_start[:4])) // 3 + 1
        if n_chunks > 1:
            logger.info("""[批量] 分 %d 批查询 (%s ~ %s)，%d 个因子""" % (n_chunks, query_start, ed, len(to_compute)))
        else:
            logger.info("""[批量] 一次 ClickHouse 查询 (%s ~ %s)，%d 个因子""" % (query_start, ed, len(to_compute)))

        all_raw = []
        for ci in range(n_chunks):
            cs = str(int(query_start[:4]) + ci * 3) + '-01-01'
            ce = str(min(int(query_start[:4]) + (ci + 1) * 3 - 1, int(ed[:4]))) + '-12-31'
            logger.info("""  [批次 %d/%d] %s ~ %s""" % (ci + 1, n_chunks, cs, ce))
            sql = self._build_adj_sql(cs, ce, stocks)
            try:
                raw = api.query(sql)
                if not raw.empty:
                    all_raw.append(raw)
            except Exception as e:
                logger.warning("""  [批次 %d/%d] 查询失败: %s""" % (ci + 1, n_chunks, e))

        if not all_raw:
            logger.warning("[批量] ClickHouse 返回空数据")
            return {}
        raw = pd.concat(all_raw, ignore_index=True)

        conn = duckdb.connect()
        conn.register("_raw", raw)

        # 分离 CTE 和非 CTE 表达式（CTE 需要单独执行，不能嵌入 SELECT）
        cte_factors = [(n, ds) for n, ds in to_compute if ds.strip().upper().startswith("WITH")]
        simple_factors = [(n, ds) for n, ds in to_compute if not ds.strip().upper().startswith("WITH")]

        stats_all = {}

        # 注册行业数据（缓存，供 CTE 中引用 _sw_industry）
        self._register_industry(conn)

        # 1. 非 CTE 表达式：合并为一次查询
        if simple_factors:
            select_parts = [f"{ds} AS \"{name}\"" for name, ds in simple_factors]
            sql_all = f"SELECT ts_code, trade_date, {', '.join(select_parts)} FROM _raw WHERE ts_code IS NOT NULL AND trade_date IS NOT NULL"
            try:
                result = conn.execute(sql_all).df()
                if not result.empty:
                    result["trade_date"] = pd.to_datetime(result["trade_date"])
                    # 丢弃预热区间
                    result = result[result["trade_date"] >= pd.Timestamp(sd)]
                    for name, _ in simple_factors:
                        if name in result.columns:
                            stats_all[name] = self._save_factor_result(
                                name, result, replace_years=target_years)
            except Exception as e:
                logger.error(f"[批量] 简单表达式计算失败: {e}")

        # 2. CTE 表达式：每个单独执行
        for name, ds in cte_factors:
            try:
                part = conn.execute(ds).df()
                if not part.empty and "value" in part.columns:
                    part["trade_date"] = pd.to_datetime(part["trade_date"])
                    # 统一列名为 value，与简单表达式路径 _save_factor_result 保持一致
                    part = part.rename(columns={"ts_code": "instrument"})
                    part = part.set_index(["instrument", "trade_date"])
                    part.index.names = ["instrument", "datetime"]
                    # 丢弃预热区间
                    part = part[part.index.get_level_values("datetime") >= pd.Timestamp(sd)]
                    part = _sanitize_values(part, "value")
                    part = part.astype({"value": "float32"})
                    part = part.sort_index()
                    stats_all[name] = self._save_single_factor(
                        name, part, replace_years=target_years)
                else:
                    logger.warning(f"[批量] {name} CTE 结果为空")
            except Exception as e:
                logger.error(f"[批量] {name} CTE 执行失败: {e}")

        conn.close()
        return stats_all

    def save_warehouse_frame(self, name: str, df: pd.DataFrame,
                             replace_years: Optional[set] = None,
                             dedup_keep: str = "last",
                             semantic_meta: Optional[dict] = None) -> Dict[int, int]:
        """
        将 DataFrame 合并写入仓库单文件（factor_data/warehouse/{name}/data.parquet）。

        Args:
            name: 因子名
            df: MultiIndex [instrument, datetime] 的因子数据
            replace_years: 非空时先整体删除仓库中这些年份的旧数据再合并（重算语义）；
                           None 时按索引去重合并（增量语义）
            dedup_keep: 重复索引保留策略，"last"=新数据优先，"first"=旧数据优先

        Returns:
            {年份: 行数} 字典（合并后的最终行数）
        """
        if df.index.names != ["instrument", "datetime"]:
            df = df.set_index(["instrument", "datetime"])
        df = df.sort_index()
        if df.empty:
            return {}

        combined = df
        existing = self._load_warehouse_data(name)
        if existing is not None and not existing.empty:
            if replace_years:
                ey = existing.index.get_level_values("datetime").year
                existing = existing[~ey.isin({int(y) for y in replace_years})]
            if not existing.empty:
                # 旧数据在前，新数据在后：keep="last" 时新数据优先，keep="first" 时旧数据优先
                combined = pd.concat([existing, df])

        combined = combined[~combined.index.duplicated(keep=dedup_keep)]
        combined = combined.sort_index()
        self._write_warehouse_data(name, combined)
        self._update_warehouse_meta(name, semantic_meta=semantic_meta)
        self._update_warehouse_status_entry(name)

        years = combined.index.get_level_values("datetime").year
        return {int(y): int((years == y).sum()) for y in sorted(set(years))}

    def _save_single_factor(self, name: str, df: pd.DataFrame,
                            replace_years: Optional[set] = None) -> Dict[int, int]:
        """将单因子 DataFrame 写入单文件仓库并更新 meta。

        Args:
            replace_years: 非空时先删除仓库中这些年份的旧数据再合并（覆盖语义），
                           None 时按索引去重合并（增量语义）
        """
        stats = self.save_warehouse_frame(name, df, replace_years=replace_years)
        total = sum(stats.values())
        logger.info(f"[批量] {name}: {total:,} 行")
        return stats

    def _save_factor_result(self, name: str, result: pd.DataFrame,
                            replace_years: Optional[set] = None) -> Dict[int, int]:
        """从批量结果中提取单因子写入 warehouse。"""
        factor_df = result[["ts_code", "trade_date", name]].copy()
        factor_df = factor_df.dropna(subset=[name])
        factor_df = factor_df.rename(columns={"ts_code": "instrument", name: "value"})
        factor_df = factor_df.set_index(["instrument", "trade_date"])
        factor_df.index.names = ["instrument", "datetime"]
        factor_df = _sanitize_values(factor_df, "value")
        factor_df = factor_df.astype({"value": "float32"})
        factor_df = factor_df.sort_index()
        if factor_df.empty:
            return {}
        return self._save_single_factor(name, factor_df, replace_years=replace_years)

    def append_to_warehouse(self, name: str, expr: str,
                              start_date: Optional[str] = None,
                              stocks: Optional[List[str]] = None,
                              duckdb_expr: Optional[str] = None,
                              compute_backend: str = "auto") -> int:
        """
        增量追加新数据到仓库（每周/每月调用）。
        只计算 start_date 之后的新数据，与已有数据按日去重。

        Args:
            name: 因子名
            expr: Qlib/DuckDB 表达式
            start_date: 起始日期，None 则自动从仓库最后日期+1天开始
            stocks: 可选股票代码列表
            compute_backend: auto/duckdb/qlib

        Returns:
            新增行数
        """
        warehouse_meta = self.get_warehouse_meta(name)

        if start_date is None:
            if warehouse_meta and warehouse_meta.get("data_range", {}).get("last_date"):
                # 从最后日期之后开始
                from datetime import datetime, timedelta
                last = datetime.strptime(warehouse_meta["data_range"]["last_date"], "%Y-%m-%d").date()
                start_date = (last + timedelta(days=1)).strftime("%Y-%m-%d")
            else:
                # 仓库为空，退化为全量计算
                start_date = self.config.start_time

        today = pd.Timestamp.now().strftime("%Y-%m-%d")
        if start_date >= today:
            logger.info(f"[仓库] {name} 已是最新（最后日期={warehouse_meta.get('data_range', {}).get('last_date','?')}），无需追加")
            return 0

        logger.info(f"[仓库] 增量追加 {name}: {start_date} ~ {today} | backend={compute_backend}")
        # 预热：向前回退 _WARMUP_YEARS 年，使滚动因子跨年续接；写回时仅保留新日期。
        compute_start = (
            pd.Timestamp(start_date) - pd.DateOffset(years=_WARMUP_YEARS)
        ).strftime("%Y-%m-%d")
        df = self._compute(
            name,
            expr,
            compute_start,
            today,
            stocks,
            duckdb_expr=duckdb_expr,
            compute_backend=compute_backend,
        )
        if df is None or df.empty:
            logger.info(f"[仓库] {name} 无新数据")
            return 0

        # 丢弃预热区间，只保留 start_date 之后的新数据
        df = df[df.index.get_level_values("datetime") >= pd.Timestamp(start_date)]
        if df.empty:
            logger.info(f"[仓库] {name} 无新数据")
            return 0

        # 单文件合并：以现有数据为准，只追加新日期的数据
        existing = self._load_warehouse_data(name)
        before = 0 if existing is None else len(existing)
        new_df = _sanitize_values(df.copy(), "value")
        new_df = new_df.sort_index().astype({"value": "float32"})
        stats = self.save_warehouse_frame(name, new_df, replace_years=None, dedup_keep="first")
        after = sum(stats.values())
        total_new = after - before
        logger.info(f"[仓库] {name} 增量追加完成: {total_new} 行 (总计 {after} 行)")
        return total_new

    def load_from_warehouse(self, name: str,
                              start_date: Optional[str] = None,
                              end_date: Optional[str] = None,
                              filter_alive: bool = True) -> Optional[pd.DataFrame]:
        """
        从仓库读取因子数据。

        Args:
            name: 因子名
            start_date/end_date: 日期范围
            filter_alive: 是否过滤退市股（避免幸存者偏差）

        Returns:
            MultiIndex [instrument, datetime] 的 DataFrame，列 ['value']
        """
        df = self._load_warehouse_data(name, start_date=start_date, end_date=end_date)
        if df is None or df.empty:
            return None
        df = df.sort_index()

        if start_date:
            df = df[df.index.get_level_values("datetime") >= start_date]
        if end_date:
            df = df[df.index.get_level_values("datetime") <= end_date]
        if df.empty:
            return None
        # 限制到统一主板股票池；保留退市股历史，避免幸存者偏差。
        if filter_alive:
            before = len(df)
            df = filter_df_by_instrument_periods(
                df, instruments=INSTRUMENTS,
                start_time=start_date, end_time=end_date,
            )
            removed = before - len(df)
            if removed:
                logger.info(
                    f"[仓库] {name} PIT 主板过滤: 去除 {removed} 行，保留 {len(df)} 行"
                )


        return df

    def load(self, name: str, expr: str,
             start_date: Optional[str] = None,
             end_date: Optional[str] = None) -> pd.DataFrame:
        """
        统一加载接口（兼容旧接口）：
        仓库 > 缓存 > 计算

        [Citadel Alpha Lab] 优先使用仓库数据避免重复计算。
        """
        # 1. 优先仓库
        df = self.load_from_warehouse(name, start_date, end_date)
        if df is not None and not df.empty:
            return df

        # 2. 退到缓存
        r = self._load_cache(name, start_date, end_date)
        if r is not None:
            return r

        # 3. 实时计算（并自动写入仓库）
        logger.info(f"[因子] {name} 仓库无缓存，实时计算...")
        sd = start_date or self.config.start_time
        ed = end_date or self.config.end_time
        df = self._compute(name, expr, sd, ed)
        if df is not None and not df.empty:
            # 写入仓库供后续复用
            self._save_warehouse_chunk(name, df)
            self._update_warehouse_meta(name)
        return df if df is not None else pd.DataFrame()

    # ──────────── 等级管理 ────────────

    def link_factor_to_tier(self, name: str, tier: str) -> str:
        """
        将仓库中的因子链接到 tier 目录（不复制数据，只写 registry 记录）。
        原 export_factor_by_status 的替换。

        Returns:
            目标目录路径
        """
        from datetime import datetime
        meta = self.get_warehouse_meta(name)
        out_dir = self.factors_dir / tier
        out_dir.mkdir(parents=True, exist_ok=True)

        # 在 tier 目录下写入引用标记（轻量 meta）
        ref = {
            "factor_name": name,
            "tier": tier,
            "warehouse_path": str(self._warehouse_dir(name)),
            "last_updated": str(datetime.now()),
            "years": self.get_warehouse_years(name),
            "total_rows": meta.get("statistics", {}).get("total_records", 0) if meta else 0,
            "last_date": meta.get("data_range", {}).get("last_date", "") if meta else "",
            "data_version": "3.0",
        }
        ref_path = out_dir / f"{name}.ref.json"
        _atomic_write_json(ref_path, ref)

        return str(out_dir)

    def list_evaluated(self) -> List[dict]:
        """列出所有已评测（有 ref 标记）的因子。"""
        result = []
        for tier in ["core", "satellite", "archive"]:
            td = self.factors_dir / tier
            if not td.exists():
                continue
            for ref_file in sorted(td.glob("*.ref.json")):
                try:
                    with open(ref_file) as f:
                        meta = json.load(f)
                    result.append({
                        "name": meta.get("factor_name", ref_file.stem),
                        "tier": tier,
                    })
                except Exception:
                    continue
        return result

    def get_evaluated_meta(self, name: str) -> Optional[dict]:
        """获取已评测因子的 meta。"""
        for tier in ["core", "satellite", "archive"]:
            ref_path = self.factors_dir / tier / f"{name}.ref.json"
            if ref_path.exists():
                with open(ref_path) as f:
                    return json.load(f)
        return None

    def get_evaluated(self, name: str,
                      start_date: Optional[str] = None,
                      end_date: Optional[str] = None) -> Optional[pd.DataFrame]:
        """兼容旧接口：读取已评测因子数据（实际走仓库）。"""
        # 先确认有评测记录
        meta = self.get_evaluated_meta(name)
        if meta is None:
            return None
        return self.load_from_warehouse(name, start_date, end_date)

    # ──────────── 仓库内部方法 ────────────

    def _warehouse_dir(self, name: str) -> Path:
        return self.warehouse_dir / name

    def _warehouse_meta_path(self, name: str) -> Path:
        return self._warehouse_dir(name) / "meta.json"

    def _warehouse_status_path(self) -> Path:
        return self.warehouse_dir.parent / "warehouse_status.json"

    def _warehouse_data_path(self, name: str) -> Path:
        """单文件仓库的数据文件路径。"""
        return self._warehouse_dir(name) / _WAREHOUSE_DATA_FILE

    def _build_warehouse_status_record(
        self,
        name: str,
        existing: Optional[dict] = None,
    ) -> dict:
        """按目录、meta 与 data.parquet 实际状态构造单因子状态记录。"""
        folder = self._warehouse_dir(name)
        meta = self.get_warehouse_meta(name) or {}
        has_data = self._warehouse_data_path(name).exists()
        has_meta = self._warehouse_meta_path(name).exists()
        if has_data:
            status = "ok"
        elif has_meta:
            status = "metadata_only"
        else:
            status = "empty"

        record = dict(existing or {})
        record["status"] = status
        record["data_retained"] = bool(has_data)
        if has_data:
            record.pop("archived_data_bytes", None)
            record.pop("archived_at", None)

        data_range = meta.get("data_range") or {}
        years = data_range.get("years")
        if years:
            record["years"] = sorted(int(y) for y in years)
        else:
            record["years"] = record.get("years") or []
        record["start_date"] = (
            data_range.get("first_date")
            or record.get("start_date")
            or ""
        )
        record["end_date"] = (
            data_range.get("last_date")
            or record.get("end_date")
            or ""
        )
        total_records = data_range.get("total_records")
        if total_records is None:
            total_records = record.get("total_records", 0)
        record["total_records"] = int(total_records or 0)

        if not has_data:
            archived_bytes = meta.get("archived_data_bytes")
            if archived_bytes is None:
                archived_bytes = record.get("archived_data_bytes")
            if archived_bytes is not None:
                record["archived_data_bytes"] = int(archived_bytes)
            archived_at = meta.get("data_removed_at") or record.get("archived_at")
            if archived_at:
                record["archived_at"] = archived_at
        return record

    def _update_warehouse_status_entry(self, name: str) -> None:
        """增量刷新单因子状态；状态文件缺失或损坏时改为全量重建。"""
        if not self._warehouse_dir(name).is_dir():
            return
        status_path = self._warehouse_status_path()
        if not status_path.exists():
            self.reconcile_warehouse_status(write=True)
            return
        try:
            loaded = json.loads(status_path.read_text(encoding="utf-8"))
            if not isinstance(loaded, dict):
                raise ValueError("warehouse_status.json 顶层不是对象")
        except Exception:
            self.reconcile_warehouse_status(write=True)
            return

        existing = loaded.get(name)
        base = existing if isinstance(existing, dict) else {}
        loaded[name] = self._build_warehouse_status_record(name, base)
        _atomic_write_json(status_path, dict(sorted(loaded.items())))

    def _load_warehouse_data(
        self,
        name: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> Optional[pd.DataFrame]:
        """读取单文件仓库；带日期时把范围过滤下推到列式读取层。"""
        p = self._warehouse_data_path(name)
        if p.exists():
            return read_warehouse_parquet(
                p, start_date=start_date, end_date=end_date, columns=["value"]
            )
        return None

    def _write_warehouse_data(self, name: str, df: pd.DataFrame):
        """将全量数据整体写入单文件仓库。"""
        p = self._warehouse_data_path(name)
        _atomic_write_parquet(df, p, compression="zstd")

    # ── 兼容旧按年分文件接口（现统一路由到单文件 data.parquet） ──

    def _warehouse_year_path(self, name: str, year: int) -> Path:
        """[兼容] 单文件模式下统一返回数据文件路径。"""
        return self._warehouse_data_path(name)

    def _save_warehouse_year(self, name: str, year: int, df: pd.DataFrame):
        """[兼容] 将某年数据整体替换写入单文件仓库。"""
        self.save_warehouse_frame(name, df, replace_years={int(year)})

    def _load_warehouse_year(self, name: str, year: int) -> Optional[pd.DataFrame]:
        """[兼容] 从单文件仓库读取指定年份切片。"""
        df = self._load_warehouse_data(name)
        if df is None or df.empty:
            return None
        mask = df.index.get_level_values("datetime").year == int(year)
        if not mask.any():
            return None
        return df[mask]

    def _save_warehouse_chunk(self, name: str, df: pd.DataFrame):
        """[兼容] 将计算结果合并写入单文件仓库（按索引去重，新数据优先）。"""
        if df.index.names != ["instrument", "datetime"]:
            df = df.set_index(["instrument", "datetime"])
        self.save_warehouse_frame(name, df, replace_years=None, dedup_keep="last")

    def _update_warehouse_meta(self, name: str, semantic_meta: Optional[dict] = None):
        """
        更新仓库元信息。
        
        保留已有的 YAML 语义元数据（表达式、含义、理论背景等），
        只更新数据覆盖范围与基本统计。
        """
        df = self._load_warehouse_data(name)
        years: List[int] = []
        total_rows = 0
        first_date = None
        last_date = None
        n_unique_stocks = 0
        if df is not None and not df.empty:
            dates = df.index.get_level_values("datetime")
            years = sorted({int(y) for y in dates.year})
            total_rows = len(df)
            first_date = dates.min().strftime("%Y-%m-%d")
            last_date = dates.max().strftime("%Y-%m-%d")
            n_unique_stocks = df.index.get_level_values("instrument").nunique()

        # 读取已有的 meta.json，保留 YAML 语义字段
        existing_meta = {}
        p = self._warehouse_meta_path(name)
        if p.exists():
            try:
                with open(p, encoding="utf-8") as f:
                    existing_meta = json.load(f)
            except Exception:
                pass

        # 以已有 meta 为底稿，只覆盖数据覆盖范围与统计字段。
        # 这样 YAML 语义、评测指标（rank_ic / direction / eval_*）以及
        # 治理字段（pit_flag / pit_basis / lifecycle_stage 等）不会被增量刷新抹掉。
        meta = self._merge_warehouse_meta(existing_meta, semantic_meta or {}, name)
        meta.update({
            "factor_name": name,
            "meta_schema_version": WAREHOUSE_META_SCHEMA_VERSION,
            "data_version": "3.0",
            "storage_state": "warehouse",
            "data_retained": True,
            "expires_at": "",
            "updated_at": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
            "data_range": {
                "years": years,
                "first_date": first_date or "",
                "last_date": last_date or "",
                "total_records": total_rows,
                "unique_stocks": n_unique_stocks,
            },
        })

        _atomic_write_json(p, meta)

    # ──────────── 计算引擎（复用旧代码） ────────────

    @staticmethod
    def _chunk_dates(start_date, end_date, chunk_years=_CHUNK_YEARS):
        s = pd.Timestamp(start_date)
        e = pd.Timestamp(end_date)
        chunks = []
        cur = s
        while cur < e:
            nxt = cur + pd.DateOffset(years=chunk_years)
            if nxt > e:
                nxt = e
            chunks.append((cur.strftime("%Y-%m-%d"), nxt.strftime("%Y-%m-%d")))
            cur = nxt + pd.Timedelta(days=1)
        return chunks
    def _build_adj_sql(self, start_date, end_date, stocks=None):
        """构建获取 OHLCV + 财务指标 + 行业 + 基准指数 + 静态复权数据的 SQL语句。"""
        adj = ", ".join(f"CAST(p.{f} * a.adj_factor / latest.adj_factor AS DOUBLE) AS {f}"
                        for f in ["open", "high", "low", "close"])
        indicator_fields = ", ".join(
            f"CAST(i.{f} AS DOUBLE) AS {f}"
            for f in sorted(DAILY_INDICATOR_FIELDS)
        )
        stock_filter = ""
        if stocks:
            codes = ", ".join(f"'{c}'" for c in stocks)
            stock_filter = f" AND p.ts_code IN ({codes})"
        return f"""SELECT p.ts_code AS ts_code, p.trade_date AS trade_date, {adj},
       CAST(p.vol AS DOUBLE) AS volume, CAST(p.vol AS DOUBLE) AS vol,
       CAST(p.amount AS DOUBLE) AS amount,
       CAST(if(p.vol>0, p.amount*10/p.vol, 0) * a.adj_factor / latest.adj_factor AS DOUBLE) AS vwap,
       CAST(p.pre_close AS DOUBLE) AS pre_close, CAST(p.pct_chg AS DOUBLE) AS change_pct,
       {indicator_fields},
       sw.ind_name AS industry, sw.ind_code AS industry_code,
       bm.bm_close AS benchmark_close, bm.bm_open AS benchmark_open
FROM daily_prices p
JOIN daily_adj_factors a ON p.ts_code=a.ts_code AND p.trade_date=a.trade_date
JOIN (SELECT ts_code, argMax(adj_factor, trade_date) AS adj_factor FROM daily_adj_factors GROUP BY ts_code) latest ON p.ts_code=latest.ts_code
LEFT JOIN daily_indicators i ON p.ts_code=i.ts_code AND p.trade_date=i.trade_date
LEFT JOIN (SELECT ts_code, in_date, out_date,
                  argMax(l1_name, l1_code) AS ind_name,
                  argMax(l1_code, l1_code) AS ind_code
           FROM sw_industry_members
           GROUP BY ts_code, in_date, out_date) sw
       ON p.ts_code=sw.ts_code
      AND toDate(sw.in_date) <= toDate(p.trade_date)
      AND (sw.out_date IS NULL
           OR toString(sw.out_date) IN ('', '1970-01-01', '0000-00-00')
           OR toDate(sw.out_date) >= toDate(p.trade_date))
LEFT JOIN (SELECT trade_date,
                  CAST(close AS DOUBLE) AS bm_close,
                  CAST(open AS DOUBLE) AS bm_open
           FROM index_daily WHERE ts_code = '{BENCHMARK_INDEX}') bm ON p.trade_date=bm.trade_date
WHERE p.trade_date>='{start_date}' AND p.trade_date<='{end_date}'{stock_filter}
ORDER BY p.ts_code, p.trade_date"""

    @staticmethod
    def _is_financial_factor(duckdb_expr: str) -> bool:
        """判断 DuckDB 表达式是否引用财务季频字段（需要 forward-fill）。"""
        # 提取表达式中所有可能的字段名（字母/数字/下划线组成的 token）
        tokens = set(re.findall(r'[a-zA-Z_]\w*', duckdb_expr))
        # 过滤掉 SQL 关键字和 OHLCV 基础字段
        skip = {'over', 'partition', 'by', 'order', 'rows', 'between',
                'and', 'preceding', 'current', 'row', 'from', 'where',
                'select', 'as', 'on', 'lag', 'lead', 'avg', 'sum',
                'stddev', 'std', 'min', 'max', 'count', 'abs',
                'cast', 'null', 'not', 'is', 'in', 'case', 'when',
                'then', 'else', 'end', 'desc', 'asc', 'nullif',
                'coalesce', 'round', 'floor', 'ceil', 'ln', 'log',
                'exp', 'power', 'sqrt', 'sign', 'ref'}
        skip |= {'open', 'high', 'low', 'close', 'volume', 'vol', 'amount',
                 'ts_code', 'trade_date', 'adj_factor', 'vwap', 'returns'}
        tokens = tokens - skip
        # 如果有 token 命中 FINANCIAL_FIELDS 或 EXTRA_FINANCIAL_TABLES，则为财务因子
        return bool(tokens & (FINANCIAL_FIELDS | set(EXTRA_FINANCIAL_TABLES.keys())))

    def _try_duckdb_financial(self, name: str, expr: str,
                                start_date: str, end_date: str,
                                stocks: Optional[List[str]] = None,
                                duckdb_expr: Optional[str] = None) -> Optional[pd.DataFrame]:
        """
        DuckDB 计算财务因子路径。

        财务数据在 ClickHouse 中是季度频率（financial_indicators 表，以 ann_date 为准）。
        需要：
          1. 从 ClickHouse 拉取原始财务数据
          2. 用 DuckDB 向前填充（forward-fill）到日频
          3. 应用因子表达式计算

        Args:
            name: 因子名
            expr: Qlib 表达式（来自 YAML 的 expression.qlib）
            duckdb_expr: DuckDB 表达式（来自 YAML 的 expression.duckdb，优先使用）
            start_date/end_date: 日期范围
            stocks: 可选股票列表
        """
        try:
            import duckdb
            from qlworks.data import QuantDataAPI
        except ImportError:
            return None

        # 优先使用 YAML 中定义的 duckdb 表达式，否则从 Qlib 表达式转换
        ds = duckdb_expr or self._qlib_to_duckdb(expr)
        if ds is None:
            return None
        if _has_mixed_daily_financial_fields(ds):
            logger.info(
                f"[财务] {name} 为量价+财务混合表达式，"
                f"跳过财务 DuckDB 并回退 Qlib: {ds}"
            )
            return None
        if re.search(r"\b(?:Gt|Lt|Ge|Le|Eq|And|Or|EMA)\s*\(", str(ds), re.IGNORECASE):
            logger.info(
                f"[财务] {name} 含 DuckDB 不支持的比较/逻辑算子，"
                f"跳过 DuckDB 并回退 Qlib: {ds}"
            )
            return None
        # 财务 forward-fill 的 arg_max / WHERE 无法容纳窗口函数，
        # 含滚动/滞后算子的财务表达式直接回退 Qlib。
        if _has_window_sql(ds) or _has_qlib_window_op(expr):
            logger.info(
                f"[财务] {name} 含滚动/滞后窗口函数，"
                f"跳过财务 DuckDB 并回退 Qlib: {ds}"
            )
            return None
        if _has_nested_window_sql(ds):
            return None

        sd = start_date
        ed = end_date
        lookback_start = (
            pd.Timestamp(sd) - pd.DateOffset(years=2)
        ).strftime("%Y-%m-%d")
        logger.info(f"[财务] DuckDB forward-fill 计算 {name}: {ds}")

        api = QuantDataAPI()

        # 1. 从 ClickHouse 查询 financial_indicators 原始数据
        fin_sql = f"""SELECT ts_code, ann_date, {', '.join(sorted(FINANCIAL_FIELDS))}
FROM financial_indicators
WHERE ann_date >= '{lookback_start}' AND ann_date <= '{ed}'"""
        if stocks:
            ts_list = ", ".join(f"'{c}'" for c in stocks)
            fin_sql += f" AND ts_code IN ({ts_list})"
        fin_sql += " ORDER BY ts_code, ann_date"

        try:
            fin_raw = api.query(fin_sql)
        except Exception as e:
            logger.warning(f"[财务] {name} financial_indicators 查询失败: {e}")
            return None
        if fin_raw.empty:
            logger.warning(f"[财务] {name}: financial_indicators 无数据")
            return None
        fin_raw["ann_date"] = pd.to_datetime(fin_raw["ann_date"])
        # ClickHouse Decimal 列需要转为 float64，否则 DuckDB 注册时可能溢出
        dec_cols = [c for c in fin_raw.columns if c not in ('ts_code', 'ann_date', 'end_date')]
        for c in dec_cols:
            if fin_raw[c].dtype in (object,):
                fin_raw[c] = pd.to_numeric(fin_raw[c], errors='coerce').astype('float32')
            elif 'decimal' in str(fin_raw[c].dtype).lower():
                fin_raw[c] = fin_raw[c].astype('float32')
        # 1.5 从 EXTRA_FINANCIAL_TABLES 补充字段（cashflow_statement, income_statement 等）
        extra_cols = []
        for field_name, (table_name, col_name, date_col) in EXTRA_FINANCIAL_TABLES.items():
            try:
                extra_sql = f"""SELECT ts_code, {date_col} AS ann_date, {col_name} AS {field_name}
FROM {table_name}
WHERE {date_col} >= '{lookback_start}' AND {date_col} <= '{ed}'"""
                if stocks:
                    ts_list = ", ".join(f"'{c}'" for c in stocks)
                    extra_sql += f" AND ts_code IN ({ts_list})"
                extra_sql += f" ORDER BY ts_code, {date_col}"
                extra_df = api.query(extra_sql)
                if not extra_df.empty:
                    extra_df["ann_date"] = pd.to_datetime(extra_df["ann_date"])
                    for c in extra_df.columns:
                        if c not in ('ts_code', 'ann_date'):
                            extra_df[c] = pd.to_numeric(extra_df[c], errors='coerce').astype('float32')
                    # 按 ts_code + ann_date 合并到 fin_raw
                    fin_raw = fin_raw.merge(
                        extra_df,
                        on=["ts_code", "ann_date"],
                        how="outer",
                        suffixes=("", "_extra"),
                    )
                    # 清除多余的 _extra 列
                    for c in list(fin_raw.columns):
                        if c.endswith("_extra"):
                            del fin_raw[c]
                    extra_cols.append(field_name)
                    logger.info(f"[财务] 已补充 {field_name} 来自 {table_name}.{col_name}: {len(extra_df)} 行")
            except Exception as e:
                logger.warning(f"[财务] {field_name} 从 {table_name} 查询失败: {e}")

        # 保留 null，由 forward-fill 跳过缺失观测，避免把财务缺失错误填成 0。
        fin_raw = (
            fin_raw.sort_values(["ts_code", "ann_date"])
            .drop_duplicates(subset=["ts_code", "ann_date"], keep="last")
            .reset_index(drop=True)
        )

        # 2. 获取交易日历
        cal_sql = f"SELECT DISTINCT trade_date FROM daily_prices WHERE trade_date >= '{sd}' AND trade_date <= '{ed}' ORDER BY trade_date"
        calendar = api.query(cal_sql)
        if calendar.empty:
            return None
        calendar["trade_date"] = pd.to_datetime(calendar["trade_date"])

        # 3. 获取股票列表
        if stocks:
            stock_list = stocks
        else:
            stk_df = fin_raw[["ts_code"]].drop_duplicates()
            stock_list = stk_df["ts_code"].tolist()

        # 4. 在 DuckDB 中 forward-fill 并计算因子
        conn = duckdb.connect()
        conn.register("_fin", fin_raw)
        conn.register("_cal", calendar)

        try:
            # forward-fill: 对每个股票 × 每天，取最近一次公告的财务数据
            # 注意：ClickHouse Decimal 类型在 DuckDB 中可能溢出，先 CAST 为 DOUBLE
            # 先用简单字段尝试（适用于 roe, roa 等单字段因子）
            ff_sql = f"""
            WITH
            stocks AS (
                SELECT DISTINCT ts_code FROM _fin
            ),
            ff AS (
                SELECT
                    s.ts_code,
                    c.trade_date,
                    arg_max(({ds}), fi.ann_date)
                        FILTER (WHERE ({ds}) IS NOT NULL) AS value
                FROM stocks s
                CROSS JOIN _cal c
                LEFT JOIN _fin fi
                    ON s.ts_code = fi.ts_code
                    AND fi.ann_date <= c.trade_date
                GROUP BY s.ts_code, c.trade_date
            )
            SELECT ts_code, trade_date, value
            FROM ff
            WHERE value IS NOT NULL AND NOT isnan(value)
            ORDER BY ts_code, trade_date
            """
            result = conn.execute(ff_sql).df()
        except Exception as e:
            # 如果简单字段失败（如复合表达式 ocf/net_profit、含窗口函数等），
            # 尝试先 forward-fill 所有原始字段，再在每日结果上应用表达式
            logger.info(f"[财务] {name} 简单字段 failed, 尝试全字段 forward-fill: {e}")
            try:
                ff_fields = sorted(set(FINANCIAL_FIELDS) | set(EXTRA_FINANCIAL_TABLES.keys()))
                ff_all_sql = f"""
                WITH
                stocks AS (SELECT DISTINCT ts_code FROM _fin),
                calendar AS (SELECT trade_date FROM _cal),
                ff_all AS (
                    SELECT
                        s.ts_code,
                        c.trade_date,
                        {', '.join(
                            f'arg_max(fi.{f}, fi.ann_date) FILTER (WHERE fi.{f} IS NOT NULL) AS {f}'
                            for f in ff_fields
                        )}
                    FROM stocks s
                    CROSS JOIN calendar c
                    LEFT JOIN _fin fi
                        ON s.ts_code = fi.ts_code
                        AND fi.ann_date <= c.trade_date
                    GROUP BY s.ts_code, c.trade_date
                )
                SELECT ts_code, trade_date, {ds} AS value
                FROM ff_all
                WHERE {ds} IS NOT NULL AND NOT isnan({ds})
                ORDER BY ts_code, trade_date
                """
                result = conn.execute(ff_all_sql).df()
            except Exception as e2:
                # 如果全字段 forward-fill 仍失败，且表达式含 LAG（如 stk_holdernumber / lag(stk_holdernumber, 20) - 1），
                # 用两步法：先 forward-fill 所有字段，再在外层应用 LAG 窗口函数
                if 'lag(' in ds.lower():
                    logger.info(f"[财务] {name} 包含 LAG 窗口函数，尝试两步 forward-fill: {e2}")
                    try:
                        ff_fields = sorted(set(FINANCIAL_FIELDS) | set(EXTRA_FINANCIAL_TABLES.keys()))
                        ff_base_sql = f"""
                        WITH
                        stocks AS (SELECT DISTINCT ts_code FROM _fin),
                        calendar AS (SELECT trade_date FROM _cal),
                        ff_all AS (
                            SELECT
                                s.ts_code,
                                c.trade_date,
                                {', '.join(
                                    f'arg_max(fi.{f}, fi.ann_date) FILTER (WHERE fi.{f} IS NOT NULL) AS {f}'
                                    for f in ff_fields
                                )}
                            FROM stocks s
                            CROSS JOIN calendar c
                            LEFT JOIN _fin fi
                                ON s.ts_code = fi.ts_code
                                AND fi.ann_date <= c.trade_date
                            GROUP BY s.ts_code, c.trade_date
                        ),
                        calc AS (
                            SELECT ts_code, trade_date, {ds} AS value
                            FROM ff_all
                        )
                        SELECT ts_code, trade_date, value
                        FROM calc
                        WHERE value IS NOT NULL AND NOT isnan(value)
                        ORDER BY ts_code, trade_date
                        """
                        result = conn.execute(ff_base_sql).df()
                    except Exception as e3:
                        logger.warning(f"[财务] {name} 两步 forward-fill 也失败: {e3}")
                        conn.close()
                        return None
                else:
                    logger.warning(f"[财务] {name} 全字段 forward-fill 也失败: {e2}")
                    conn.close()
                    return None

        conn.close()

        if result.empty:
            logger.warning(f"[财务] {name} forward-fill 后无有效数据")
            return None

        result["trade_date"] = pd.to_datetime(result["trade_date"])
        result = result.set_index(["ts_code", "trade_date"])
        result.index.names = ["instrument", "datetime"]
        result = _sanitize_values(result, "value")
        result = result.astype({"value": "float32"})
        result = result.sort_index()

        logger.info(f"[财务] DuckDB {name}: {len(result)} 行 (forward-fill)")
        return result

    def _compute(self, name, expr, start_date=None, end_date=None, stocks=None,
                 duckdb_expr=None, compute_backend: str = "auto", ast_json: str = ""):
        """计算因子（DuckDB 价格指标路径 → DuckDB 财务路径 → Qlib 兜底）。"""
        sd = start_date or self.config.start_time
        ed = end_date or self.config.end_time

        if compute_backend not in {"auto", "duckdb", "qlib", "grammar", "native"}:
            raise ValueError(f"不支持的 compute_backend: {compute_backend}")
        # native 是 grammar 后端的对外别名：两者同为自研 AST 求值器
        if compute_backend == "native":
            compute_backend = "grammar"

        # 显式 grammar：口径与快筛/lite_eval 完全同源（实测与 qlib 秩相关 1.0000）。
        # 只在明确需要时启用——单条求值比 qlib 慢，批量请用 batch_via_grammar。
        if compute_backend == "grammar":
            logger.info(f"[计算] {name} 显式指定 backend=grammar")
            df = self._try_grammar(name, expr, sd, ed, stocks, ast_json=ast_json)
            if df is not None:
                return df
            raise RuntimeError(f"无法用 grammar 计算因子 {name}: {expr}")

        if compute_backend == "qlib":
            logger.info(f"[计算] {name} 显式指定 backend=qlib")
            df = self._try_qlib(name, expr, sd, ed, stocks)
            if df is not None:
                return df
            raise RuntimeError(f"无法用 Qlib 计算因子 {name}: {expr}")

        # 检查是否强制使用 Qlib
        force_qlib = os.environ.get("FORCE_QLIB", "false").lower() == "true"
        # 占位 DuckDB 表达式会在 ClickHouse 全量取数后才报 Binder Error，
        # 对 202 个 GTJA 因子是纯粹的重复开销，直接走 Qlib。
        if duckdb_expr and "暂未实现" in str(duckdb_expr):
            force_qlib = True
        if _has_mixed_daily_financial_fields(expr) or _has_mixed_daily_financial_fields(duckdb_expr):
            logger.info(
                f"[计算] {name} 含量价+财务混合字段，"
                f"跳过 DuckDB 并回退 Qlib"
            )
            force_qlib = True
        if compute_backend != "duckdb" and force_qlib:
            logger.info(f"[计算] {name} 强制使用 Qlib (FORCE_QLIB=true)")
            df = self._try_qlib(name, expr, sd, ed, stocks)
            if df is not None:
                return df
            # [修复] 混合量价+财务字段会强走 Qlib，但表达式若含 Qlib 未注册的
            # 原生算子（SafeDiv/DecayLinear/Beta 等），Qlib 兜底必然失败；
            # 此前在这里直接 raise，导致这类候选在 to_warehouse 循环里永远算不出来。
            # 注意不能只用 _requires_native_backend 判定：SafeDiv 被标为
            # duckdb_support="translate"，native_only 会漏判，但 Qlib 同样没有注册它。
            # 失败路径上直接试 grammar 直通（语义与快筛同源），再兜底报错。
            df = self._try_grammar(name, expr, sd, ed, stocks, ast_json=ast_json)
            if df is not None:
                logger.info(f"[计算] {name} Qlib 失败后回退 grammar 直通")
                return df
            raise RuntimeError(f"无法计算因子 {name}: {expr}")

        if compute_backend in {"auto", "duckdb"} and not force_qlib:
            # [Bloomberg Data Pipeline] 第 1 层：DuckDB + daily_prices/daily_indicators
            # 覆盖量价因子 + 估值/市值类因子（pe_ttm, pb, circ_mv 等）
            df = self._try_duckdb(name, expr, sd, ed, stocks, duckdb_expr=duckdb_expr)
            if df is not None and not FactorStore._is_degenerate(df):
                return df
            if df is not None:
                logger.warning(f"[计算] {name} DuckDB 结果退化（全零/常数），回退到 Qlib...")

            # [AQR] 第 2 层：DuckDB + financial_indicators forward-fill
            # 覆盖财务因子（roe, eps, netprofit_yoy 等）
            ds = duckdb_expr or self._qlib_to_duckdb(expr)
            if ds is not None and self._is_financial_factor(ds):
                df = self._try_duckdb_financial(name, expr, sd, ed, stocks, duckdb_expr)
                if df is not None and not FactorStore._is_degenerate(df):
                    return df
                if df is not None:
                    logger.warning(f"[计算] {name} DuckDB 财务结果退化，回退到 Qlib...")
        # 第 2.5 层：原生后端（grammar 直通）——只在表达式含"原生独有算子"时启用。
        # 截面算子（CSRank/CSZScore/CSGroup*）、SafeDiv 等 Qlib 表达式层无法表达的
        # 算子，此前在 auto 链里无处可去会直接失败；这里按 OperatorSpec 判定后
        # 交给 grammar，语义与快筛完全同源。常规量价因子仍不走这条（单条更慢）。
        if self._requires_native_backend(expr):
            df = self._try_grammar(name, expr, sd, ed, stocks, ast_json=ast_json)
            if df is not None:
                logger.info(f"[计算] {name} 含原生独有算子，走 grammar 直通")
                return df
        # 注意：常规表达式【不】接 grammar 直通。单条走 grammar 要重拉原始字段，
        # 实测比 qlib 慢（Corr 仅 0.17×，见 verify_store_grammar.py），
        # 接进主路径等于给含 Corr 的因子加 6 倍负优化。
        # 需要 grammar 口径时用 batch_via_grammar（共享面板，10 条约 3× 加速），
        # 或显式 compute_backend="grammar" / "native"。
        # 第 3 层：Qlib 兜底（最慢但最全）
        df = self._try_qlib(name, expr, sd, ed, stocks)
        if df is not None:
            return df
        raise RuntimeError(f"无法计算因子 {name}: {expr}")

    def _try_grammar(self, name, expr, start_date=None, end_date=None, stocks=None,
                     ast_json: str = ""):
        """用 mining.grammar 的宽表引擎求值（挖掘表达式直通通道）。

        为什么加这一层，而不是扩展 _qlib_to_duckdb：
            Corr / IdxMax / Slope / Rank 这类算子翻成 DuckDB 窗口函数，
            实际得写相关子查询，正确性无法逐点校验；而 grammar 已经在
            scripts/mining/verify_new_ops.py 里与 qlib 对齐过
            （IdxMax/IdxMin 差值 0.00e+00，EMA 相对误差 3e-6 量级），
            复用它等于把"快筛口径 == 深评口径"钉死，而不是两套实现各算各的。

        何时真正生效：
            仅当表达式能被 grammar 解析、字段都在字段注册表里、
            且 _qlib_to_duckdb 翻不了（翻得了走 DuckDB 更快）时才进来，
            判定本身是毫秒级，对既有因子无额外开销。

        出参:
            (instrument, datetime) MultiIndex DataFrame（列 value，float32），
            无法处理时返回 None 交由上一层兜底。
        """
        try:
            from qlworks.mining import grammar as G
            import qlib
            from qlib.config import REG_CN
            from qlib.data import D
            from qlworks.config import QLIB_DATA_DIR
        except ImportError:
            return None
        node = None
        # AST 快照优先（权威定义）；缺快照或快照损坏时才回退解析 expr_qlib 文本
        if ast_json:
            try:
                node = G.ast_from_json(ast_json)
            except Exception:
                node = None
        if node is None:
            if not expr:
                return None
            try:
                node = G.parse(str(expr))
            except Exception:
                return None
        fields = sorted(G.fields_of(node))
        if not fields:
            return None
        # 原生独有算子（CSRank/CSGroup* 等）本就必须走 grammar：跳过 _qlib_to_duckdb 提前退出
        try:
            from qlworks.mining import expression_adapters as EA
            native_only = EA.AdapterRegistry().native_only(node)
        except Exception:
            native_only = False
        # 能被翻译成 DuckDB SQL 且非原生独有的表达式不必走这里（那条路更快）
        if not native_only:
            try:
                if self._qlib_to_duckdb(str(expr)) is not None:
                    return None
            except Exception:
                pass
        # grammar 只认字段注册表里的字段；CH: 前缀等 ClickHouse 表达式不适用。
        # 截面算子需要行业编码等类别字段，故把可用类别字段一并并入白名单。
        try:
            known = set(G.numeric_fields())
            reg = G.load_registry()
            known |= {
                name for name, meta in reg.items()
                if meta.is_categorical and meta.available
            }
        except Exception:
            known = set()
        if known and any(f not in known for f in fields):
            return None

        sd = start_date or self.config.start_time
        ed = end_date or self.config.end_time
        try:
            if not self._qlib_inited:
                qlib.init(provider_uri=str(QLIB_DATA_DIR), region=REG_CN,
                          joblib_backend="threading", maxtasksperchild=1)
                self._qlib_inited = True
            from qlib.config import C as _QC
            _QC.dataloader_workers = 0
            _QC.joblib_backend = "threading"
            _QC.maxtasksperchild = 1
        except Exception:
            pass

        pool = stocks or resolve_instrument_codes(INSTRUMENTS)
        if not pool:
            return None
        # 预热：优先按已解析 AST 的静态回看推断（含自然日折算与 30 天日历余量）
        try:
            warm_days = self._warmup_days_for([G.to_qlib(node)])
        except Exception:
            warm_days = self._warmup_days_for([expr])
        warm = (pd.Timestamp(sd) - pd.Timedelta(days=warm_days)).strftime("%Y-%m-%d")
        parts = []
        for i in range(0, len(pool), 500):
            batch = pool[i:i + 500]
            try:
                raw = D.features(batch, fields, warm, ed)
            except Exception:
                continue
            if raw is None or raw.empty:
                continue
            if isinstance(raw.columns, pd.MultiIndex):
                raw.columns = [c[0] for c in raw.columns]
            panel = {}
            for f in fields:
                if f not in raw.columns:
                    break
                try:
                    panel[f] = raw[f].unstack("instrument")
                except Exception:
                    break
            if len(panel) != len(fields):
                continue
            try:
                wide = G.evaluate(node, panel)
            except Exception:
                continue
            wide = wide.loc[wide.index >= pd.Timestamp(sd)]
            if wide.empty:
                continue
            parts.append(G.to_series(wide))
        if not parts:
            return None
        ser = pd.concat(parts).sort_index()
        df = ser.to_frame("value")
        df = _sanitize_values(df, "value")
        return df.sort_index().astype({"value": "float32"})

    def batch_via_grammar(self, factors, start_date=None, end_date=None,
                          stocks=None, warmup_days: int = 700):
        """批量共享面板求值——grammar 直通的正确用法。

        单条走 grammar 反而更慢：每条都要重新 D.features 拉原始字段，
        实测 Corr 只有 qlib 的 0.16×（见 scripts/mining/verify_store_grammar.py）。
        批量才摊得开：一次把全部表达式用到的字段拉齐，之后每条只做内存向量化。

        入参:
            factors: [(name, expr), ...]，expr 为 grammar/qlib 语法
            warmup_days: 预热自然日数（覆盖最长 250 交易日窗口 + 季频滞后）

        出参:
            {name: (instrument, datetime) MultiIndex DataFrame(列 value, float32)}
            无法解析或字段不在注册表的表达式不出现在返回值里（不抛异常，
            由调用方决定是否回落到 _compute 的单条路径）。
        """
        try:
            from qlworks.mining import grammar as G
            import qlib
            from qlib.config import REG_CN
            from qlib.data import D
            from qlworks.config import QLIB_DATA_DIR
        except ImportError:
            return {}
        if not factors:
            return {}

        sd = start_date or self.config.start_time
        ed = end_date or self.config.end_time

        nodes, need_fields = {}, set()
        try:
            known = set(G.numeric_fields())
        except Exception:
            known = set()
        for name, expr in factors:
            try:
                node = G.parse(str(expr))
                flds = set(G.fields_of(node))
            except Exception:
                continue
            if not flds:
                continue
            if known and not flds.issubset(known):
                continue
            nodes[name] = node
            need_fields |= flds
        if not nodes:
            return {}

        try:
            if not self._qlib_inited:
                qlib.init(provider_uri=str(QLIB_DATA_DIR), region=REG_CN,
                          joblib_backend="threading", maxtasksperchild=1)
                self._qlib_inited = True
            from qlib.config import C as _QC
            _QC.dataloader_workers = 0
            _QC.joblib_backend = "threading"
            _QC.maxtasksperchild = 1
        except Exception:
            pass

        pool = stocks or resolve_instrument_codes(INSTRUMENTS)
        if not pool:
            return {}
        fields = sorted(need_fields)
        # 预热按本批全部表达式的最长回看推断，而不是固定值：
        # 窗口嵌套 (Mean(Mean(x,20),20)) 与季频公告滞后都会拉长需求。
        warmup_days = max(
            int(warmup_days or 0), self._warmup_days_for([str(e) for _, e in factors])
        )
        warm = (pd.Timestamp(sd) - pd.Timedelta(days=warmup_days)).strftime("%Y-%m-%d")

        # 分块累加：每块的宽表算完立即转长表，避免同时驻留全部股票的宽表
        acc = {name: [] for name in nodes}
        for i in range(0, len(pool), 500):
            batch = pool[i:i + 500]
            try:
                raw = D.features(batch, fields, warm, ed)
            except Exception:
                continue
            if raw is None or raw.empty:
                continue
            if isinstance(raw.columns, pd.MultiIndex):
                raw.columns = [c[0] for c in raw.columns]
            panel = {}
            for f in fields:
                if f not in raw.columns:
                    break
                try:
                    panel[f] = raw[f].unstack("instrument")
                except Exception:
                    break
            if len(panel) != len(fields):
                continue
            for name, node in nodes.items():
                try:
                    wide = G.evaluate(node, panel)
                except Exception:
                    continue
                wide = wide.loc[wide.index >= pd.Timestamp(sd)]
                if wide.empty:
                    continue
                acc[name].append(G.to_series(wide))

        out = {}
        for name, parts in acc.items():
            if not parts:
                continue
            df = pd.concat(parts).sort_index().to_frame("value")
            df = _sanitize_values(df, "value")
            out[name] = df.sort_index().astype({"value": "float32"})
        logger.info(f"[批量grammar] {len(out)}/{len(factors)} 条求值成功，"
                    f"共享 {len(fields)} 个字段")
        return out

    @staticmethod
    def _detect_suspension(df: pd.DataFrame) -> pd.Series:
        """根据 volume 判断是否停牌（返回 boolean Series）。"""
        if df is None or df.empty:
            return pd.Series(dtype=bool)
        vol = df.get("volume", df.get("vol", None))
        if vol is None:
            return pd.Series(False, index=df.index)
        vol = pd.to_numeric(vol, errors="coerce").fillna(0)
        return vol == 0

    @staticmethod
    def _warmup_days_for(exprs, default: int = 700) -> int:
        """按表达式的最长回看推断预热自然日数。

        入参:
            exprs: qlib/grammar 表达式文本序列；无法解析的条目跳过。
            default: 全部无法解析时的兜底值（沿用历史 700 自然日）。
        出参:
            预热自然日数 = max(各表达式回看折算天数) + 30 天日历余量。
        说明:
            回看由 AST 静态推断：窗口算子累加、Ref 按符号、季频字段加公告滞后。
            旧实现固定 700 天，嵌套窗口会低估、深窗口会做无用功。
        注意:
            ClickHouse 片段等非本语言表达式解析失败时直接跳过，不抛异常。
        """
        try:
            from qlworks.mining import grammar as G
        except ImportError:
            return default
        best = 0
        for expr in exprs or []:
            try:
                node = G.parse(str(expr))
                best = max(best, int(G.back_rolling_days(node)))
            except Exception:
                continue
        return best + 30 if best > 0 else default

    def _requires_native_backend(self, expr: str) -> bool:
        """表达式是否含"只有原生后端能算"的算子（截面算子等）。

        入参:
            expr: 表达式文本。
        出参:
            True 表示 DuckDB/Qlib 都无法表达，必须走 grammar 直通。
        说明:
            与 AdapterRegistry 使用同一判定（OperatorSpec.duckdb_support /
            qlib_supported），避免第三份算子能力名单。
        """
        try:
            from qlworks.mining import expression_adapters as EA
            from qlworks.mining import grammar as G
        except ImportError:
            return False
        try:
            return bool(EA.AdapterRegistry().native_only(G.parse(str(expr))))
        except Exception:
            return False

    @staticmethod
    def _is_degenerate(df: pd.DataFrame) -> bool:
        """检测因子计算结果是否退化（全零/常数）。
        
        当 ClickHouse 字段不存在或全部为 NULL 时，DuckDB 计算可能返回全零，
        此时应回退到 Qlib。
        """
        if df is None or df.empty:
            return True
        v = df["value"]
        if len(v) < 10:
            return False  # 样本太少，无法判断
        # 检查是否全零（或 99%+ 零）
        zero_ratio = (v == 0).sum() / len(v) if hasattr(v, '__len__') else 0
        if zero_ratio > 0.99:
            return True
        # 检查是否常数（std=0）
        std_val = v.std()
        if pd.isna(std_val) or std_val < 1e-12:
            return True
        return False

    _industry_cache: Optional[pd.DataFrame] = None

    def _register_industry(self, conn) -> bool:
        """将行业数据注册到 DuckDB 连接（缓存，仅查询一次）。"""
        if FactorStore._industry_cache is None:
            try:
                from qlworks.data import QuantDataAPI
                api = QuantDataAPI()
                ind = api.query("""
                    SELECT ts_code, l1_code AS sw_l1, l1_name AS sw_l1_name
                    FROM sw_industry_members
                """)
                if not ind.empty:
                    FactorStore._industry_cache = ind
            except Exception:
                return False
        if FactorStore._industry_cache is not None:
            conn.register("_sw_industry", FactorStore._industry_cache)
            return True
        return False

    def _try_duckdb(self, name, expr, start_date=None, end_date=None, stocks=None, duckdb_expr=None):
        try:
            import duckdb
            from qlworks.data import QuantDataAPI
        except ImportError:
            return None

        sd = start_date or self.config.start_time
        ed = end_date or self.config.end_time
        ds = duckdb_expr or FactorStore._qlib_to_duckdb(expr)
        if ds is None:
            return None
        if _has_mixed_daily_financial_fields(ds):
            return None
        # 纯财务表达式日频表无对应列，交给财务 forward-fill 路径，避免无谓的
        # ClickHouse 日频取数 + Binder Error。
        if _is_financial_expression(ds):
            return None
        if _has_nested_window_sql(ds):
            return None
        if re.search(r"\b(?:Gt|Lt|Ge|Le|Eq|And|Or|EMA)\s*\(", str(ds), re.IGNORECASE):
            return None

        api = QuantDataAPI()
        chunks = FactorStore._chunk_dates(sd, ed)
        logger.info(f"[计算] DuckDB {name}: {len(chunks)} chunks ({sd} ~ {ed})")

        # 分块仅用于分批查询 ClickHouse（避免单次查询超时）；
        # 计算在所有分块拼接后的完整时间序列上一次性完成，保证滚动窗口跨年续接。
        all_raw = []
        for ck_s, ck_e in chunks:
            sql = self._build_adj_sql(ck_s, ck_e, stocks)
            try:
                raw = api.query(sql)
            except Exception:
                logger.warning(f"  chunk {ck_s}~{ck_e} 查询失败, 跳过")
                continue
            if raw.empty:
                continue
            all_raw.append(raw)

        if not all_raw:
            return None
        raw = pd.concat(all_raw, ignore_index=True)

        conn = duckdb.connect()
        conn.register("_raw", raw)
        self._register_industry(conn)
        try:
            if ds.strip().upper().startswith("WITH"):
                # CTE 表达式：直接执行完整 SQL（里面自己引用 _raw）
                part = conn.execute(ds).df()
            else:
                part = conn.execute(
                    f"SELECT ts_code, trade_date, {ds} AS value FROM _raw "
                    f"WHERE ts_code IS NOT NULL AND trade_date IS NOT NULL "
                    f"ORDER BY ts_code, trade_date"
                ).df()
        except Exception as e:
            logger.warning(f"  计算失败: {e}")
            conn.close()
            return None
        conn.close()

        if part.empty:
            return None
        part = part.dropna(subset=["value"])
        if part.empty:
            return None

        r = part
        r["trade_date"] = pd.to_datetime(r["trade_date"])
        r = r.set_index(["ts_code", "trade_date"])
        r.index.names = ["instrument", "datetime"]
        # [安全网] 处理 Inf/NaN/float32 溢出
        r = _sanitize_values(r, "value")
        r = r.astype({"value": "float32"})
        r = r.sort_index()

        logger.info(f"[计算] DuckDB {name}: {len(r)} 行")
        return r

    @staticmethod
    def _qlib_to_duckdb(expr):
        if not expr:
            return None
        if _has_mixed_daily_financial_fields(expr):
            return None
        # 财务字段走 forward-fill，表达式含滚动/滞后算子时窗口函数无法在
        # arg_max/WHERE 中求值（Binder Error），直接回退 Qlib。
        if _is_financial_expression(expr) and _has_qlib_window_op(expr):
            return None
        e = expr.strip()

        # 负偏移表示未来数据；SQL 路径此前用 abs 吞掉符号，会静默把
        # Ref($x,-5)/Delta($x,-5) 变成滞后项。存在负偏移时直接回退 Qlib。
        if re.search(r"(?<![A-Za-z_])(?:Ref|Delta)\(\s*\$\w+\s*,\s*-\s*\d+\s*\)", e):
            return None

        def _r(m):
            f = m.group(1).lstrip("$")
            off = int(m.group(2))
            return f"LAG({f},{off}) OVER (PARTITION BY ts_code ORDER BY trade_date)"

        e = re.sub(r"(?<![A-Za-z_])Ref\(\s*(\$\w+)\s*,\s*(\d+)\s*\)", _r, e)

        def _m(m):
            f = m.group(1).lstrip("$")
            n = int(m.group(2))
            return f"AVG({f}) OVER (PARTITION BY ts_code ORDER BY trade_date ROWS BETWEEN {n-1} PRECEDING AND CURRENT ROW)"

        e = re.sub(r"(?<![A-Za-z_])Mean\((\$\w+),\s*(\d+)\)", _m, e)

        def _s(m):
            f = m.group(1).lstrip("$")
            n = int(m.group(2))
            return f"STDDEV({f}) OVER (PARTITION BY ts_code ORDER BY trade_date ROWS BETWEEN {n-1} PRECEDING AND CURRENT ROW)"

        e = re.sub(r"(?<![A-Za-z_])Std\((\$\w+),\s*(\d+)\)", _s, e)

        def _minmax(m, func):
            f = m.group(1).lstrip("$")
            n = int(m.group(2))
            return f"{func}({f}) OVER (PARTITION BY ts_code ORDER BY trade_date ROWS BETWEEN {n-1} PRECEDING AND CURRENT ROW)"

        e = re.sub(r"(?<![A-Za-z_])Min\((\$\w+),\s*(\d+)\)", lambda m: _minmax(m, "MIN"), e)
        e = re.sub(r"(?<![A-Za-z_])Max\((\$\w+),\s*(\d+)\)", lambda m: _minmax(m, "MAX"), e)
        e = re.sub(r"(?<![A-Za-z_])Sum\((\$\w+),\s*(\d+)\)", lambda m: _minmax(m, "SUM"), e)
        e = re.sub(r"(?<![A-Za-z_])Ts_Max\((\$\w+),\s*(\d+)\)", lambda m: _minmax(m, "MAX"), e)

        # Delta($field, N) -> field - LAG(field, N) OVER (...)
        def _delta(m):
            f = m.group(1).lstrip("$")
            off = int(m.group(2))
            return f"{f} - LAG({f},{off}) OVER (PARTITION BY ts_code ORDER BY trade_date)"

        e = re.sub(r"(?<![A-Za-z_])Delta\(\s*(\$\w+)\s*,\s*(\d+)\s*\)", _delta, e)

        # If(cond, then, else) -> CASE WHEN cond THEN then ELSE else END
        e = re.sub(r"(?<![A-Za-z_])If\((.+?),\s*(.+?),\s*(.+?)\)", r"CASE WHEN \1 THEN \2 ELSE \3 END", e)
        # 注意：Greater/Less 在 Qlib 里是逐元素取大/取小（等价 np.maximum/np.minimum），
        # 不是布尔比较（布尔比较是 Gt/Lt）。这里不做 SQL 翻译，交给下方白名单回退 Qlib。
        # Abs($field) -> ABS(field)
        e = re.sub(r"(?<![A-Za-z_])Abs\((\$\w+)\)", r"ABS(\1)", e)
        # Sign($field) -> SIGN(field)
        e = re.sub(r"(?<![A-Za-z_])Sign\((\$\w+)\)", r"SIGN(\1)", e)

        # 转换 Log($field) → ln(nullif(field, 0)) 防止 log(0) 报错
        # 旧实现未拦负值：DuckDB ln(负数) 与 Qlib 的 NaN/异常口径不一致，且空值处理
        # 也不同。为保持与深评同口径，Log 一律回退 Qlib（见下方白名单）。
        e = re.sub(r"\$(\w+)", r"\1", e)
        # 如果有 Qlib 特有函数无法翻译为 DuckDB，退回 Qlib
        qlib_specific = ['Mean(', 'Std(', 'Corr(', 'Rank(', 'Ts_Rank(', 'Ts_Max(', 'Ts_Min(', 'Ts_Sum(',
                         'IdxMax(', 'IdxMin(', 'Slope(', 'Resi(', 'Quantile(', 'Decaylinear(', 'Wma(', 'Sma(',
                         'Cov(', 'Std(', 'Skew(', 'Kurt(',
                         'HighDay(', 'LowDay(', 'RegIn(', 'RegBeta(', 'RegResi(',
                         'COUNT(', 'Count(', 'SumIf(', 'SUMIF(',
                         'Sequence(', 'SEQUENCE(', 'FILTER(', 'BANCHMARKINDEX',
                         'Less(', 'Greater(', 'Log(', 'Gt(', 'Lt(', 'Ge(', 'Le(', 'Eq(', 'And(', 'Or(', 'EMA(']
        for kw in qlib_specific:
            if kw.upper() in e.upper():
                return None
        for kw in ["DROP", "DELETE", "INSERT", "UPDATE", "ALTER", "CREATE"]:
            if kw in e.upper():
                return None
        # 结构性校验：嵌套窗口 / 残留未翻译函数 / 未带 OVER 的窗口调用，
        # 这类 SQL 在 DuckDB 单条 SELECT 中必然 Binder Error，直接回退 Qlib。
        if (_has_nested_window_sql(e)
                or _has_untranslated_sql_func(e)
                or _has_window_func_without_over(e)):
            return None
        return e

    def _try_qlib(self, name, expr, start_date=None, end_date=None, stocks=None):
        try:
            import qlib
            from qlib.config import REG_CN
            from qlib.data import D
            from qlworks.config import QLIB_DATA_DIR
        except ImportError:
            return None
        sd = start_date or self.config.start_time
        ed = end_date or self.config.end_time
        try:
            if not self._qlib_inited:
                qlib.init(provider_uri=str(QLIB_DATA_DIR), region=REG_CN,
                          joblib_backend="threading", maxtasksperchild=1)
                self._qlib_inited = True
            # Windows 单线程加速
            from qlib.config import C as _QC
            _QC.dataloader_workers = 0
            _QC.joblib_backend = "threading"
            _QC.maxtasksperchild = 1
        except Exception:
            pass

        pool = stocks
        if not pool:
            pool = resolve_instrument_codes(INSTRUMENTS)
        if not pool:
            return None

        # 按股票分批加载，避免 Qlib multiprocessing 在 Windows 上过慢；
        # 每个批次一次性传入完整区间 [sd, ed] 计算，保证滚动窗口跨年续接。
        batch_size = 500
        all_parts = []
        for i in range(0, len(pool), batch_size):
            batch = pool[i:i + batch_size]
            try:
                df = D.features(batch, [expr], sd, ed)
            except Exception:
                continue
            if df.empty:
                continue
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = [c[0] for c in df.columns]
            df = df.rename(columns={expr: "value"})
            df = df.reset_index()
            df["datetime"] = pd.to_datetime(df["datetime"])
            df["instrument"] = df["instrument"].astype(str)
            df = df.dropna(subset=["value"])
            all_parts.append(df)

        if not all_parts:
            return None
        r = pd.concat(all_parts, ignore_index=True)
        r = r.set_index(["instrument", "datetime"])[["value"]]
        r = _sanitize_values(r, "value")
        r = r.sort_index().astype({"value": "float32"})
        return r

    def _save_cache(self, name, df):
        p = self.cache_dir / f"{name}.parquet"
        _atomic_write_parquet(df, p, compression="zstd")

    def _load_cache(self, name, start_date=None, end_date=None):
        cf = self.cache_dir / f"{name}.parquet"
        if cf.exists():
            df = pd.read_parquet(cf)
            if start_date:
                df = df[df.index.get_level_values("datetime") >= start_date]
            if end_date:
                df = df[df.index.get_level_values("datetime") <= end_date]
            return df
        return None

    # ──────────── 兼容旧接口 ────────────

    def load_multi(self, names, start_date=None, end_date=None):
        """兼容旧接口。"""
        frames = {}
        for name in names:
            try:
                df = self.load(name, "", start_date, end_date)
                if df is not None and not df.empty:
                    frames[name] = df["value"]
            except Exception as e:
                logger.warning(f"load {name} failed: {e}")
        if not frames:
            return pd.DataFrame()
        r = pd.concat(frames, axis=1)
        r.columns = frames.keys()
        return r
