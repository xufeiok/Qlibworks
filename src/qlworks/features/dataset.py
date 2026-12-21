from __future__ import annotations

import os
import sys
from pathlib import Path
from dataclasses import dataclass
import pandas as pd

if __name__ == "__main__":
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../")))

from typing import Dict, List, Optional, Type


from qlworks.features.builder import FeatureBundle
from qlworks.factors.filter_utils import get_stock_pool, filter_codes_post, get_tradeable_filter
from qlworks.pipeline_config import INSTRUMENTS, resolve_instrument_codes


# DuckDB + Parquet 预计算因子到 Qlib 表达式的映射
# 训练时直接用 Qlib 引擎从 .bin 数据求值，和 Parquet 结果一致
FACTOR_CACHE_EXPRESSIONS = {
    "ret_1d": "$close / Ref($close, 1) - 1",
    "ma_5": "Mean($close, 5)",
    "price_position_20": "($close - Min($close, 20)) / (Max($close, 20) - Min($close, 20))",
}

_SCRATCH_EXPR_BATCH_SIZE = 20
_SCRATCH_INSTRUMENT_BATCH_SIZE = 500


def _get_training_scratch_store():
    """获取训练回退因子 scratch 存储实例；初始化失败时降级为原 Qlib 路径。"""
    try:
        from qlworks.evaluation.config import DEFAULT_CONFIG
        from qlworks.evaluation.factor_store import FactorStore

        return FactorStore(DEFAULT_CONFIG)
    except Exception as exc:
        print(f"    [scratch 警告] 初始化训练缓存失败，回退到 Qlib 实时计算：{exc}")
        return None


def _compute_qlib_feature_series(
    names: List[str],
    expr_map: Dict[str, str],
    instruments: Optional[List[str]],
    start_time: str,
    end_time: str,
    *,
    freq: str = "day",
) -> Dict[str, pd.Series]:
    """批量计算缺失因子，返回 (instrument, datetime) 索引的单因子序列。

    入参:
        names: 需要计算的因子名列表。
        expr_map: {因子名: Qlib 表达式}。
        instruments: 股票代码列表；为空时使用项目默认股票池。
        start_time/end_time: 计算区间。
        freq: 数据频率。
    出参:
        {因子名: Series}；计算失败或结果为空时省略对应因子。
    边界:
        按表达式和股票分批，避免一次性加载数百因子导致内存峰值。
    """
    if not names or not start_time or not end_time:
        return {}
    try:
        from qlib.data import D
    except ImportError as exc:
        print(f"    [scratch 警告] Qlib 不可用，无法生成训练缓存：{exc}")
        return {}

    universe = list(instruments or resolve_instrument_codes(INSTRUMENTS) or [])
    if not universe:
        return {}

    result: Dict[str, pd.Series] = {}
    for expr_offset in range(0, len(names), _SCRATCH_EXPR_BATCH_SIZE):
        batch_names = names[expr_offset:expr_offset + _SCRATCH_EXPR_BATCH_SIZE]
        batch_names = [name for name in batch_names if expr_map.get(name)]
        if not batch_names:
            continue
        batch_exprs = [expr_map[name] for name in batch_names]
        parts: Dict[str, List[pd.Series]] = {name: [] for name in batch_names}

        for inst_offset in range(0, len(universe), _SCRATCH_INSTRUMENT_BATCH_SIZE):
            batch_inst = universe[inst_offset:inst_offset + _SCRATCH_INSTRUMENT_BATCH_SIZE]
            try:
                raw = D.features(
                    batch_inst, batch_exprs, start_time, end_time, freq=freq
                )
            except Exception as exc:
                print(
                    f"    [scratch 警告] Qlib 批量计算失败 "
                    f"({len(batch_names)} 因子 × {len(batch_inst)} 股票)：{exc}"
                )
                continue
            if raw is None or raw.empty:
                continue
            if isinstance(raw.columns, pd.MultiIndex):
                raw.columns = [col[0] for col in raw.columns]
            if len(raw.columns) != len(batch_names):
                print(
                    f"    [scratch 警告] Qlib 返回列数异常："
                    f"期望 {len(batch_names)}，实际 {len(raw.columns)}"
                )
                continue
            raw.columns = batch_names

            if {"instrument", "datetime"}.issubset(raw.index.names):
                if raw.index.names != ["instrument", "datetime"]:
                    raw = raw.reorder_levels(["instrument", "datetime"]).sort_index()
            else:
                raw = raw.reset_index()
                if not {"instrument", "datetime"}.issubset(raw.columns):
                    continue
                raw = raw.set_index(["instrument", "datetime"]).sort_index()

            inst_lower = raw.index.get_level_values("instrument").astype(str).str.lower()
            raw.index = pd.MultiIndex.from_arrays(
                [inst_lower, raw.index.get_level_values("datetime")],
                names=["instrument", "datetime"],
            )
            for name in batch_names:
                series = raw[name].dropna()
                if not series.empty:
                    parts[name].append(series.rename(name))

        for name, series_parts in parts.items():
            if not series_parts:
                continue
            series = pd.concat(series_parts).sort_index()
            series = series[~series.index.duplicated(keep="last")]
            if not series.empty:
                result[name] = series
    return result


@dataclass
class CustomFeatureCache:
    """缓存底层特征表，供同一窗口内重复切列/切时间范围复用。

    warehouse_df 和 factor_parquet_meta 互斥：
    - warehouse_df: 合并后的宽表（传统模式，因子数少时使用）
    - factor_parquet_meta: parquet 文件路径元信息（惰性模式，因子数多时使用，
      仅在 get_warehouse_df 按需读取选定因子以节省内存）
    """

    warehouse_df: pd.DataFrame
    qlib_feature_expr_map: Dict[str, str]
    label_exprs: List[str]
    label_names: List[str]
    freq: str
    feature_order: List[str]
    resolved_instruments: Optional[List[str]] = None
    # [惰性按需加载] 因子 parquet 文件元信息，未合并前 warehouse_df 为空 DataFrame
    factor_parquet_meta: Optional[Dict[str, dict]] = None
    # 训练回退因子读穿 scratch 缓存；为空时保持原 Qlib 实时计算行为
    scratch_store: Optional[object] = None
    cache_start_time: Optional[str] = None
    cache_end_time: Optional[str] = None
    cache_ttl_days: float = 14.0

    @property
    def factor_names(self) -> List[str]:
        """返回全部已声明因子名，保证缺失 warehouse 的因子仍可进入训练筛选。"""
        if self.feature_order:
            return list(self.feature_order)
        if self.factor_parquet_meta:
            return list(self.factor_parquet_meta.keys())
        return []

    @staticmethod
    def _load_single_factor_from_parquet(
        meta: dict,
        factor_name: str,
        start_time=None,
        end_time=None,
        instruments: Optional[set] = None,
    ) -> Optional[pd.Series]:
        """从 parquet 文件加载单个因子数据，返回 (instrument, datetime) MultiIndex Series。"""
        dfs = []
        # [性能优化] 只读必要列（instrument/datetime/值列），避免整表解压进内存；
        # 因子数多（数百个）时可将内存峰值降低数倍。列缺失时回退全读，保证兼容。
        read_cols = ["instrument", "datetime", meta["value_col_name"]] if meta.get("value_col_name") else None
        for file_path in meta["files"]:
            try:
                if read_cols is not None:
                    try:
                        df = pd.read_parquet(file_path, columns=read_cols)
                    except (KeyError, ValueError):
                        df = pd.read_parquet(file_path)
                else:
                    df = pd.read_parquet(file_path)
            except Exception as e:
                print(f"    [警告] 读取 {file_path} 失败：{e}")
                continue
            # 规范化列
            if {"instrument", "datetime"}.issubset(df.index.names):
                df = df.reset_index()
            if 'datetime' in df.columns and df['datetime'].dtype != 'datetime64[ns]':
                df['datetime'] = pd.to_datetime(df['datetime'])
            # 时间过滤
            if start_time is not None:
                start_ts = pd.Timestamp(start_time)
                df = df[df['datetime'] >= start_ts]
            if end_time is not None:
                end_ts = pd.Timestamp(end_time)
                df = df[df['datetime'] <= end_ts]
            if df.empty:
                continue
            # 股票过滤（统一小写后再比较）
            if instruments is not None and 'instrument' in df.columns:
                df['instrument'] = df['instrument'].str.lower()
                df = df[df['instrument'].isin(instruments)]
            if df.empty:
                continue
            dfs.append(df)

        if not dfs:
            return None

        df = pd.concat(dfs, ignore_index=True)
        value_col = meta["value_col_name"]
        if value_col not in df.columns:
            return None

        # 去重
        dup_mask = df.duplicated(subset=['instrument', 'datetime'], keep='last')
        if dup_mask.any():
            df = df.loc[~dup_mask]

        # 构建 MultiIndex Series
        series = df.set_index(['instrument', 'datetime'])[value_col].sort_index()
        # 统一小写
        instruments_lower = series.index.get_level_values('instrument').str.lower()
        series.index = pd.MultiIndex.from_arrays(
            [instruments_lower, series.index.get_level_values('datetime')],
            names=['instrument', 'datetime']
        )
        series.name = factor_name
        return series

    def _register_scratch_factor(self, name: str) -> None:
        """把已缓存的因子注册为 parquet 因子，避免后续重复触发 Qlib 回退。

        入参:
            name: 已写入或已命中 scratch 的因子名。
        边界:
            仅修改当前进程内元信息，不改写正式 warehouse 元数据。
        """
        if self.factor_parquet_meta is None:
            self.factor_parquet_meta = {}
        self.factor_parquet_meta[name] = {
            "files": [self.scratch_store.get_scratch_data_path(name)],
            "has_value_col": True,
            "value_col_name": "value",
            "cache_source": "scratch",
        }
        self.qlib_feature_expr_map.pop(name, None)

    def _load_or_build_qlib_fallback(
        self,
        names: List[str],
        start_time=None,
        end_time=None,
    ) -> Dict[str, pd.Series]:
        """读取或首次生成训练回退因子的 scratch 数据。

        入参:
            names: 需要解析的 Qlib 回退因子名。
            start_time/end_time: 本次数据切片区间。
        出参:
            {因子名: Series}；失败项保持 Qlib 回退，不中断训练。
        注意:
            首次计算覆盖全局训练区间并写入 scratch；后续运行直接命中。
        """
        if not names or self.scratch_store is None:
            return {}

        requested = list(dict.fromkeys(names))
        instruments = (
            list(self.resolved_instruments)
            if self.resolved_instruments is not None
            else None
        )
        resolved: Dict[str, pd.Series] = {}
        misses: List[str] = []

        for name in requested:
            expr = self.qlib_feature_expr_map.get(name)
            if not expr:
                continue
            cached = self.scratch_store.load_training_cache(
                name,
                expr,
                start_time,
                end_time,
                instruments=instruments,
                freq=self.freq,
                ttl_days=self.cache_ttl_days,
            )
            if cached is not None and not cached.empty and "value" in cached.columns:
                resolved[name] = cached["value"].rename(name)
                self._register_scratch_factor(name)
                print(f"    [scratch 命中] {name}: {expr}")
            else:
                misses.append(name)

        if not misses:
            return resolved

        compute_start = self.cache_start_time or start_time
        compute_end = self.cache_end_time or end_time
        if start_time and compute_start:
            compute_start = min(
                pd.Timestamp(str(compute_start)[:10]),
                pd.Timestamp(str(start_time)[:10]),
            ).strftime("%Y-%m-%d")
        if end_time and compute_end:
            compute_end = max(
                pd.Timestamp(str(compute_end)[:10]),
                pd.Timestamp(str(end_time)[:10]),
            ).strftime("%Y-%m-%d")
        if not compute_start or not compute_end:
            return resolved

        expr_map = {
            name: self.qlib_feature_expr_map[name]
            for name in misses
            if name in self.qlib_feature_expr_map
        }
        if not expr_map:
            return resolved
        universe = instruments or resolve_instrument_codes(INSTRUMENTS)
        computed = _compute_qlib_feature_series(
            list(expr_map.keys()),
            expr_map,
            universe,
            compute_start,
            compute_end,
            freq=self.freq,
        )
        for name, series in computed.items():
            try:
                self.scratch_store.save_training_cache_frame(
                    name,
                    series.to_frame("value"),
                    expr_map[name],
                    compute_start,
                    compute_end,
                    instruments=universe,
                    freq=self.freq,
                    ttl_days=self.cache_ttl_days,
                )
            except Exception as exc:
                print(
                    f"    [scratch 警告] {name} 缓存写入失败，本次回退 Qlib：{exc}"
                )
                continue
            sliced = series
            if start_time:
                sliced = sliced[
                    sliced.index.get_level_values("datetime") >= pd.Timestamp(start_time)
                ]
            if end_time:
                sliced = sliced[
                    sliced.index.get_level_values("datetime") <= pd.Timestamp(end_time)
                ]
            if sliced.empty:
                continue
            self._register_scratch_factor(name)
            print(f"    [scratch 写入] {name}: {expr_map[name]}")
            resolved[name] = sliced.rename(name)
        return resolved

    def get_warehouse_df(
        self,
        selected_names: Optional[List[str]] = None,
        start_time=None,
        end_time=None,
    ) -> pd.DataFrame:
        """按需从 parquet 文件加载选定因子列；若已合并则直接返回。

        selected_names 为 None 时加载全部因子（仅用于因子筛选阶段）。
        时间过滤在加载时执行，避免先加载全时段再切片导致的内存峰值。
        """
        # 已有合并好的 DataFrame，直接返回
        if not self.warehouse_df.empty:
            df = self.warehouse_df
            if start_time or end_time:
                start_ts = pd.Timestamp(start_time) if start_time else None
                end_ts = pd.Timestamp(end_time) if end_time else None
                df = df.loc[start_ts:end_ts]
            return df

        # 从 parquet 或训练 scratch 按需加载
        if not self.factor_parquet_meta and not self.qlib_feature_expr_map:
            return pd.DataFrame()

        # 准备股票过滤集合
        instr_set = None
        if self.resolved_instruments is not None:
            instr_set = {str(inst).lower() for inst in self.resolved_instruments}

        # 确定要加载的因子列表
        requested_names = list(
            dict.fromkeys(
                selected_names
                or self.feature_order
                or (list(self.factor_parquet_meta.keys()) if self.factor_parquet_meta else [])
            )
        )
        meta_items = [
            (name, self.factor_parquet_meta[name])
            for name in requested_names
            if self.factor_parquet_meta and name in self.factor_parquet_meta
        ]

        # 按需加载每个因子
        series_list = []
        for name, meta in meta_items:
            s = self._load_single_factor_from_parquet(
                meta, name, start_time=start_time, end_time=end_time, instruments=instr_set
            )
            if s is not None and not s.empty:
                series_list.append(s)

        # warehouse 缺失因子优先复用 scratch；首次使用时批量计算并落盘。
        fallback_names = [
            name
            for name in requested_names
            if (not self.factor_parquet_meta or name not in self.factor_parquet_meta)
            and name in self.qlib_feature_expr_map
        ]
        if fallback_names:
            fallback_series = self._load_or_build_qlib_fallback(
                fallback_names, start_time=start_time, end_time=end_time
            )
            for name in fallback_names:
                s = fallback_series.get(name)
                if s is not None and not s.empty:
                    series_list.append(s)

        if not series_list:
            return pd.DataFrame()

        # [内存优化] 原实现：先 concat 所有因子的索引并 drop_duplicates 构建
        # 联合索引再 reindex，241 因子 × 数百万行会生成数 GB 临时数组，
        # 全量因子加载时实测触发 MemoryError。
        # 现改为直接 concat(axis=1) 对齐（各 Series 已 lexsort，pandas 内部
        # 逐对 union），避免一次性构建超大 index_frame，峰值内存大幅下降。
        df = pd.concat(series_list, axis=1, sort=False)
        df = df.sort_index()
        df.index.names = ["instrument", "datetime"]
        df.columns = pd.MultiIndex.from_product([["feature"], df.columns])
        if not df.index.is_monotonic_increasing:
            df = df.sort_index()
        return df


class PreparedDatasetView:
    """包装 Qlib Dataset，对已知 prepare 结果优先走缓存。"""

    def __init__(self, base_dataset, cached_prepare_results: Optional[Dict[tuple, object]] = None):
        self._base_dataset = base_dataset
        self._cached_prepare_results = cached_prepare_results or {}

    @staticmethod
    def _normalize_col_set(col_set):
        if isinstance(col_set, list):
            return tuple(col_set)
        return col_set

    def _make_key(self, segment, col_set=None, data_key=None):
        return (segment, self._normalize_col_set(col_set), data_key)

    def prepare(self, segment, col_set=None, data_key=None, **kwargs):
        if isinstance(segment, (list, tuple)):
            return [self.prepare(seg, col_set=col_set, data_key=data_key, **kwargs) for seg in segment]

        if not kwargs:
            cache_key = self._make_key(segment, col_set=col_set, data_key=data_key)
            if cache_key in self._cached_prepare_results:
                return self._cached_prepare_results[cache_key]
        return self._base_dataset.prepare(segment, col_set=col_set, data_key=data_key, **kwargs)

    def __getattr__(self, item):
        return getattr(self._base_dataset, item)


def wrap_dataset_with_cached_train_frame(
    dataset,
    train_frame: pd.DataFrame,
    selected_feature_names: List[str],
    label_names: List[str],
    learn_data_key=None,
    infer_data_key=None,
    valid_frame: Optional[pd.DataFrame] = None,
):
    """复用已准备好的训练段结果，避免同窗口二次训练 prepare 再跑一遍 processor。"""
    def _build_cached_results(frame: pd.DataFrame):
        # [Renaissance 修复] 支持 MultiIndex 列：frame.columns 为 [("feature","STR_20d"), ...]
        # 但 selected_feature_names / label_names 是简单字符串 ["STR_20d", ...]，
        # 简单字符串 in MultiIndex 永远不会 True，导致 feature_cols/label_cols 恒为空。
        if isinstance(frame.columns, pd.MultiIndex):
            _col_map = {c[1]: c for c in frame.columns}
        else:
            _col_map = {c: c for c in frame.columns}
        feature_cols = [_col_map.get(name) for name in selected_feature_names if _col_map.get(name) is not None]
        label_cols = [_col_map.get(name) for name in label_names if _col_map.get(name) is not None]
        selected_cols = feature_cols + label_cols
        cached_frame = frame.loc[:, selected_cols].copy()
        grouped_parts = {}
        if feature_cols:
            # 用 tuple 获取时保持 MultiIndex 列结构
            grouped_parts["feature"] = cached_frame.loc[:, feature_cols].copy()
        if label_cols:
            grouped_parts["label"] = cached_frame.loc[:, label_cols].copy()
        grouped_frame = pd.concat(grouped_parts, axis=1) if grouped_parts else cached_frame
        return cached_frame, grouped_frame, feature_cols

    cached_train, grouped_train, train_feature_cols = _build_cached_results(train_frame)
    cached_results = {
        ("train", None, None): cached_train,
    }

    if train_feature_cols:
        if learn_data_key is not None:
            cached_results[("train", ("feature", "label"), learn_data_key)] = grouped_train
            cached_results[("train", "feature", learn_data_key)] = grouped_train["feature"]
        if infer_data_key is not None:
            cached_results[("train", "feature", infer_data_key)] = grouped_train["feature"]

    if valid_frame is not None:
        cached_valid, grouped_valid, valid_feature_cols = _build_cached_results(valid_frame)
        cached_results[("valid", None, None)] = cached_valid
        if valid_feature_cols and learn_data_key is not None:
            cached_results[("valid", ("feature", "label"), learn_data_key)] = grouped_valid
            cached_results[("valid", "feature", learn_data_key)] = grouped_valid["feature"]
        if valid_feature_cols and infer_data_key is not None:
            cached_results[("valid", "feature", infer_data_key)] = grouped_valid["feature"]

    return PreparedDatasetView(dataset, cached_prepare_results=cached_results)


def _load_factors_from_warehouse(feature_bundle, start_time, end_time):
    """
    发现 warehouse 中可用的 parquet 因子文件（不加载数据到内存）。

    返回：
    - factor_parquet_meta: {因子名: {"files": [Path, ...], "has_value_col": bool, "value_col_name": str}}
    - remaining_factors: warehouse 缺失的因子名列表
    """
    from pathlib import Path
    from qlworks.config import WAREHOUSE_DIR
    
    warehouse_base = Path(WAREHOUSE_DIR)
    factor_parquet_meta = {}
    remaining_factors = []
    
    for field_name in feature_bundle.names:
        factor_dir = warehouse_base / field_name
        if not factor_dir.exists():
            remaining_factors.append(field_name)
            continue
        
        parquet_files = sorted(factor_dir.glob("*.parquet"))
        if not parquet_files:
            remaining_factors.append(field_name)
            continue
        
        # 按年份过滤文件
        filtered_files = []
        for file in parquet_files:
            try:
                file_year = int(file.stem)
                if start_time and file_year < int(start_time[:4]):
                    continue
                if end_time and file_year > int(end_time[:4]):
                    continue
            except ValueError:
                pass  # 非年份文件名，保留
            filtered_files.append(file)
        
        if not filtered_files:
            remaining_factors.append(field_name)
            continue
        
        # 读取第一个文件探测列结构
        value_col_name = None
        has_value_col = False
        try:
            _probe = pd.read_parquet(filtered_files[0], columns=None)
            # 只读前几行做列探测
            if hasattr(_probe, 'head'):
                # 判断 value 列
                if 'value' in _probe.columns:
                    value_col_name = 'value'
                    has_value_col = True
                elif field_name in _probe.columns:
                    value_col_name = field_name
                    has_value_col = True
                else:
                    candidate_cols = [col for col in _probe.columns if col not in {'instrument', 'datetime'}]
                    if len(candidate_cols) == 1:
                        value_col_name = candidate_cols[0]
                        has_value_col = True
            del _probe
        except Exception as e:
            print(f"    [警告] 探测 {field_name} 列结构失败：{e}")
            remaining_factors.append(field_name)
            continue
        
        if not has_value_col:
            print(f"    [警告] {field_name} 缺少 value 列，回退到 Qlib 表达式")
            remaining_factors.append(field_name)
            continue
        
        factor_parquet_meta[field_name] = {
            "files": filtered_files,
            "has_value_col": has_value_col,
            "value_col_name": value_col_name,
        }
        print(f"    [warehouse 就绪] {field_name}: {len(filtered_files)} 个 parquet 文件")
    
    return factor_parquet_meta, remaining_factors


def _resolve_static_instruments(instruments, start_time=None, end_time=None, verbose=True, filter_pipe=None):
    from qlib.data import D
    from qlworks.config import QLIB_DATA_DIR

    if instruments is None:
        return None
    if filter_pipe is not None:
        # [Windows 修复] ExpressionDFilter + D.list_instruments 内部使用 ParallelExt，
        # Windows 下会死锁。改用文件直读获取全量股票，动态过滤（流动性、涨跌停）
        # 留待后续 dataset processor pipeline 中处理。
        if isinstance(instruments, str):
            if verbose:
                print(f"    [动态池过滤-直读模式] {instruments} (filter_pipe 留待 processor 管线处理)")
            # 直接走下方文件直读分支
            pass
        else:
            # 非字符串类型（如 dict/list），回退到 Qlib 解析（无 filter_pipe）
            resolved = D.list_instruments(instruments, start_time=start_time, end_time=end_time, as_list=True)
            if verbose:
                print(f"    [动态池过滤] {instruments}: {len(resolved):,} 只股票")
            return resolved
    if isinstance(instruments, str):
        # [Renaissance 改进] 直接读取 instruments/*.txt 文件，绕过 Qlib 有 Bug 的内置解析器。
        # Qlib 的 D.instruments("csi500") 无法正确解析 PIT 格式（code\tentry_date\texit_date），
        # 返回仅 ~2 只股票。直接读取文件。
        # 注意：这里只做窗口级粗过滤（窗口期内任一时刻是成分股就保留该股票），
        # 逐日精确过滤由 _build_static_warehouse_frame + _filter_by_pit_date 负责。
        _inst_path = Path(QLIB_DATA_DIR) / "instruments" / f"{instruments}.txt"
        if _inst_path.exists():
            _pit_map = {}  # {code: [(entry, exit), ...]}
            with open(_inst_path) as _f:
                for _l in _f:
                    _l = _l.strip()
                    if not _l:
                        continue
                    _parts = _l.split("\t")
                    if len(_parts) >= 3:
                        _code, _s, _e = _parts[0].lower(), _parts[1], _parts[2]
                        _pit_map.setdefault(_code, []).append((_s, _e))
            resolved = []
            _st = str(start_time)[:10] if start_time else None
            _et = str(end_time)[:10] if end_time else None
            for _code, _ranges in _pit_map.items():
                for _s, _e in _ranges:
                    if _st and _e < _st:
                        continue
                    if _et and _s > _et:
                        continue
                    resolved.append(_code)
                    break
            if verbose:
                print(f"    [静态池过滤-文件直读] {instruments}.txt: {len(resolved):,} 只股票 (PIT格式)")
            return resolved

        # 回退：使用 Qlib 内置解析器
        inst_conf = D.instruments(instruments)
        resolved = D.list_instruments(inst_conf, start_time=start_time, end_time=end_time, as_list=True)
        if verbose:
            print(f"    [静态池过滤] {instruments}: {len(resolved):,} 只股票")
        return resolved
    if isinstance(instruments, dict) and "market" in instruments:
        resolved = D.list_instruments(instruments, start_time=start_time, end_time=end_time, as_list=True)
        market = instruments.get("market", "custom")
        if verbose:
            print(f"    [静态池过滤] {market}: {len(resolved):,} 只股票")
        return resolved
    return instruments


def _load_pit_map(instruments_str: str) -> Optional[dict]:
    """从 instruments/*.txt 文件加载 PIT 映射表。

    返回 {code: [(entry_date, exit_date), ...]} 或 None。
    """
    from qlworks.config import QLIB_DATA_DIR

    _inst_path = Path(QLIB_DATA_DIR) / "instruments" / f"{instruments_str}.txt"
    if not _inst_path.exists():
        return None
    _pit_map = {}
    with open(_inst_path) as _f:
        for _l in _f:
            _l = _l.strip()
            if not _l:
                continue
            _parts = _l.split("\t")
            if len(_parts) >= 3:
                _code, _s, _e = _parts[0].lower(), _parts[1], _parts[2]
                _pit_map.setdefault(_code, []).append((_s, _e))
    return _pit_map


def _filter_by_pit_date(warehouse_df: pd.DataFrame, pit_map: dict) -> pd.DataFrame:
    """逐日 PIT 过滤：仅保留 stock 在当天真实属于该指数成分股的记录。

    _resolve_static_instruments 只做窗口级粗过滤（stock 在窗口期内任一时刻
    是成分股即保留整个窗口期），这会导致前视偏差。
    例如：某股票 2020-06-01 才入 csi500，但 2020-01~05 的训练数据也被包含进来。

    性能：将 pit_map 展开为 DataFrame 后 merge + 向量化时间范围过滤，
    替代逐行遍历 O(N_stocks × N_rows) 为 O(N_rows × log N_stocks) merge 开销。
    """
    if warehouse_df.empty or not pit_map:
        return warehouse_df

    # 将 pit_map（dict）展开为 DataFrame
    _records = []
    for _inst, _ranges in pit_map.items():
        for _entry, _exit in _ranges:
            _records.append({"instrument": _inst, "entry": pd.Timestamp(_entry), "exit": pd.Timestamp(_exit)})
    _pit_df = pd.DataFrame(_records)

    # 将 warehouse 的 MultiIndex 展开为列
    _idx_df = warehouse_df.index.to_frame(index=False)
    # merge 匹配 instrument，inner 自动排除不在 pit_map 中的股票
    _merged = _idx_df.merge(_pit_df, on="instrument", how="inner")
    # 向量化时间范围过滤
    _date_ok = (_merged["datetime"] >= _merged["entry"]) & (_merged["datetime"] <= _merged["exit"])
    _filtered_idx = pd.MultiIndex.from_frame(_merged.loc[_date_ok, ["datetime", "instrument"]])
    return warehouse_df.loc[warehouse_df.index.isin(_filtered_idx)]


def _build_static_warehouse_frame(factor_parquet_meta, start_time=None, end_time=None, instruments=None, pit_map=None):
    """记录因子 parquet 元信息（不加载数据），留待 get_warehouse_df 按需读取。

    返回：
    - warehouse_df: 始终为空 DataFrame（惰性模式下数据按需加载）
    - factor_parquet_meta: 透传的元信息字典
    """
    if not factor_parquet_meta:
        return pd.DataFrame(), None
    return pd.DataFrame(), factor_parquet_meta


def _slice_feature_cache(
    feature_cache: CustomFeatureCache,
    selected_feature_names: Optional[List[str]] = None,
    start_time: Optional[str] = None,
    end_time: Optional[str] = None,
):
    """从缓存中按因子和时间范围裁剪特征。

    支持惰性加载：当 factor_parquet_meta 非空时，按需从 parquet 读取选定因子
    中的因子，避免一次性合并全部因子导致内存溢出。
    """
    selected_names = list(selected_feature_names or feature_cache.feature_order)
    missing_names = [name for name in selected_names if name not in feature_cache.feature_order]
    if missing_names:
        raise ValueError(f"缓存中不存在这些因子: {missing_names}")

    # [惰性合并] 从因子序列列表按需合并选定列（时间过滤在合并前执行，节省内存）
    warehouse_df = feature_cache.get_warehouse_df(selected_names, start_time=start_time, end_time=end_time)
    if not warehouse_df.empty:

        if isinstance(warehouse_df.columns, pd.MultiIndex):
            warehouse_names = [name for name in selected_names if ("feature", name) in warehouse_df.columns]
            if warehouse_names:
                warehouse_df = warehouse_df.loc[:, pd.IndexSlice["feature", warehouse_names]]
            else:
                warehouse_df = warehouse_df.iloc[0:0, 0:0]
        else:
            # 单级列索引：warehouse 直接以因子名作为列名（如 "STR_20d"）
            warehouse_names = [name for name in selected_names if name in warehouse_df.columns]
            if warehouse_names:
                warehouse_df = warehouse_df[warehouse_names]
            else:
                warehouse_df = warehouse_df.iloc[0:0, 0:0]

    qlib_feature_names = [name for name in selected_names if name in feature_cache.qlib_feature_expr_map]
    qlib_feature_exprs = [feature_cache.qlib_feature_expr_map[name] for name in qlib_feature_names]

    # [修复 UnsortedIndexError] 兜底排序：_slice_feature_cache 中的 .loc 切片操作
    # 可能产生非 lexsorted 的 MultiIndex，导致后续 Qlib loader 的 .loc 切片崩溃。
    if not warehouse_df.empty:
        warehouse_df = warehouse_df.sort_index()

    return warehouse_df, qlib_feature_exprs, qlib_feature_names


def build_custom_feature_cache(
    instruments: str | list = INSTRUMENTS,
    feature_bundle: Optional[FeatureBundle] = None,
    custom_features: Optional[Dict[str, str]] = None,
    custom_labels: Optional[Dict[str, str]] = None,
    factor_cache_names: Optional[List[str]] = None,
    start_time: str = "2020-01-01",
    end_time: str = "2020-12-31",
    use_dynamic_filter: bool = False,
    freq: str = "day",
) -> CustomFeatureCache:
    """构建窗口级底层特征缓存，供多次重组数据集复用。"""
    if feature_bundle is not None:
        all_feature_exprs = list(feature_bundle.fields)
        all_feature_names = list(feature_bundle.names)
        label_exprs = list(feature_bundle.label_fields)
        label_names = list(feature_bundle.label_names)
    elif custom_features is not None and custom_labels is not None:
        all_feature_exprs = list(custom_features.values())
        all_feature_names = list(custom_features.keys())
        label_exprs = list(custom_labels.values())
        label_names = list(custom_labels.keys())
    else:
        raise ValueError("必须提供 feature_bundle，或者同时提供 custom_features 和 custom_labels。")

    loaded_factors = {}
    qlib_feature_expr_map = {}
    feature_order = []

    if feature_bundle is not None:
        factor_parquet_meta, _ = _load_factors_from_warehouse(feature_bundle, start_time, end_time)
        expr_map = dict(zip(feature_bundle.names, feature_bundle.fields))
        for field_name in feature_bundle.names:
            feature_order.append(field_name)
            if factor_parquet_meta and field_name in factor_parquet_meta:
                continue  # warehouse 就绪，无需 Qlib 回退
            expr = expr_map.get(field_name)
            if expr is None:
                print(f"    [警告] 因子 {field_name} 缺少表达式定义")
                continue
            qlib_feature_expr_map[field_name] = expr
            print(f"    [Qlib 回退] {field_name}: {expr}")
    else:
        factor_parquet_meta = {}
        feature_order = list(all_feature_names)
        qlib_feature_expr_map = dict(zip(all_feature_names, all_feature_exprs))

    if factor_cache_names:
        for name in factor_cache_names:
            if name in feature_order:
                print(f"    [跳过] {name} 已在 feature_bundle 中")
                continue
            expr = FACTOR_CACHE_EXPRESSIONS.get(name)
            if expr is None:
                raise ValueError(f"未知因子 `{name}`，可用：{list(FACTOR_CACHE_EXPRESSIONS.keys())}")
            feature_order.append(name)
            qlib_feature_expr_map[name] = expr
            print(f"    [因子注入] {name}: {expr}")

    resolved_instruments = _resolve_static_instruments(
        instruments,
        start_time=start_time,
        end_time=end_time,
        verbose=True,
        filter_pipe=get_tradeable_filter() if use_dynamic_filter else None,
    )
    # [Renaissance 改进] 加载 PIT 映射表用于逐日过滤，仅对字符串索引名有效（如 "csi500"）
    _pit_map = _load_pit_map(instruments) if isinstance(instruments, str) else None
    warehouse_df, factor_parquet_meta_out = _build_static_warehouse_frame(
        factor_parquet_meta,
        start_time=start_time,
        end_time=end_time,
        instruments=resolved_instruments,
        pit_map=_pit_map,
    )

    # PIT 过滤仅对已合并的 warehouse_df 生效（惰性模式 warehouse_df 为空，跳过）
    if _pit_map is not None and not warehouse_df.empty:
        _before = len(warehouse_df)
        warehouse_df = _filter_by_pit_date(warehouse_df, _pit_map)
        _removed = _before - len(warehouse_df)
        if _removed > 0:
            print(f"    [逐日 PIT 过滤] 移除 {_removed:,} 行非成分股时期数据 ({100*_removed/_before:.1f}%)")

    # [修复 UnsortedIndexError] 二级兜底排序：确保 warehouse_df 传入缓存前
    # index 是完全 lexsorted 的，防止 NestedDataLoader merge 后产生无序索引。
    if not warehouse_df.empty:
        warehouse_df = warehouse_df.sort_index()

    scratch_store = _get_training_scratch_store()
    return CustomFeatureCache(
        warehouse_df=warehouse_df,
        qlib_feature_expr_map=qlib_feature_expr_map,
        label_exprs=label_exprs,
        label_names=label_names,
        freq=freq,
        feature_order=feature_order,
        resolved_instruments=resolved_instruments,
        factor_parquet_meta=factor_parquet_meta_out,
        scratch_store=scratch_store,
        cache_start_time=start_time,
        cache_end_time=end_time,
    )


class InstrumentAwareStaticDataLoader:
    """兼容 Qlib 股票池别名的静态加载器，避免 warehouse 分支退回全量扫描。"""

    def __init__(self, config, join="outer", default_instruments=None):
        from qlib.data.dataset.loader import StaticDataLoader

        self._loader = StaticDataLoader(config=config, join=join)
        self._default_instruments = default_instruments

    def load(self, instruments=None, start_time=None, end_time=None):
        if self._default_instruments is not None and (
            isinstance(instruments, str) or (isinstance(instruments, dict) and "market" in instruments)
        ):
            resolved_instruments = self._default_instruments
        else:
            resolved_instruments = _resolve_static_instruments(instruments, start_time=start_time, end_time=end_time)

        self._loader._maybe_load_raw_data()
        df = self._loader._data

        # [修复 UnsortedIndexError] 绕过多重 .loc 切片操作（这些操作要求 MultiIndex 完全
        # lexsorted，但 pandas 2.3.3 中 sort_index() 后 _lexsort_depth 仍可能为 0），
        # 改用布尔索引（不依赖索引排序）按时间筛选 + 按股票筛选。
        if not df.empty:
            # 第1步：兜底排序，确保 index 尽量有序
            df = df.sort_index()
            # 第2步：布尔索引时间切片（安全，不依赖 lexsort）
            if start_time is not None or end_time is not None:
                _st = pd.Timestamp(start_time) if start_time is not None else None
                _et = pd.Timestamp(end_time) if end_time is not None else None
                _dt_level = df.index.get_level_values("datetime")
                if _st is not None and _et is not None:
                    _mask = (_dt_level >= _st) & (_dt_level <= _et)
                elif _st is not None:
                    _mask = _dt_level >= _st
                else:
                    _mask = _dt_level <= _et
                df = df.loc[_mask]
            # 第3步：布尔索引选取可用股票（安全，不依赖 lexsort）
            if resolved_instruments is not None:
                available_instruments = set(df.index.get_level_values("instrument").unique())
                resolved = [inst for inst in resolved_instruments if inst in available_instruments]
                if resolved:
                    _inst_mask = df.index.get_level_values("instrument").isin(resolved)
                    df = df.loc[_inst_mask]

        return df


def _build_mixed_loader_config(
    feature_cache: CustomFeatureCache,
    selected_feature_names,
    feature_exprs,
    feature_names,
    label_exprs,
    label_names,
    freq,
    start_time=None,
    end_time=None,
):
    """构造 warehouse 静态特征 + Qlib 回退特征/标签 的混合加载器配置。"""
    warehouse_df, cached_feature_exprs, cached_feature_names = _slice_feature_cache(
        feature_cache,
        selected_feature_names=selected_feature_names,
        start_time=start_time,
        end_time=end_time,
    )
    if not feature_exprs and not feature_names:
        feature_exprs = cached_feature_exprs
        feature_names = cached_feature_names

    if warehouse_df.empty:
        return {
            "class": "QlibDataLoader",
            "module_path": "qlib.data.dataset.loader",
            "kwargs": {
                "config": {
                    "feature": (feature_exprs, feature_names),
                    "label": (label_exprs, label_names),
                },
                "freq": freq,
            },
        }

    # [修复] 标签始终通过 D.features() 预计算并注入 warehouse_df。
    # NestedDataLoader 合并 QlibDataLoader 输出的标签时，因索引对齐问题导致
    # 标签全部为 NaN（QlibDataLoader 的标签加载与 warehouse 特征索引用大小写或
    # 日期格式不一致），因此统一走 D.features() → warehouse 注入路径。
    from qlib.data import D
    _insts = feature_cache.resolved_instruments
    if not _insts:
        _insts = resolve_instrument_codes(INSTRUMENTS)
    _label_raw = D.features(_insts, label_exprs, start_time, end_time)
    if not _label_raw.empty:
        if isinstance(_label_raw.columns, pd.MultiIndex):
            _label_raw.columns = _label_raw.columns.droplevel(1)
        _label_raw = _label_raw.rename(columns=dict(zip(_label_raw.columns, label_names)))
        if isinstance(_label_raw.index, pd.MultiIndex) and 'instrument' in _label_raw.index.names:
            _label_flat = _label_raw.reset_index()
            _label_flat['instrument'] = _label_flat['instrument'].str.lower()
            _label_flat = _label_flat.set_index(['instrument', 'datetime'])
            _label_flat = _label_flat.sort_index()
        else:
            _label_flat = _label_raw
        # 添加标签列到 warehouse_df，使用 ("label", col) MultiIndex 格式
        # 标签保持原始收益率值，rank 归一化由 Processor 管线的 normalize_labels 统一控制
        for _col in label_names:
            warehouse_df[("label", _col)] = _label_flat[_col]
    else:
        raise ValueError(f"标签 {label_exprs} 在 Qlib 中计算为空，无法进行训练！")

    loaders = [{
        "class": "InstrumentAwareStaticDataLoader",
        "module_path": "qlworks.features.dataset",
        "kwargs": {"config": warehouse_df, "default_instruments": feature_cache.resolved_instruments},
    }]
    if feature_exprs:
        # 仅用 QlibDataLoader 加载 Qlib 特征（行业、市值等），标签已注入 warehouse_df
        qlib_config = {"feature": (feature_exprs, feature_names)}
        loaders.append({
            "class": "QlibDataLoader",
            "module_path": "qlib.data.dataset.loader",
            "kwargs": {"config": qlib_config, "freq": freq},
        })
        return {
            "class": "NestedDataLoader",
            "module_path": "qlib.data.dataset.loader",
            "kwargs": {"dataloader_l": loaders},
        }
    else:
        return {
            "class": "InstrumentAwareStaticDataLoader",
            "module_path": "qlworks.features.dataset",
            "kwargs": {"config": warehouse_df, "default_instruments": feature_cache.resolved_instruments},
        }


def _build_processors(
    model_type: str = "tree",
    normalize_features: bool = True,
    neutralize_features: bool = False,
    renormalize_features_after_neutralize: Optional[bool] = None,
    normalize_labels: bool = False,
    neutralize_labels: bool = False,
    symmetric_orthogonalization: bool = False,
    neutralize_industry_field: str = "sw_l1",
) -> tuple[list, list]:
    """
    工厂函数：根据模型流派和中性化需求构建 Processor 流水线。

    统一了 create_alpha158_dataset 和 create_custom_dataset 中重复的 Processor 装配逻辑。

    Args:
        model_type: 模型类型 ("tree" / "linear" / "nn")
        normalize_features: 是否对特征进行标准化
        neutralize_features: 是否对特征进行截面中性化
        renormalize_features_after_neutralize: 特征中性化后是否再标准化；
            默认按模型分流：tree=False，linear/nn=True
        normalize_labels: 是否对标签进行截面分位数化（即标准化）
        neutralize_labels: 是否对标签进行截面中性化
        symmetric_orthogonalization: 是否开启对称正交化（仅 linear/nn）

    Returns:
        (infer_processors, learn_processors) 二元组
    """
    model_norm_map = {
        "tree": "CSQuantileNorm(特征横截面分位数化)",
        "linear": "CSQuantileGaussNorm(特征分位数高斯正态化)",
        "nn": "CSQuantileGaussNorm(特征分位数高斯正态化)",
    }
    if not normalize_features:
        recommended = model_norm_map.get(model_type, "按模型选择合适的特征标准化方式")
        raise ValueError(
            f"当前 model_type='{model_type}' 必须设置 normalize_features=True。"
            f"推荐标准化方式: {recommended}。"
        )
    if renormalize_features_after_neutralize is None:
        renormalize_features_after_neutralize = model_type != "tree"

    base_infer: list = []
    base_learn: list = [{"class": "DropnaLabel"}]

    # 1. 标签处理：先中性化，再做截面分位数化
    if neutralize_labels:
        label_neutralize = {
            "class": "CSNeutralize",
            "module_path": "qlworks.processors.neutralize",
            "kwargs": {"fields_group": "label",
                       "industry_field": neutralize_industry_field,
                       "market_cap_field": "circ_mv"},
        }
        base_learn.append(label_neutralize)

    if normalize_labels:
        label_rank = {
            "class": "CSQuantileNorm",
            "module_path": "qlworks.processors.quantile_norm",
            "kwargs": {"fields_group": "label"},
        }
        base_learn.append(label_rank)

    # 2. 特征标准化
    if model_type == "tree":
        norm_cfg = {
            "class": "CSQuantileNorm",
            "module_path": "qlworks.processors.quantile_norm",
            "kwargs": {"fields_group": "feature"},
        }
        base_infer.append(norm_cfg)
        base_learn.append(norm_cfg)
    else:
        norm_cfg = {
            "class": "CSQuantileGaussNorm",
            "module_path": "qlworks.processors.quantile_norm",
            "kwargs": {"fields_group": "feature"},
        }
        base_infer.append(norm_cfg)
        base_learn.append(norm_cfg)

    # 3. 特征中性化（线性模型推荐开启，树模型不推荐）
    if neutralize_features:
        feat_neutralize = {
            "class": "CSNeutralize",
            "module_path": "qlworks.processors.neutralize",
            "kwargs": {"fields_group": "feature",
                       "industry_field": neutralize_industry_field,
                       "market_cap_field": "circ_mv"},
        }
        # 中性化前先补齐缺失，避免回归残差化阶段因 NaN 失稳
        pre_fill_value = 0.5 if model_type == "tree" else 0
        pre_fill = {"class": "Fillna", "kwargs": {"fields_group": "feature", "fill_value": pre_fill_value}}
        base_infer.append(pre_fill)
        base_learn.append(pre_fill)
        base_infer.append(feat_neutralize)
        base_learn.append(feat_neutralize)
        if renormalize_features_after_neutralize:
            base_infer.append(norm_cfg)
            base_learn.append(norm_cfg)
            post_fill_kwargs = {"fields_group": "feature"}
            if model_type == "tree":
                post_fill_kwargs["fill_value"] = 0.5
            elif pre_fill_value is not None:
                post_fill_kwargs["fill_value"] = pre_fill_value
            base_infer.append({"class": "Fillna", "kwargs": post_fill_kwargs})
            base_learn.append({"class": "Fillna", "kwargs": post_fill_kwargs})
    else:
        # 非中性化流派：先 Fillna 收尾
        fill_value = 0.5 if model_type == "tree" else None
        fill_kwargs = {"fields_group": "feature"}
        if fill_value is not None:
            fill_kwargs["fill_value"] = fill_value
        base_infer.append({"class": "Fillna", "kwargs": fill_kwargs})
        base_learn.append({"class": "Fillna", "kwargs": fill_kwargs})

    # 4. 对称正交化（仅 linear/nn，消除共线性）
    if symmetric_orthogonalization and model_type != "tree":
        feat_ortho = {
            "class": "CSSymmetricOrthogonalize",
            "module_path": "qlworks.processors.orthogonalize",
            "kwargs": {"fields_group": "feature"},
        }
        base_infer.append(feat_ortho)
        base_learn.append(feat_ortho)

    return base_infer, base_learn


def create_dataset_from_handler(handler, segments):
    """
    功能概述：
    - 从 Handler 构建 DatasetH，并支持动态切换 segment。
    输入：
    - handler: Qlib DataHandler 对象。
    - segments: 数据切分配置，如 {"train": ("2020-01-01", "2020-06-30"), ...}。
    输出：
    - DatasetH 对象。
    """
    from qlib.data.dataset import DatasetH

    dataset = DatasetH(handler, segments)
    return dataset


def create_alpha158_dataset(
    instruments: str | list = INSTRUMENTS,
    start_time: str = "2020-01-01",
    end_time: str = "2020-12-31",
    fit_start_time: str = "2020-01-01",
    fit_end_time: str = "2020-06-30",
    freq: str = "day",
    infer_processors: Optional[list] = None,
    learn_processors: Optional[list] = None,
    segments: Optional[Dict[str, tuple]] = None,
    model_type: str = "tree",
    normalize_features: bool = True,
    normalize_labels: bool = False,
    neutralize_labels: bool = False,
    neutralize_features: bool = False,
    renormalize_features_after_neutralize: Optional[bool] = None,
    **kwargs,
):
    """
    功能概述：
    - 构建 Alpha158 标准数据集，适合树模型（如 LightGBM/XGBoost）。
    输入：
    - 股票池、时间区间、切分配置。
    输出：
    - `(handler, dataset)` 二元组。
    边界条件：
    - 如果处理器未指定，自动根据模型类型匹配最佳流水线。
    性能/安全注意事项：
    - 使用 Qlib 内置的 Alpha158 处理器，无需手动配置。
    """
    from qlib.contrib.data.handler import Alpha158

    if infer_processors is None and learn_processors is None:
        infer_processors, learn_processors = _build_processors(
            model_type=model_type,
            normalize_features=normalize_features,
            neutralize_features=neutralize_features,
            renormalize_features_after_neutralize=renormalize_features_after_neutralize,
            normalize_labels=normalize_labels,
            neutralize_labels=neutralize_labels,
            symmetric_orthogonalization=False,
        )
    
    segments = segments or {
        "train": (fit_start_time, fit_end_time),
        "valid": ("2020-07-01", "2020-09-30"),
        "test": ("2020-10-01", end_time),
    }
    handler = Alpha158(
        instruments=instruments,
        start_time=start_time,
        end_time=end_time,
        fit_start_time=fit_start_time,
        fit_end_time=fit_end_time,
        freq=freq,
        infer_processors=infer_processors,
        learn_processors=learn_processors,
    )
    dataset = create_dataset_from_handler(handler, segments)
    return handler, dataset


def create_custom_dataset(
    instruments: str | list = INSTRUMENTS,
    feature_bundle: Optional[FeatureBundle] = None,
    custom_features: Optional[Dict[str, str]] = None,
    custom_labels: Optional[Dict[str, str]] = None,
    feature_cache: Optional[CustomFeatureCache] = None,
    selected_feature_names: Optional[List[str]] = None,
    factor_cache_names: Optional[List[str]] = None,
    start_time: str = "2020-01-01",
    end_time: str = "2020-12-31",
    fit_start_time: str = "2020-01-01",
    fit_end_time: str = "2020-06-30",
    freq: str = "day",
    model_type: str = "tree", # ["tree", "linear", "nn"]
    normalize_features: bool = True,  # 是否对特征 X 进行标准化
    neutralize_features: bool = False, # 是否对特征 X 进行中性化
    renormalize_features_after_neutralize: Optional[bool] = None, # 特征中性化后是否再次标准化
    normalize_labels: bool = False,    # 是否对标签 Y 进行分位数化
    neutralize_labels: bool = False,   # 是否对标签 Y 进行中性化
    infer_processors: Optional[list] = None,
    learn_processors: Optional[list] = None,
    segments: Optional[Dict[str, tuple]] = None,
    use_dynamic_filter: bool = False,
    symmetric_orthogonalization: bool = False,
    neutralize_industry_field: str = "sw_l1",
):
    """
    功能概述：
    - 构建完全自定义的数据集，支持传入 FeatureBundle 或 任意因子表达式字典。
    - 优先从 factor_data/warehouse 加载已有的单因子 parquet 文件
    - warehouse 中没有的因子才使用表达式构建
    
    加载顺序：
    1. warehouse/{因子名}/{年份}.parquet (已有单因子文件)
    2. factor_cache_names 中定义的表达式
    3. feature_bundle 中定义的表达式
    
    输入：
    - feature_bundle: 来自 builder.py 的 FeatureBundle 对象 (推荐)。
    - custom_features: 特征字典，格式如 `{"MA5": "Mean($close, 5)"}` (作为备选)。
    - custom_labels: 标签字典，格式如 `{"LABEL": "Ref($close, -2)/$close - 1"}`。
    输出：
    - `(handler, dataset)` 二元组。
    边界条件：
    - feature_bundle 优先级高于 custom_features/custom_labels。
    性能/安全注意事项：
    - 使用底层的 DataHandlerLP 灵活组装，完全兼容 Qlib 的 Processor 流水线。
    """
    from qlib.data.dataset.handler import DataHandlerLP
    from qlib.contrib.data.handler import check_transform_proc

    if feature_cache is None:
        feature_cache = build_custom_feature_cache(
            instruments=instruments,
            feature_bundle=feature_bundle,
            custom_features=custom_features,
            custom_labels=custom_labels,
            factor_cache_names=factor_cache_names,
            start_time=start_time,
            end_time=end_time,
            freq=freq,
            use_dynamic_filter=use_dynamic_filter,
        )

    data_loader_config = _build_mixed_loader_config(
        feature_cache=feature_cache,
        selected_feature_names=selected_feature_names,
        feature_exprs=[],
        feature_names=[],
        label_exprs=feature_cache.label_exprs,
        label_names=feature_cache.label_names,
        freq=feature_cache.freq,
        start_time=start_time,
        end_time=end_time,
    )

    if infer_processors is None and learn_processors is None:
        infer_processors, learn_processors = _build_processors(
            model_type=model_type,
            normalize_features=normalize_features,
            neutralize_features=neutralize_features,
            renormalize_features_after_neutralize=renormalize_features_after_neutralize,
            normalize_labels=normalize_labels,
            neutralize_labels=neutralize_labels,
            symmetric_orthogonalization=symmetric_orthogonalization,
            neutralize_industry_field=neutralize_industry_field,
        )
    
    segments = segments or {
        "train": (fit_start_time, fit_end_time),
        "valid": ("2020-07-01", "2020-09-30"),
        "test": ("2020-10-01", end_time),
    }

    # 核心：将 fit_start_time 和 fit_end_time 注入到需要它们的 Processor 中（如 RobustZScoreNorm）
    infer_processors = check_transform_proc(infer_processors, fit_start_time, fit_end_time)
    learn_processors = check_transform_proc(learn_processors, fit_start_time, fit_end_time)

    # 使用已解析的股票列表替代字符串别名（如 "csi500"），
    # 防止 Qlib 内置 instrument provider 解析 PIT 格式失败的问题
    _resolved_instruments = feature_cache.resolved_instruments
    handler = DataHandlerLP(
        instruments=_resolved_instruments or instruments,
        start_time=start_time,
        end_time=end_time,
        data_loader=data_loader_config,
        infer_processors=infer_processors,
        learn_processors=learn_processors,
    )
    dataset = create_dataset_from_handler(handler, segments)
    return handler, dataset


def create_alpha360_dataset(
    instruments=INSTRUMENTS,
    start_time: str = "2020-01-01",
    end_time: str = "2020-12-31",
    fit_start_time: str = "2020-01-01",
    fit_end_time: str = "2020-06-30",
    freq: str = "day",
    infer_processors: Optional[list] = None,
    learn_processors: Optional[list] = None,
    segments: Optional[Dict[str, tuple]] = None,
):
    """
    功能概述：
    - 构建 Alpha360 标准数据集，适合深度学习或高维表达能力更强的模型。
    输入：
    - 股票池、时间区间、切分配置。
    输出：
    - `(handler, dataset)` 二元组。
    边界条件：
    - 需要更高内存与计算资源。
    性能/安全注意事项：
    - 推荐在资源允许时使用，并优先配合批量缓存。
    - 注意：对于 Alpha360 的量价序列特征，通常不做截面中性化，
      而是保持时序原始比例，由深度学习模型（如时序网络）自行提取截面和时序模式。
    """
    from qlib.contrib.data.handler import Alpha360

    infer_processors = infer_processors or [
        {"class": "RobustZScoreNorm", "kwargs": {"fields_group": "feature", "clip_outlier": True}},
        {"class": "Fillna", "kwargs": {"fields_group": "feature"}},
    ]
    learn_processors = learn_processors or [
        {"class": "DropnaLabel"},
        {"class": "RobustZScoreNorm", "kwargs": {"fields_group": "feature", "clip_outlier": True}},
        {"class": "Fillna", "kwargs": {"fields_group": "feature"}},
    ]
    
    segments = segments or {
        "train": (fit_start_time, fit_end_time),
        "valid": ("2020-07-01", "2020-09-30"),
        "test": ("2020-10-01", end_time),
    }
    handler = Alpha360(
        instruments=instruments,
        start_time=start_time,
        end_time=end_time,
        fit_start_time=fit_start_time,
        fit_end_time=fit_end_time,
        freq=freq,
        infer_processors=infer_processors,
        learn_processors=learn_processors,
    )
    dataset = create_dataset_from_handler(handler, segments)
    return handler, dataset
 
class DebuggablePipeline: 
    def __init__(self, processors, name='pipeline'): 
        self.processors = processors 
        self.name = name 
    def __call__(self, df): 
        import sys 
        for i, proc in enumerate(self.processors): 
            before = df.shape 
            try: 
                df = proc(df) 
            except Exception as e: 
                raise RuntimeError(f'[{self.name}] step {i} failed: {e}') 
            after = df.shape 
            if before[1] != after[1]: 
                print(f'[DBG] [{self.name}] step {i}: cols {before[1]} to ', file=sys.stderr) 
        return df 


if __name__ == "__main__":
    print("=== features/dataset.py 独立调用示例 ===")

    try:
        import qlib
        from qlworks.config import QLIB_DATA_DIR
        qlib.init(provider_uri=str(QLIB_DATA_DIR), region="cn")

        print("\n[1] 开始构建 Alpha158 数据集 (Handler + DatasetH)...")
        handler, dataset = create_alpha158_dataset(
            instruments=["600000.SH"],
            start_time="2020-01-02",
            end_time="2020-01-31",
            fit_start_time="2020-01-02",
            fit_end_time="2020-01-15"
        )

        print("\n[2] 数据集构建成功！")
        print("提取训练集 (Train Frame) 的前两行：")
        df_train = dataset.prepare("train")
        print(df_train.head(2))

    except Exception as e:
        print(f"\n[!] 演示跳过：{e} (需确保 pyqlib 安装且有本地数据)")
