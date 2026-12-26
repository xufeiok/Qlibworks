"""
单因子评测主引擎：编排从数据加载到报告输出的完整流水线。
"""

import logging
import warnings
from pathlib import Path
from typing import Optional, Sequence
import numpy as np
import pandas as pd
import duckdb

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", message="overflow encountered")

logger = logging.getLogger(__name__)

from .config import EvalConfig, DEFAULT_CONFIG
from .preprocessor import preprocess_factor
from .label_pipeline import build_dk_label
from .factor_def import DataQualityReport
from .ic_analysis import calc_daily_ic, calc_ic_stats, calc_decay_analysis, calc_rankic_series
from .ic_analysis import calc_ic_half_life, calc_rolling_ic_stability
from .group_analysis import (
    quantile_returns, long_short_returns, calc_ls_stats,
    calc_group_avg_returns, calc_monotonicity_score, calc_turnover,
    calc_holding_period_returns,
)
from .robustness import test_sub_periods, test_sub_pools
from .scenario_analysis import (
    test_by_market_cap_buckets,
    test_by_market_regime,
    test_by_industry_sector,
    bivariate_sort,
    residual_factor_test,
    size_neutral_test,
)
from .report_generator import FactorReportGenerator
from .factor_selector import (
    evaluate_qualification, update_factor_tier,
    update_factor_registry, handle_candidate_pool_entry,
)
from .lifecycle import LifecycleManager
from .factor_store import FactorStore
from .ic_analysis import calc_fama_macbeth, calc_newey_west_tstat, calc_ic_bootstrap_ci, calc_lo_adjusted_sharpe
from .group_analysis import filter_ashare_constraints, calc_capacity_analysis, calc_group_cumulative_returns
from .group_analysis import calc_q1_q10_significance, calc_monotonicity_rank
from .statistical_tests import calc_factor_statistical_tests
from .risk_analysis import calc_var_cvar
from .config import EXTREME_EVENTS


def plan_walk_forward_windows(
    total_days: int,
    train_days: int,
    valid_days: int,
    step_days: int,
    purge_days: int,
    embargo_days: int,
    min_folds: int = 2,
    min_train_days: int = 252,
    min_valid_days: int = 63,
    adaptive: bool = True,
):
    """按可用样本长度规划 Walk-Forward 窗口，必要时收缩每折长度以凑够折数。

    入参:
        total_days: 面板覆盖的交易日总数。
        train_days / valid_days / step_days: 标准配置下的训练段、验证段、滑动步长（交易日）。
        purge_days / embargo_days: 训练尾剔除与验证前冷却（交易日），收缩时一律保留。
        min_folds: 最少折数（准入门槛）。
        min_train_days / min_valid_days: 收缩时的最短训练段与最短验证段。
        adaptive: 标准配置折不达标时是否允许收缩。

    出参:
        (windows, plan)。windows 是 [(start, train_end, valid_start, valid_end)] 的位置索引；
        plan 记录 mode（default / adaptive / insufficient）、实际使用的段长与折数。

    边界:
        - 保留 purge/embargo；验证段末尾按 total_days-1 截断，不制造越界窗口。
        - 收缩只降验证段长度（并按固定比例同步降训练段），步长取验证段长度使验证段不重叠。
        - 收缩到 min_train_days / min_valid_days 仍凑不够 min_folds 时 mode=insufficient，
          返回可行折数最多的方案（供门槛 fail-closed 并打印真实原因）。
    异常:
        不抛异常；非法入参按 1 折兜底。
    注意:
        该函数只做窗口规划，不做任何数据读取，方向签名与 IC 计算仍由调用方负责。
    """
    total_days = int(total_days)
    train_days = max(int(train_days), 1)
    valid_days = max(int(valid_days), 1)
    step_days = max(int(step_days), 1)
    purge_days = max(int(purge_days), 0)
    embargo_days = max(int(embargo_days), 0)
    min_folds = max(int(min_folds), 1)

    def _build(t_days: int, v_days: int, s_days: int):
        out = []
        start = 0
        while start + t_days + v_days <= total_days:
            train_end = start + t_days - 1 - purge_days
            valid_start = start + t_days + embargo_days
            if train_end < 0 or valid_start >= total_days:
                break
            out.append((
                start,
                train_end,
                valid_start,
                min(valid_start + v_days - 1, total_days - 1),
            ))
            start += s_days
        return out

    windows = _build(train_days, valid_days, step_days)
    plan = {
        "mode": "default",
        "train_days": train_days,
        "valid_days": valid_days,
        "step_days": step_days,
        "purge_days": purge_days,
        "embargo_days": embargo_days,
        "n_folds": len(windows),
        "min_folds": min_folds,
        "total_days": total_days,
    }
    if len(windows) >= min_folds or not adaptive:
        if len(windows) < min_folds:
            plan["mode"] = "insufficient"
        return windows, plan

    # 自适应收缩：验证段按 21 交易日（约一个月）为步长向下试探，取第一个满足 min_folds 的方案，
    # 即"能满足折数前提下尽量长的验证段"，避免把验证段压到最短而让 ICIR 剧烈波动。
    ratio = train_days / float(valid_days)
    best_windows = windows
    best_plan = dict(plan)
    v = int(valid_days) - 21
    while v >= int(min_valid_days):
        t = max(int(min_train_days), int(round(v * ratio)))
        cand = _build(t, v, v)
        if len(cand) >= min_folds:
            return cand, {
                "mode": "adaptive",
                "train_days": t,
                "valid_days": v,
                "step_days": v,
                "purge_days": purge_days,
                "embargo_days": embargo_days,
                "n_folds": len(cand),
                "min_folds": min_folds,
                "total_days": total_days,
                "shrunk": True,
            }
        if len(cand) >= len(best_windows):
            best_windows, best_plan = cand, {
                **best_plan,
                "mode": "insufficient",
                "train_days": t,
                "valid_days": v,
                "step_days": v,
                "n_folds": len(cand),
            }
        v -= 21
    best_plan["mode"] = "insufficient"
    best_plan["n_folds"] = len(best_windows)
    return best_windows, best_plan


class FactorEvaluator:
    """单因子评测器（集成生命周期 + 候选池 + 三级分类导出）。"""

    def __init__(self, config=None):
        self.config = config or DEFAULT_CONFIG
        self._lifecycle = None
        self._qinited = False

    @property
    def lifecycle(self):
        if self._lifecycle is None:
            self._lifecycle = LifecycleManager(self.config.registry_dir)
        return self._lifecycle

    def load_data(self, factor_expr, factor_name, instruments=None,
                  start_time=None, end_time=None, extra_fields=None):
        """加载因子数据和标签。"""
        store = FactorStore(self.config)
        sd = start_time or self.config.start_time
        ed = end_time or self.config.end_time

        try:
            df = store.load(factor_name, factor_expr, sd, ed)
            label_df = self._load_labels(sd, ed)
            if label_df is not None:
                df = df.join(label_df, how="inner")
            return df.reset_index()
        except (FileNotFoundError, RuntimeError):
            pass

        return self._load_via_qlib(factor_expr, factor_name, instruments, sd, ed, extra_fields)

    def _load_labels(self, start_time, end_time):
        """加载标签收益率。

        优先通过本地 Qlib 数据计算标签收益率（含复权价格）。
        如果 Qlib 不可用，回退到 ClickHouse 实时查询 close/open 数据。
        """
        logger.info("[标签] 计算标签收益率...")
        label_col = self.config.label_name

        # ── 路径 A：Qlib 路径 ──
        try:
            import qlib
            from qlib.config import REG_CN
            from qlib.data import D
            from qlworks.config import QLIB_DATA_DIR

            if not self._qinited:
                qlib.init(provider_uri=str(QLIB_DATA_DIR), region=REG_CN)
                self._qinited = True
            # Windows 强制单线程，避免 joblib multiprocessing 死锁
            from qlib.config import C as _QC
            _QC.dataloader_workers = 1
            _QC.joblib_backend = "threading"

            # 从 instruments 读取股票列表（使用 config.instruments 指定的股票池）
            from qlworks.pipeline_config import INSTRUMENTS

            pool_name = getattr(self.config, "instruments", INSTRUMENTS)
            ins_file = Path(str(QLIB_DATA_DIR)) / "instruments" / f"{pool_name}.txt"
            if not ins_file.exists():
                raise FileNotFoundError(f"股票池文件不存在: {ins_file}")
            all_ins = []
            if ins_file.exists():
                with open(ins_file, encoding="utf-8") as f:
                    for line in f:
                        parts = line.strip().split()
                        if parts:
                            all_ins.append(parts[0])
            if not all_ins:
                return None

            # 分批查询 qlib（每次 2000 只，避免内存爆炸）
            st = pd.Timestamp(start_time) - pd.Timedelta(days=30)
            et = end_time
            all_parts = []
            batch_size = 2000
            logger.info(f"[标签] 开始加载 {len(all_ins)} 只股票数据（{batch_size} 只/批）")
            for i in range(0, len(all_ins), batch_size):
                batch = all_ins[i:i + batch_size]
                try:
                    df_batch = D.features(batch, ["$close", "$open"], str(st)[:10], et)
                    if not df_batch.empty and len(df_batch) > 10:
                        all_parts.append(df_batch)
                except Exception:
                    continue

            if all_parts:
                df = pd.concat(all_parts)

                if isinstance(df.columns, pd.MultiIndex):
                    df.columns = [c[0] for c in df.columns]

                df = df.reset_index()
                df["datetime"] = pd.to_datetime(df["datetime"])
                df["instrument"] = df["instrument"].astype(str)
                df = df.rename(columns={"$close": "close", "$open": "open"})
                # 将 qlib 列名映射为 DuckDB 可识别的列名
                df = df.rename(columns={"instrument": "ts_code", "datetime": "trade_date"})

                result = self._compute_labels_via_duckdb(df, label_col, start_time, end_time)
                if result is not None:
                    logger.info(f"[标签] Qlib 标签: {len(result)} 行, "
                                f"{result.index.get_level_values('instrument').nunique()} 只股票")
                    return result

        except ImportError:
            logger.info("[标签] Qlib 未安装，切换到 ClickHouse 路径计算标签...")
        except Exception as e:
            logger.warning(f"[标签] Qlib 路径失败: {e}，切换到 ClickHouse 路径...")

        # ── 路径 B：ClickHouse 后备（通过 QuantDataAPI 查询复权 close/open） ──
        try:
            from qlworks.data import QuantDataAPI
            api = QuantDataAPI()
            # 用 factor_store 的复权 SQL 获取前复权 close/open
            adj_sql = f"""SELECT p.ts_code AS ts_code, p.trade_date AS trade_date,
       CAST(p.close * a.adj_factor / latest.adj_factor AS DOUBLE) AS close,
       CAST(p.open * a.adj_factor / latest.adj_factor AS DOUBLE) AS open
FROM daily_prices p
JOIN daily_adj_factors a ON p.ts_code=a.ts_code AND p.trade_date=a.trade_date
JOIN (SELECT ts_code, argMax(adj_factor, trade_date) AS adj_factor FROM daily_adj_factors GROUP BY ts_code) latest ON p.ts_code=latest.ts_code
WHERE p.trade_date>='{pd.Timestamp(start_time) - pd.Timedelta(days=60):%Y-%m-%d}' AND p.trade_date<='{end_time}'
ORDER BY p.ts_code, p.trade_date"""
            raw = api.query(adj_sql)
            if raw is None or raw.empty:
                logger.warning("[标签] ClickHouse 查询返回空数据")
                return None

            raw["trade_date"] = pd.to_datetime(raw["trade_date"])
            logger.info(f"[标签] ClickHouse OHLCV 数据: {len(raw)} 行, {raw['ts_code'].nunique()} 只股票")

            result = self._compute_labels_via_duckdb(raw, label_col, start_time, end_time)
            if result is not None:
                logger.info(f"[标签] ClickHouse 标签: {len(result)} 行, "
                            f"{result.index.get_level_values('instrument').nunique()} 只股票")
                return result

        except Exception as e:
            logger.warning(f"[标签] ClickHouse 后备也失败: {e}")

        return None

    def _compute_labels_via_duckdb(self, df: pd.DataFrame, label_col: str,
                                    start_time: str, end_time: str) -> Optional[pd.DataFrame]:
        """通用的 DuckDB 标签计算逻辑。

        Args:
            df: 含 ts_code / trade_date / close / open 列的 DataFrame
            label_col: 标签列名
            start_time / end_time: 评测时间区间

        Returns:
            MultiIndex [instrument, datetime] 的 DataFrame，仅含 label_col 列
        """
        try:
            conn = duckdb.connect()
            conn.register("_raw", df)
            label_expr = self.config.label_expr
            # 转义 $ 变量为 DuckDB 列名
            label_expr = label_expr.replace("$close", "close").replace("$open", "open")
            # Ref(col, -N) → LEAD(col, N) OVER (...), Ref(col, N) → LAG(col, N) OVER (...)
            import re as _re
            def _translate_ref(m):
                col = m.group(1)
                off = int(m.group(2))
                if off < 0:
                    return f"LEAD({col}, {-off}) OVER (PARTITION BY ts_code ORDER BY trade_date)"
                else:
                    return f"LAG({col}, {off}) OVER (PARTITION BY ts_code ORDER BY trade_date)"
            label_expr = _re.sub(r"Ref\((\w+),\s*(-?\d+)\)", _translate_ref, label_expr)
            r = conn.execute(f"""
                SELECT ts_code AS instrument, trade_date AS datetime,
                       {label_expr} AS {label_col}
                FROM _raw
                WHERE ts_code IS NOT NULL AND trade_date IS NOT NULL
                ORDER BY ts_code, trade_date
            """).df()
            conn.close()

            if r.empty:
                return None
            r["datetime"] = pd.to_datetime(r["datetime"])
            # 过滤 inf/-inf，并裁剪极端值（避免开源/除零产生的异常收益率污染统计）
            r[label_col] = r[label_col].replace([np.inf, -np.inf], np.nan)
            r[label_col] = r[label_col].clip(-1.0, 10.0)  # -100% ~ +1000%，裁掉明显异常值
            r = r.set_index(["instrument", "datetime"])
            r = r[r.index.get_level_values("datetime") >= start_time]
            r = r[r.index.get_level_values("datetime") <= end_time]
            return r[[label_col]]
        except Exception as e:
            logger.warning(f"[标签] DuckDB 标签计算失败: {e}")
            return None

    def _load_via_qlib(self, factor_expr, factor_name, instruments, st, et, extra_fields):
        """通过 Qlib D.features() 加载数据。"""
        import qlib
        from qlib.config import REG_CN
        from qlib.data import D
        from qlworks.config import QLIB_DATA_DIR

        if not self._qinited:
            qlib.init(provider_uri=str(QLIB_DATA_DIR), region=REG_CN)
            self._qinited = True
        # Windows 强制单线程
        from qlib.config import C as _QC
        _QC.dataloader_workers = 1
        _QC.joblib_backend = "threading"

        from qlworks.pipeline_config import INSTRUMENTS

        pool_name = getattr(self.config, "instruments", INSTRUMENTS)
        ifile = Path(str(QLIB_DATA_DIR)) / "instruments" / f"{pool_name}.txt"
        pool = []
        if ifile.exists():
            with open(ifile, encoding="utf-8") as f:
                for line in f:
                    p = line.strip().split()
                    if p: pool.append(p[0])
        if not pool:
            raise ValueError(f"股票池为空: {ifile}")
        pool = pool[:300]

        all_fields = [factor_expr] + [self.config.label_expr]
        field_names = [factor_name, self.config.label_name]
        if extra_fields:
            all_fields.extend(extra_fields.values())
            field_names.extend(extra_fields.keys())

        df = D.features(pool, all_fields, st, et)
        if df.empty:
            raise ValueError(f"未提取到数据: {factor_expr}")

        if isinstance(df.columns, pd.MultiIndex):
            raw_names = [c[0] for c in df.columns]
        else:
            raw_names = list(df.columns)

        rename = {r: n for r, n in zip(all_fields, field_names) if r in raw_names}
        df = df.rename(columns=rename)
        df.columns = [rename.get(c, c) for c in raw_names]

        df = df.reset_index()
        df["datetime"] = pd.to_datetime(df["datetime"])
        df["instrument"] = df["instrument"].astype(str)
        return df.sort_values(["datetime", "instrument"]).reset_index(drop=True)

    def evaluate(self, factor_name, df, extra_config=None,
                 category="satellite", skip_candidate_pool=True,
                 report_extras=True, factor_expr=None):
        """对单因子执行完整评测流水线。

        Args:
            factor_expr: 因子表达式文本（可选）。传入后报告会多一段"本因子用了
                哪些算子、每个怎么算"，释义取自 operator_spec；不传则该段不出现。
            skip_candidate_pool: 默认 True（P0-1 单一准入通道，2026-10-12 单脚本化）。
                候选池仅由 factor_screen.py --admit 三关检验写入，
                evaluate() 只写 registry + qualified_factors 分档。
        """
        config = self.config
        if extra_config:
            for k, v in extra_config.items():
                if hasattr(config, k):
                    setattr(config, k, v)

        factor_col, label_col = factor_name, config.label_name

        # 1. 预处理
        preproc_cfg = {
            "winsorize_method": config.winsorize_method,
            "winsorize_threshold": config.winsorize_threshold,
            "standardize_method": config.standardize_method,
            "neutralization": config.neutralization,
        }
        ic_col = "sw_l1" if "sw_l1" in df.columns else None
        mc_col = "circ_mv" if "circ_mv" in df.columns else None
        df_proc = preprocess_factor(df, factor_col, ic_col, mc_col, preproc_cfg)
        preproc_info = {
            "去极值": config.winsorize_method,
            "标准化": config.standardize_method,
            "中性化": config.neutralization,
        }

        # 1b. A 股交易约束过滤（涨跌停/停牌/滑点）
        if config.filter_suspended or config.limit_up_pct is not None:
            df_proc = filter_ashare_constraints(
                df_proc, factor_name,
                limit_up_pct=config.limit_up_pct,
                limit_down_pct=config.limit_down_pct,
                filter_suspended=config.filter_suspended,
            )

        # 1c. 标签 DK_L 口径：行业+市值中性化残差标签（对齐训练端 neutralize_labels）。
        #     中性化标签仅用于 IC/ICIR/方向类相关性指标；多空分层等金额口径仍用原始标签。
        neu_label_col = config.label_name + "_NEU"
        ic_label_col = label_col
        if config.label_neutralize_ic:
            try:
                df_proc[neu_label_col] = build_dk_label(
                    df_proc, label_col,
                    ic_col if ic_col else "sw_l1",
                    mc_col if mc_col else "circ_mv",
                    quantile_norm=False,
                    strict_exposures=True,
                )
                if df_proc[neu_label_col].notna().sum() >= 30:
                    ic_label_col = neu_label_col
                else:
                    raise RuntimeError("中性化标签有效样本不足")
            except Exception as e:
                logger.error(f"[标签] 中性化失败，停止该因子评测: {e}")
                raise RuntimeError(f"标签中性化失败: {e}") from e

        # 2. IC 分析：主口径（中性化残差标签，对齐训练端）+ raw 参考口径并列。
        #    raw IC 衡量对原始收益的预测力，neu IC 衡量对纯 alpha 残差收益的预测力。
        logger.info(f"[{factor_name}] 开始计算 IC 序列（标签口径: {ic_label_col}）...")
        raw_ic_series = calc_daily_ic(df_proc, factor_col, label_col, config.ic_method)
        raw_stats = calc_ic_stats(
            raw_ic_series, config.ic_annual_factor, horizon=config.label_horizon
        )

        if ic_label_col == neu_label_col:
            ic_series = calc_daily_ic(df_proc, factor_col, neu_label_col, config.ic_method)
            ic_stats = calc_ic_stats(
                ic_series, config.ic_annual_factor, horizon=config.label_horizon
            )
            ic_stats["raw_ic_mean"] = raw_stats["ic_mean"]
            ic_stats["raw_icir"] = raw_stats["icir"]
            ic_stats["raw_icir_nw"] = raw_stats["icir_nw"]
            ic_stats["raw_win_rate"] = raw_stats["win_rate"]
            ic_stats["label_basis"] = "neutralized"
        else:
            ic_series = raw_ic_series
            ic_stats = raw_stats
            ic_stats["label_basis"] = "raw"
        logger.info(f"[{factor_name}] IC 计算完成, 有效日期={len(ic_series.dropna())}")
        logger.info(f"[{factor_name}] IC 统计: mean={ic_stats['ic_mean']:.4f}, icir={ic_stats['icir']:.4f}, "
                    f"icir_nw={ic_stats.get('icir_nw', 0):.4f} | raw_ic={raw_stats['ic_mean']:.4f}")

        # 2b. 行业中性 Rank IC（如果数据含 sw_l1 列）
        industry_ic_series = None
        if "sw_l1" in df_proc.columns:
            try:
                industry_ic_series = calc_rankic_series(df_proc, factor_col, label_col, group_col="sw_l1")
                ic_ind = calc_ic_stats(
                    industry_ic_series, config.ic_annual_factor,
                    horizon=config.label_horizon,
                )
                ic_stats["industry_ic_mean"] = ic_ind["ic_mean"]
                ic_stats["industry_icir"] = ic_ind["icir"]
            except Exception:
                pass

        # 3. 分层回测
        logger.info(f"[{factor_name}] 开始分层回测...")
        q_df = quantile_returns(df_proc, factor_col, label_col, config.quantiles)
        group_means = calc_group_avg_returns(q_df) if not q_df.empty else pd.Series()
        mono = calc_monotonicity_score(q_df) if not q_df.empty else 0.0
        mono_rank = calc_monotonicity_rank(q_df) if not q_df.empty else 0.0
        ic_stats["monotonicity"] = round(mono, 4)
        ic_stats["monotonicity_rank"] = mono_rank

        # 3a. 分层净值曲线（10条分位组累计净值）
        decile_nav = (
            calc_group_cumulative_returns(q_df, config.label_horizon)
            if report_extras and not q_df.empty else pd.DataFrame()
        )
        logger.info(f"[{factor_name}] 分层回测完成, shape={decile_nav.shape}")

        # 使用统一成本模型（入场+出场+冲击 = 单腿完整往返成本），供深评与
        # 多期持有收益分析共用；多空两腿按 2 × 换手 × 单腿往返成本扣费。
        cost_model = config.transaction_cost_model()
        total_bps = cost_model.round_trip_per_leg_bps
        # 主多空按因子 IC 方向构建（负 IC 因子做多低值组=反转信号），
        # 收益恒表示“按信号正确方向使用”的收益；毛/净两套口径并存：
        #   gross：未扣费纯 alpha 口径，用于观察因子理论价差；
        #   net ：按真实成分换手扣除两腿成本后的净超额，供评分与入库判定使用。
        _ic_dir = 1.0 if ic_stats.get("ic_mean", 0) >= 0 else -1.0
        if _ic_dir >= 0:
            ls_df_gross = long_short_returns(q_df, config.quantiles - 1, 0, cost=0.0)
            ls_df_net = long_short_returns(
                q_df, config.quantiles - 1, 0, cost_model=cost_model
            )
        else:
            ls_df_gross = long_short_returns(q_df, 0, config.quantiles - 1, cost=0.0)
            ls_df_net = long_short_returns(
                q_df, 0, config.quantiles - 1, cost_model=cost_model
            )
        ls_stats = calc_ls_stats(ls_df_net, config.ic_annual_factor, config.label_horizon)
        gross_stats = calc_ls_stats(ls_df_gross, config.ic_annual_factor, config.label_horizon)
        ls_stats["annual_return_gross"] = gross_stats["annual_return"]
        ls_stats["sharpe_gross"] = gross_stats["sharpe"]
        ls_stats["direction_sign"] = _ic_dir
        ls_stats["monotonicity"] = round(mono, 4)
        ls_stats["monotonicity_rank"] = mono_rank
        # 保留旧字段供既有报告读取，同时补清晰口径与版本，避免把单腿往返当单边费率。
        ls_stats["cost_per_side_bps"] = round(total_bps, 2)
        ls_stats["round_trip_per_leg_bps"] = round(total_bps, 2)
        ls_stats["cost_model_version"] = cost_model.version()
        ls_stats["cost_model"] = {
            "entry_bps": cost_model.entry_bps,
            "exit_bps": cost_model.exit_bps,
            "impact_bps": cost_model.impact_bps,
            "round_trip_per_leg_bps": total_bps,
        }
        ls_stats["average_turnover"] = (
            round(float(ls_df_net["turnover"].mean()), 6)
            if not ls_df_net.empty and "turnover" in ls_df_net.columns else None
        )
        # [2026-10-15 修复] annual_return 已是百分数数值（calc_ls_stats 内 ×100），
        # 不能用 :.2% 再次 ×100（会显示 -1371% 类虚值）
        logger.info(f"[{factor_name}] 多空收益: {ls_stats.get('annual_return', 0):.2f}%, "
                    f"夏普: {ls_stats.get('sharpe', 0):.2f}")

        turnover_stats = calc_turnover(q_df) if not q_df.empty else {}
        logger.info(f"[{factor_name}] 计算衰减分析...")
        decay_df = calc_decay_analysis(df_proc, factor_col, label_col) if not df_proc.empty else pd.DataFrame()
        logger.info(f"[{factor_name}] 衰减分析完成, 行数={len(decay_df)}")

        # 3b. 多期持有收益分析（不同调仓周期的因子表现）
        hpr_df = (
            calc_holding_period_returns(
                df_proc, factor_col, label_col, config.quantiles,
                horizons=[1, 5, 10, 20], cost_model=cost_model,
            )
            if report_extras and not df_proc.empty else pd.DataFrame()
        )
        # [2026-10-15 修复] 多期持有“多空收益”按因子方向对齐（负 IC 因子取反转多空），
        # 与摘要卡/稳健性/场景表口径统一；Q1/Q10 收益列保留原始分组收益供观察分层。
        if not hpr_df.empty:
            _ic_sign_hpr = 1.0 if ic_stats.get("ic_mean", 0) >= 0 else -1.0
            if _ic_sign_hpr < 0:
                hpr_df["ls_return"] = -hpr_df["ls_return"]
        best_horizon = 5
        if not hpr_df.empty and hpr_df["ls_return"].notna().any():
            best_row_idx = hpr_df["ls_return"].abs().idxmax()
            best_row = hpr_df.loc[best_row_idx] if best_row_idx is not None else None
            best_horizon = int(best_row["horizon"]) if best_row is not None else 5
            logger.info(f"[多期HPR] {factor_name} 最佳调仓周期={best_horizon}日")

        # 3c. 统计检验：ADF 单位根 + KPSS + Ljung-Box 白噪声（基于因子截面均值）
        stat_tests = {}
        if report_extras:
            try:
                factor_ts = df_proc.groupby("datetime")[factor_col].mean()
                stat_tests = calc_factor_statistical_tests(factor_ts)
            except Exception as e:
                logger.warning(f"[统计检验] {factor_name} 跳过: {e}")

        # 3d. IC 半衰期
        ic_half_life = {}
        if report_extras:
            try:
                ic_half_life = calc_ic_half_life(ic_series)
            except Exception as e:
                logger.warning(f"[IC半衰期] {factor_name} 跳过: {e}")

        # 3e. 滚动 IC 稳定性
        rolling_ic_stability = {}
        if report_extras:
            try:
                rolling_ic_stability = calc_rolling_ic_stability(
                    ic_series, annual_factor=config.ic_annual_factor
                )
            except Exception as e:
                logger.warning(f"[滚动IC] {factor_name} 跳过: {e}")

        # 3f. VaR / CVaR（基于多空组合收益）
        risk_metrics = {}
        if report_extras:
            try:
                ls_returns = (
                    ls_df_net["ls_return"]
                    if "ls_return" in ls_df_net.columns else pd.Series()
                )
                risk_metrics = calc_var_cvar(ls_returns)
            except Exception as e:
                logger.warning(f"[风险分析] {factor_name} 跳过: {e}")

        # 3g. Q1 vs Q10 差异显著性检验
        q1_q10_sig = {}
        if report_extras:
            try:
                q1_q10_sig = calc_q1_q10_significance(q_df)
            except Exception as e:
                logger.warning(f"[Q1Q10检验] {factor_name} 跳过: {e}")

        # 4. 稳健性检验 — 子时段 + 子股票池
        # [Citadel Alpha Lab] 动态追加「近2年」独立分段：判断近期市场适配度
        periods = list(config.robustness_sub_periods)
        try:
            recent_start = (pd.Timestamp(config.end_time) - pd.DateOffset(years=2)).strftime("%Y-%m-%d")
            periods.append((recent_start, config.end_time))
        except Exception:
            pass
        robustness_df = (
            test_sub_periods(
                df_proc, factor_col, label_col,
                periods,
                config.ic_annual_factor, config.label_horizon,
                ic_series=(raw_ic_series if config.ic_method == "spearman" else None),
                cost_model=cost_model,
            )
            if report_extras else pd.DataFrame()
        )
        if (
            report_extras
            and hasattr(config, 'robustness_sub_pools')
            and config.robustness_sub_pools
        ):
            try:
                from qlworks.data import QuantDataAPI
                api = QuantDataAPI()
                sub_pool_results = test_sub_pools(
                    lambda pool, fields, st, et: api.query(
                        f"SELECT trade_date, ts_code, {', '.join(fields)} FROM daily_prices WHERE trade_date>='{st}' AND trade_date<='{et}'"
                    ),
                    factor_col, label_col,
                    config.instruments,
                    config.start_time, config.end_time,
                    [factor_col, label_col],
                    {factor_col: factor_col, label_col: label_col},
                    config.ic_annual_factor,
                    label_horizon=config.label_horizon,
                    cost_model=cost_model,
                )
                n_pools = len(sub_pool_results) if not sub_pool_results.empty else 0
                if n_pools:
                    logger.info(f"[稳健性] {factor_name} 子股票池检验完成: {n_pools} 个池")
            except Exception as e:
                logger.warning(f"[稳健性] {factor_name} 子股票池检验跳过: {e}")

        # 4b. 场景压力测试 — 分市值、牛熊市、分行业板块
        scenario_results = {}
        if "circ_mv" in df_proc.columns:
            try:
                scenario_results["market_cap_ic"] = test_by_market_cap_buckets(
                    df_proc, factor_col, label_col, "circ_mv",
                    config.quantiles, config.ic_annual_factor, config.label_horizon,
                    cost_model=cost_model,
                )
            except Exception as e:
                logger.warning(f"[场景] 分市值检验跳过: {e}")

        try:
            scenario_results["market_regime"] = test_by_market_regime(
                df_proc, factor_col, label_col,
                quantiles=config.quantiles,
                annual_factor=config.ic_annual_factor,
                label_horizon=config.label_horizon,
                cost_model=cost_model,
            )
        except Exception as e:
            logger.warning(f"[场景] 牛熊分段跳过: {e}")

        if "sw_l1" in df_proc.columns:
            try:
                scenario_results["industry_sector"] = test_by_industry_sector(
                    df_proc, factor_col, label_col, "sw_l1",
                    quantiles=config.quantiles,
                    annual_factor=config.ic_annual_factor,
                    label_horizon=config.label_horizon,
                    cost_model=cost_model,
                )
            except Exception as e:
                logger.warning(f"[场景] 行业板块跳过: {e}")

        # 4c. 控制变量对冲 — 双变量分组 + 残差因子 + 规模分组
        control_results = {}
        if "circ_mv" in df_proc.columns:
            try:
                control_results["bivariate"] = bivariate_sort(
                    df_proc, factor_col, label_col, "circ_mv",
                    primary_n=5, secondary_n=5,
                    annual_factor=config.ic_annual_factor,
                    label_horizon=config.label_horizon,
                )
            except Exception as e:
                logger.warning(f"[控制变量] 双变量分组跳过: {e}")

        try:
            control_cols = []
            if "circ_mv" in df_proc.columns:
                control_cols.append("circ_mv")
            if "sw_l1" in df_proc.columns:
                control_cols.append("sw_l1")
            if control_cols:
                control_results["residual"] = residual_factor_test(
                    df_proc, factor_col, label_col, control_cols,
                    quantiles=config.quantiles,
                    annual_factor=config.ic_annual_factor,
                    label_horizon=config.label_horizon,
                    cost_model=cost_model,
                )
        except Exception as e:
            logger.warning(f"[控制变量] 残差因子跳过: {e}")

        if "circ_mv" in df_proc.columns:
            try:
                control_results["size_neutral"] = size_neutral_test(
                    df_proc, factor_col, label_col, "circ_mv",
                    quantiles=config.quantiles,
                    annual_factor=config.ic_annual_factor,
                    label_horizon=config.label_horizon,
                )
            except Exception as e:
                logger.warning(f"[控制变量] 规模分组跳过: {e}")

        # 5. 等级判定（增强版：含衰减/换手率/覆盖率评分）
        total_dates = df_proc["datetime"].nunique() if "datetime" in df_proc.columns else 0
        n_dates_all = len(ic_series.dropna())
        coverage_pct = n_dates_all / total_dates if total_dates > 0 else 1.0

        # [Citadel Alpha Lab] 计算近2年独立 IC 统计，用于双门槛准入判定
        recent_ic_stats = None
        try:
            recent_start_2y = (pd.Timestamp(config.end_time) - pd.DateOffset(years=2)).strftime("%Y-%m-%d")
            recent_df = df_proc[df_proc["datetime"] >= recent_start_2y]
            if len(recent_df["datetime"].unique()) > 20:
                if config.ic_method == "spearman" and len(ic_series) > 0:
                    _idx = pd.to_datetime(ic_series.index)
                    recent_ic_s = ic_series[_idx >= pd.Timestamp(recent_start_2y)]
                else:
                    recent_ic_s = calc_daily_ic(recent_df, factor_col, ic_label_col)
                recent_ic_stats = calc_ic_stats(
                    recent_ic_s, config.ic_annual_factor,
                    horizon=config.label_horizon,
                )
        except Exception:
            pass

        # [2026-11-20] 近1年 IC 统计：近期有效性 + IC 边际拐点判定（与近2年口径一致）
        recent_1y_ic_stats = None
        try:
            recent_start_1y = (pd.Timestamp(config.end_time) - pd.DateOffset(years=1)).strftime("%Y-%m-%d")
            recent_1y_df = df_proc[df_proc["datetime"] >= recent_start_1y]
            if len(recent_1y_df["datetime"].unique()) > 20:
                if config.ic_method == "spearman" and len(ic_series) > 0:
                    _idx = pd.to_datetime(ic_series.index)
                    recent_1y_ic_s = ic_series[_idx >= pd.Timestamp(recent_start_1y)]
                else:
                    recent_1y_ic_s = calc_daily_ic(recent_1y_df, factor_col, ic_label_col)
                recent_1y_ic_stats = calc_ic_stats(
                    recent_1y_ic_s, config.ic_annual_factor,
                    horizon=config.label_horizon,
                )
        except Exception:
            pass

        qual_result = evaluate_qualification(
            ic_stats, ls_stats, config,
            decay_df=decay_df,
            turnover_stats=turnover_stats,
            coverage_pct=coverage_pct,
            scenario_results=scenario_results,
            control_results=control_results,
            recent_ic_stats=recent_ic_stats,  # 近2年 IC 统计（双门槛准入）
            recent_1y_ic_stats=recent_1y_ic_stats,  # 近1年 IC（近期有效性 + 拐点趋势）
        )
        tier = qual_result["tier"]

        # 5b. 生命周期退化检测 — 对比上次评测记录，持续劣化则自动降级
        consecutive_bad = 0
        if config.enable_lifecycle:
            import json
            reg_path_p = Path(config.registry_dir) / "registry.json"
            if reg_path_p.exists():
                try:
                    with open(reg_path_p, encoding="utf-8") as f:
                        registry = json.load(f)
                    prev = registry.get("factors", {}).get(factor_name, {})
                    prev_ic = prev.get("ic_mean")
                    if prev_ic is not None and prev_ic != 0:
                        is_bad, severity, msg = self.lifecycle.check_degradation(
                            ic_stats["ic_mean"], ic_stats["icir"],
                            prev.get("ic_mean", 0), prev.get("icir", 0),
                        )
                        if severity == "danger":
                            tier = "archive"
                            qual_result["tier"] = "archive"
                            qual_result["reasons"].append(f"生命周期退化: {msg}")
                            logger.warning(f"[生命周期] {factor_name} 严重退化: {msg}")

                    # 监控告警：连续劣化计数（monitor_consecutive_bad）
                    vh = prev.get("version_history", [])
                    if len(vh) >= config.monitor_consecutive_bad:
                        recent = vh[-config.monitor_consecutive_bad:]
                        bad_count = sum(
                            1 for r in recent
                            if abs(r.get("ic_mean", 0)) < config.monitor_ic_warning
                        )
                        if bad_count >= config.monitor_consecutive_bad:
                            consecutive_bad = bad_count
                            logger.warning(
                                f"[监控] {factor_name} 连续{bad_count}次评测IC低于警告阈值"
                            )
                except Exception:
                    pass

        # 6. 报告（按分类，文件名含时间段+时间戳确保每次评测独立）
        report_dir = Path(config.report_dir) / tier
        report_dir.mkdir(parents=True, exist_ok=True)
        gen = FactorReportGenerator(factor_name, str(report_dir),
                                     eval_start=config.start_time,
                                     eval_end=config.end_time)
        html = gen.generate(
            ic_stats=ic_stats, group_means=group_means, ls_stats=ls_stats,
            robustness_df=robustness_df, preprocess_info=preproc_info,
            qual_status=qual_result["qualified"],
            thresholds_info={
                "ic": config.ic_threshold, "icir": config.icir_threshold,
                "win_rate": config.win_rate_threshold,
                "ls_ret": config.ls_annual_return_threshold * 100,
                "ls_sharpe": config.ls_sharpe_threshold,
                "satellite_min": config.satellite_composite_min,
            },
            eval_period={"start": config.start_time, "end": config.end_time},
            label_expr=config.label_expr, decay_df=decay_df,
            turnover_stats=turnover_stats,
            qual_result=qual_result,
            hpr_df=hpr_df,
            decile_nav=decile_nav,
            scenario_results=scenario_results,
            control_results=control_results,
            # 新增：统计检验、IC半衰期、滚动IC稳定性、VaR/CVaR、Q1vsQ10显著性
            statistical_tests=stat_tests,
            ic_half_life=ic_half_life,
            rolling_ic_stability=rolling_ic_stability,
            risk_metrics=risk_metrics,
            q1_q10_significance=q1_q10_sig,
            factor_expr=factor_expr,
        )
        report_path = gen.save(html)
        csv_path = str(report_dir / "_summary.csv")
        gen.export_summary_csv(ic_stats, ls_stats, qual_result["qualified"], csv_path,
                               qual_result=qual_result)

        # 7. 注册表 + 生命周期
        reg_path = str(Path(config.registry_dir) / "registry.json")
        update_factor_registry(reg_path, factor_name, qual_result, ic_stats, ls_stats,
                                lifecycle_manager=self.lifecycle if config.enable_lifecycle else None)

        # 8. 候选池
        if not skip_candidate_pool:
            handle_candidate_pool_entry(factor_name, ic_stats, ls_stats, config)

        # 9. 因子等级引用（不复制数据，只写 ref.json 标记）
        #     实际数据在 warehouse 中统一管理
        store = FactorStore(config)
        tier_path = store.link_factor_to_tier(factor_name, tier)
        qualified_path = tier_path

        dq_report = DataQualityReport.from_dataframe(df, factor_col) if not df.empty else None

        return {
            "factor_name": factor_name, "ic_stats": ic_stats,
            "group_means": group_means, "ls_stats": ls_stats,
            "robustness_df": robustness_df, "qual_result": qual_result,
            "scenario_results": scenario_results,
            "report_path": str(report_path), "qualified_path": qualified_path,
            "lifecycle_stage": qual_result.get("lifecycle_stage", ""),
            "data_quality": dq_report,
            "report_extras": bool(report_extras),
        }

    # ── Walk-Forward 滚动外推验证 ──

    def walk_forward_evaluate(self, factor_name, df, config_override=None,
                              report_extras=True, factor_expr=None):
        import numpy as np
        config = self.config
        if config_override:
            for k, v in config_override.items():
                if hasattr(config, k):
                    setattr(config, k, v)
        if not config.enable_walk_forward:
            return self.evaluate(factor_name, df, report_extras=report_extras, factor_expr=factor_expr)
        df = df.sort_values('datetime').reset_index(drop=True)
        # 标签口径对齐：开关开启且含暴露列时，WF 外推 IC 同样使用中性化残差标签
        wf_label_col = config.label_name
        if getattr(config, "label_neutralize_ic", False):
            try:
                if "sw_l1" not in df.columns or "circ_mv" not in df.columns:
                    raise ValueError("walk-forward 中性化缺少 sw_l1/circ_mv 暴露列")
                _neu = build_dk_label(df, config.label_name,
                                      "sw_l1", "circ_mv", quantile_norm=False,
                                      strict_exposures=True)
                if _neu.notna().sum() < 30:
                    raise RuntimeError("walk-forward 中性化标签有效样本不足")
                df[config.label_name + "_NEU"] = _neu
                wf_label_col = config.label_name + "_NEU"
            except Exception as e:
                logger.error(f"[标签] WF 中性化失败，停止该因子评测: {e}")
                raise RuntimeError(f"walk-forward 标签中性化失败: {e}") from e
        all_dates = sorted(df['datetime'].unique())
        if len(all_dates) < 200:
            return self.evaluate(factor_name, df, report_extras=report_extras, factor_expr=factor_expr)
        train_days = config.wf_train_months * 21
        valid_days = config.wf_valid_months * 21
        step_days = config.wf_step_months * 21
        total_days = len(all_dates)
        horizon = max(int(getattr(config, "label_horizon", 5) or 5), 1)
        purge_days = max(int(getattr(config, "wf_purge_days", 5) or 0), horizon)
        embargo_days = max(int(getattr(config, "wf_embargo_days", 10) or 0), 0)
        if total_days < train_days + valid_days + purge_days + embargo_days:
            logger.warning(
                "[WF] %s: 样本长度 %d 不足标准配置 %d，转入折数自适应",
                factor_name, total_days, train_days + valid_days + purge_days + embargo_days,
            )
        windows_pos, fold_plan = plan_walk_forward_windows(
            total_days=total_days,
            train_days=train_days,
            valid_days=valid_days,
            step_days=step_days,
            purge_days=purge_days,
            embargo_days=embargo_days,
            min_folds=int(getattr(config, "wf_min_folds", 2) or 2),
            min_train_days=int(getattr(config, "wf_min_train_days", 252) or 252),
            min_valid_days=int(getattr(config, "wf_min_valid_days", 63) or 63),
            adaptive=bool(getattr(config, "wf_adaptive_folds", True)),
        )
        windows = [
            (all_dates[s], all_dates[te], all_dates[vs], all_dates[ve])
            for s, te, vs, ve in windows_pos
        ]
        if fold_plan["mode"] != "default":
            logger.info(
                "[WF] %s: 折数方案 %s（train=%d, valid=%d, step=%d, folds=%d/%d）",
                factor_name, fold_plan["mode"], fold_plan["train_days"],
                fold_plan["valid_days"], fold_plan["step_days"],
                fold_plan["n_folds"], fold_plan["min_folds"],
            )
        from .ic_analysis import calc_daily_ic, calc_ic_stats
        all_ic = []          # 按签名方向调整后的 valid IC（外推检验口径）
        wf_rows = []
        signs = []
        matches = []
        for w_idx, (ts, te, vs, ve) in enumerate(windows):
            train_df = df[(df['datetime'] >= str(ts)[:10]) & (df['datetime'] <= str(te)[:10])]
            valid_df = df[(df['datetime'] >= str(vs)[:10]) & (df['datetime'] <= str(ve)[:10])]
            if train_df.empty or valid_df.empty:
                continue
            train_ic = calc_daily_ic(train_df, factor_name, wf_label_col).dropna()
            valid_ic = calc_daily_ic(valid_df, factor_name, wf_label_col).dropna()
            if len(train_ic) < 10 or len(valid_ic) < 10:
                continue
            # [估计-外推 2026-10-13] train 段估计方向签名 → valid 段按签名方向检验。
            # 机构 walk-forward 口径（WW/AQR/DE Shaw）：训练窗不空转——先估计因子方向，
            # 再用估计出的方向对外推窗 IC 做对齐（aligned IC），并统计方向兑现率。
            sign = 1.0 if float(train_ic.mean()) >= 0 else -1.0
            adj_valid = (sign * valid_ic).dropna()
            stats = calc_ic_stats(
                adj_valid, config.ic_annual_factor, horizon=config.label_horizon
            )
            match = float((valid_ic * sign >= 0).mean())
            all_ic.extend(adj_valid.tolist())
            signs.append(sign)
            matches.append(match)
            wf_rows.append({
                'window': w_idx + 1,
                'train': f'{str(ts)[:10]}~{str(te)[:10]}',
                'valid': f'{str(vs)[:10]}~{str(ve)[:10]}',
                'train_ic_mean': round(float(train_ic.mean()), 6),
                'sign': sign,
                'valid_ic_mean_raw': round(float(valid_ic.mean()), 6),
                'valid_ic_mean_aligned': round(float(stats['ic_mean']), 6),
                'icir_aligned': round(float(stats['icir']), 4),
                'direction_match': round(match, 4),
            })
        if not all_ic:
            # 折叠不足或窗口内有效样本不足：保留 fold_plan 供审计，不伪造 WF 指标
            result = self.evaluate(factor_name, df, report_extras=report_extras, factor_expr=factor_expr)
            result['walk_forward'] = {
                'windows': [],
                'n_windows': len(windows),
                'n_evaluated': 0,
                'fold_plan': fold_plan,
                'note': '无可用外推窗口，Walk-Forward 指标缺失',
            }
            logger.warning(
                "[WF] %s: 无可用外推窗口（方案 %s, folds=%d），WF 指标缺失",
                factor_name, fold_plan["mode"], fold_plan["n_folds"],
            )
            return result
        wf_mean = float(np.mean(all_ic))
        wf_std = float(np.std(all_ic, ddof=1)) if len(all_ic) > 1 else 1.0
        wf_icir = wf_mean / wf_std * np.sqrt(config.ic_annual_factor) if wf_std > 1e-12 else 0.0
        # 方向一致性：多数窗口 sign 是否一致（估计稳定性）+ valid 段同号兑现率（外推有效性）
        sign_consistency = float(np.mean(signs)) if signs else 0.0
        direction_match_ratio = float(np.mean(matches)) if matches else 0.0
        result = self.evaluate(factor_name, df, report_extras=report_extras, factor_expr=factor_expr)
        result['walk_forward'] = {
            'windows': wf_rows,
            'wf_ic_mean': round(wf_mean, 6),
            'wf_icir': round(wf_icir, 4),
            'n_windows': len(windows),
            'n_evaluated': len(signs),
            'fold_plan': fold_plan,
            'direction_sign': 1.0 if sign_consistency >= 0 else -1.0,
            'direction_sign_ratio': round(sign_consistency, 4),
            'direction_match_ratio': round(direction_match_ratio, 4),
        }
        logger.info('[WF-EstExtrap] %s: %d windows, IC=%.4f, ICIR=%.2f, 方向兑现=%.1f%%',
                    factor_name, len(windows), wf_mean, wf_icir, direction_match_ratio * 100)
        return result

    def evaluate_batch(self, factors, df_fn):
        """批量评测因子。"""
        results = []
        for f in factors:
            try:
                df = df_fn(f)
                result = self.evaluate(f["name"], df, category=f.get("category", "satellite"))
                results.append(result)
                q = result["qual_result"]
                icon = {"core": "OK", "satellite": "~~", "archive": "  "}.get(q["tier"], "  ")
                print(f"  [{icon}] {f['name']}: tier={q['tier']}, IC={result['ic_stats']['ic_mean']:.4f}, ICIR={result['ic_stats']['icir']:.2f}, 评分={q['composite_score']:.1f}")
            except Exception as e:
                print(f"  [X] {f['name']}: {e}")
                import traceback; traceback.print_exc()
                results.append({"factor_name": f["name"], "error": str(e)})
        return results
