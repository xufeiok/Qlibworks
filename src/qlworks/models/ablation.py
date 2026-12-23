"""冻结切分与配置的下游模型消融。

该模块只评估“原池”与“原池+候选”两臂，不执行任何基于候选表现的超参搜索。
模型接口通过 model_factory 注入，便于测试使用轻量确定性模型。
"""

from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import asdict, dataclass
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import pandas as pd

from qlworks.evaluation import factor_stats as fs
from qlworks.evaluation.ashare_portfolio import evaluate_topk_portfolio
from qlworks.pipeline_config import TransactionCostModel


@dataclass(frozen=True)
class FrozenAblationSpec:
    """冻结的数据切分、交易规则与随机种子。

    入参:
        train_end/valid_end/oos_start/oos_end: 严格递增的日期边界；
            train+valid 作为冻结估计集，OOS 仅用于最终比较。
        seeds: 模型重复种子集合；同一消融两臂共享完全相同的种子。
        cost_bps/top_k/annualization_factor: 固定交易成本、持仓数和年化因子。
        label_horizon: forward label 的交易日持有期，默认 5 日。
        embargo_days: 相邻切分之间额外要求的最小交易日隔离数，默认 0。
    出参:
        不可变规格；version() 返回稳定指纹。
    边界:
        该规格不包含任何可调超参搜索字段，也不允许按 OOS 结果修改。
    异常:
        日期倒挂或参数非法时构造即抛出 ValueError。
    """

    train_end: str
    valid_end: str
    oos_start: str
    oos_end: str
    seeds: tuple[int, ...] = (7, 11)
    cost_bps: float = 25.0
    top_k: int = 10
    annualization_factor: float = 252.0
    label_horizon: int = 5
    embargo_days: int = 0

    def __post_init__(self) -> None:
        """校验切分与交易参数，非法配置直接 fail-closed。"""
        dates = [pd.Timestamp(str(x)[:10]) for x in (
            self.train_end, self.valid_end, self.oos_start, self.oos_end
        )]
        if not (dates[0] < dates[1] < dates[2] <= dates[3]):
            raise ValueError(
                "OOS 切分必须满足 train_end < valid_end < oos_start <= oos_end"
            )
        if not self.seeds:
            raise ValueError("seeds 不能为空")
        if not np.isfinite(self.cost_bps) or self.cost_bps < 0.0:
            raise ValueError("cost_bps 必须是非负有限数")
        if self.top_k <= 0:
            raise ValueError("top_k 必须为正整数")
        if not np.isfinite(self.annualization_factor) or self.annualization_factor <= 0:
            raise ValueError("annualization_factor 必须为正有限数")
        try:
            h = int(self.label_horizon)
            e = int(self.embargo_days)
            h_exact = float(self.label_horizon) == h
            e_exact = float(self.embargo_days) == e
        except (TypeError, ValueError) as exc:
            raise ValueError("label_horizon/embargo_days 必须为整数") from exc
        if isinstance(self.label_horizon, bool) or not h_exact or h < 1:
            raise ValueError("label_horizon 必须为正整数")
        if isinstance(self.embargo_days, bool) or not e_exact or e < 0:
            raise ValueError("embargo_days 必须为非负整数")

    def version(self) -> str:
        """返回规格的 16 位稳定摘要。"""
        raw = json.dumps(
            asdict(self), ensure_ascii=False, sort_keys=True, separators=(",", ":")
        )
        return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]


class DeterministicRidgeModel:
    """无调参的确定性岭回归，作为默认轻量模型接口示例。"""

    def __init__(self, config: Mapping[str, Any] | None = None, seed: int = 0):
        """保存冻结配置；seed 仅用于接口一致性，确定性问题本身无随机扰动。"""
        self.config = dict(config or {})
        self.seed = int(seed)
        self.alpha = float(self.config.get("alpha", 0.1))
        if not np.isfinite(self.alpha) or self.alpha < 0.0:
            raise ValueError("alpha 必须是非负有限数")
        self._coef: np.ndarray | None = None
        self._intercept = 0.0

    def fit(self, x: np.ndarray, y: np.ndarray) -> "DeterministicRidgeModel":
        """拟合固定 alpha 的岭回归，输入必须是有限二维特征与一维标签。"""
        x_arr = np.asarray(x, dtype=float)
        y_arr = np.asarray(y, dtype=float).reshape(-1)
        if x_arr.ndim != 2 or len(x_arr) != len(y_arr) or not len(x_arr):
            raise ValueError("模型训练输入形状非法")
        if not (np.isfinite(x_arr).all() and np.isfinite(y_arr).all()):
            raise ValueError("模型训练输入包含非有限值")
        x_mean = x_arr.mean(axis=0)
        y_mean = float(y_arr.mean())
        xc = x_arr - x_mean
        yc = y_arr - y_mean
        lhs = xc.T @ xc + self.alpha * np.eye(x_arr.shape[1])
        self._coef = np.linalg.solve(lhs, xc.T @ yc)
        self._intercept = float(y_mean - x_mean @ self._coef)
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        """输出预测分数，未拟合时抛出 RuntimeError。"""
        if self._coef is None:
            raise RuntimeError("模型尚未 fit")
        x_arr = np.asarray(x, dtype=float)
        if not np.isfinite(x_arr).all():
            raise ValueError("模型预测输入包含非有限值")
        return x_arr @ self._coef + self._intercept


def _prepare_frames(
    panel: pd.DataFrame,
    label: pd.Series,
    features: Sequence[str],
    spec: FrozenAblationSpec,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """按实际 forward label 结束时间 purge 重叠样本并返回冻结切分。"""
    if panel is None or panel.empty:
        raise ValueError("消融面板为空")
    if not isinstance(panel.index, pd.MultiIndex) or set(
        panel.index.names
    ) != {"datetime", "instrument"}:
        raise ValueError("消融面板索引必须为 (datetime, instrument)")
    if label is None or len(label) == 0:
        raise ValueError("缺少标签，不能进行模型消融")
    missing_features = [name for name in features if name not in panel.columns]
    if missing_features:
        raise ValueError(f"面板缺少模型特征: {missing_features}")
    y = pd.to_numeric(label, errors="coerce").reindex(panel.index).astype(float)
    y = y.replace([np.inf, -np.inf], np.nan)
    if y.isna().all():
        raise ValueError("标签全部缺失，不能进行模型消融")
    row_dates = pd.DatetimeIndex(
        pd.to_datetime(panel.index.get_level_values("datetime"))
    )
    trading_dates = pd.DatetimeIndex(pd.unique(row_dates)).sort_values()
    if len(trading_dates) <= int(spec.label_horizon):
        raise ValueError("交易日不足以计算 forward label")
    date_pos = pd.Series(
        np.arange(len(trading_dates), dtype=int), index=trading_dates
    )
    positions = date_pos.reindex(row_dates).to_numpy(dtype=int)
    end_positions = positions + int(spec.label_horizon)
    complete_label = end_positions < len(trading_dates)
    label_end = np.full(len(panel), np.datetime64("NaT"), dtype="datetime64[ns]")
    if complete_label.any():
        label_end[complete_label] = trading_dates.to_numpy()[
            end_positions[complete_label]
        ]
    y_valid = np.isfinite(y.to_numpy(dtype=float))

    train_end = pd.Timestamp(str(spec.train_end)[:10])
    valid_end = pd.Timestamp(str(spec.valid_end)[:10])
    oos_start = pd.Timestamp(str(spec.oos_start)[:10])
    oos_end = pd.Timestamp(str(spec.oos_end)[:10])
    train_boundary = row_dates <= train_end
    valid_boundary = (row_dates > train_end) & (row_dates <= valid_end)
    oos_boundary = (row_dates >= oos_start) & (row_dates <= oos_end)

    first_valid_pos = int(
        np.searchsorted(
            trading_dates.to_numpy(), train_end.to_datetime64(), side="right"
        )
    )
    first_oos_pos = int(
        np.searchsorted(
            trading_dates.to_numpy(), oos_start.to_datetime64(), side="left"
        )
    )
    if first_valid_pos >= len(trading_dates):
        raise ValueError("冻结验证切分边界超出面板")
    if first_oos_pos >= len(trading_dates):
        raise ValueError("OOS 切分边界超出面板")

    embargo = int(spec.embargo_days)
    train_cutoff = first_valid_pos - embargo - 1
    oos_cutoff = first_oos_pos - embargo - 1
    complete_valid = complete_label & y_valid
    train_universe = train_boundary & complete_valid
    valid_universe = valid_boundary & complete_valid
    oos_universe = oos_boundary & complete_valid
    train_keep = train_universe & (end_positions <= train_cutoff)
    valid_keep = valid_universe & (end_positions <= oos_cutoff)
    oos_keep = oos_universe

    if not train_keep.any():
        raise ValueError("冻结训练切分标签 purge 后为空")
    if not valid_keep.any():
        raise ValueError("冻结验证切分标签 purge 后为空")
    if not oos_keep.any():
        raise ValueError("OOS 评估集标签 purge 后为空")

    est_keep = train_keep | valid_keep
    first_valid_feature_pos = int(positions[valid_keep].min())
    first_oos_feature_pos = int(positions[oos_keep].min())
    max_train_end_pos = int(end_positions[train_keep].max())
    max_valid_end_pos = int(end_positions[valid_keep].max())
    max_est_end_pos = int(end_positions[est_keep].max())
    max_oos_end_pos = int(end_positions[oos_keep].max())
    train_valid_no_overlap = bool(max_train_end_pos < first_valid_feature_pos)
    estimation_oos_no_overlap = bool(max_est_end_pos < first_oos_feature_pos)
    train_valid_gap = int(first_valid_feature_pos - max_train_end_pos - 1)
    estimation_oos_gap = int(first_oos_feature_pos - max_est_end_pos - 1)
    embargo_satisfied = bool(
        train_valid_gap >= embargo and estimation_oos_gap >= embargo
    )
    if not (
        train_valid_no_overlap
        and estimation_oos_no_overlap
        and embargo_satisfied
    ):
        raise ValueError("冻结切分 forward label purge/embargo 校验失败")

    isolation = {
        "label_horizon": int(spec.label_horizon),
        "embargo_days": embargo,
        "boundary_rule": (
            "label_end < next_split_feature_start; require at least "
            "embargo_days trading days strictly before next split"
        ),
        "window_formula": "label_window=[feature_date, trading_date_at_pos+horizon]",
        "first_valid_boundary_date": trading_dates[first_valid_pos].date().isoformat(),
        "first_oos_boundary_date": trading_dates[first_oos_pos].date().isoformat(),
        "first_valid_feature_date": trading_dates[first_valid_feature_pos].date().isoformat(),
        "first_oos_feature_date": trading_dates[first_oos_feature_pos].date().isoformat(),
        "max_train_label_end": trading_dates[max_train_end_pos].date().isoformat(),
        "max_valid_label_end": trading_dates[max_valid_end_pos].date().isoformat(),
        "max_estimation_label_end": trading_dates[max_est_end_pos].date().isoformat(),
        "oos_label_window": {
            "start": trading_dates[first_oos_feature_pos].date().isoformat(),
            "end": trading_dates[max_oos_end_pos].date().isoformat(),
        },
        "train_valid_embargo_gap_days": train_valid_gap,
        "estimation_oos_embargo_gap_days": estimation_oos_gap,
        "purged_train_rows": int((train_universe & ~train_keep).sum()),
        "purged_valid_rows": int((valid_universe & ~valid_keep).sum()),
        "purged_oos_rows": int((oos_boundary & ~oos_keep).sum()),
        "incomplete_train_label_rows": int(
            (train_boundary & y_valid & ~complete_label).sum()
        ),
        "incomplete_valid_label_rows": int(
            (valid_boundary & y_valid & ~complete_label).sum()
        ),
        "incomplete_oos_label_rows": int(
            (oos_boundary & y_valid & ~complete_label).sum()
        ),
        "n_train_rows": int(train_keep.sum()),
        "n_valid_rows": int(valid_keep.sum()),
        "n_oos_rows": int(oos_keep.sum()),
        "train_valid_no_overlap": train_valid_no_overlap,
        "estimation_oos_no_overlap": estimation_oos_no_overlap,
        "embargo_satisfied": embargo_satisfied,
        "no_label_overlap": bool(
            train_valid_no_overlap
            and estimation_oos_no_overlap
            and embargo_satisfied
        ),
    }
    estimation = panel.loc[est_keep].copy()
    estimation["__label__"] = y.loc[est_keep]
    estimation["__label_end__"] = label_end[est_keep]
    oos = panel.loc[oos_keep].copy()
    oos["__label__"] = y.loc[oos_keep]
    oos["__label_end__"] = label_end[oos_keep]
    return estimation, oos, isolation


def _fit_predict_arm(
    estimation: pd.DataFrame,
    oos: pd.DataFrame,
    features: Sequence[str],
    spec: FrozenAblationSpec,
    model_config: Mapping[str, Any],
    model_factory: Callable[[Mapping[str, Any], int], Any],
) -> tuple[pd.Series, list[int]]:
    """固定配置与种子拟合单臂模型，返回 OOS 平均预测。"""
    x_est = estimation[list(features)].to_numpy(dtype=float)
    y_est = estimation["__label__"].to_numpy(dtype=float)
    x_oos = oos[list(features)].to_numpy(dtype=float)
    preds = []
    seeds_used = []
    for seed in spec.seeds:
        cfg = copy.deepcopy(dict(model_config))
        model = model_factory(cfg, int(seed))
        if not hasattr(model, "fit") or not hasattr(model, "predict"):
            raise TypeError("model_factory 必须返回提供 fit/predict 的模型")
        fitted = model.fit(x_est, y_est)
        model = fitted if fitted is not None else model
        pred = model.predict(x_oos)
        pred_arr = np.asarray(pred, dtype=float).reshape(-1)
        if pred_arr.size != len(oos) or not np.isfinite(pred_arr).all():
            raise ValueError("模型预测长度不符或包含非有限值")
        preds.append(pred_arr)
        seeds_used.append(int(seed))
    pred_s = pd.Series(np.mean(preds, axis=0), index=oos.index, name="prediction")
    return pred_s, seeds_used


def _arm_metrics(
    pred: pd.Series,
    oos: pd.DataFrame,
    spec: FrozenAblationSpec,
) -> dict:
    """计算单臂 OOS RankIC、净收益、净 Sharpe、回撤与换手。"""
    label = oos["__label__"]
    n_inst = int(oos.index.get_level_values("instrument").nunique())
    min_cross = max(3, min(10, n_inst // 2))
    ic_series = fs.daily_ic_series(pred, label, min_cross=min_cross)
    rank_ic = float(ic_series.mean()) if len(ic_series) else float("nan")
    portfolio = evaluate_topk_portfolio(
        pred,
        label,
        top_k=min(int(spec.top_k), max(n_inst, 1)),
        cost_model=TransactionCostModel.from_round_trip_cost_bps(spec.cost_bps),
        annualization_factor=spec.annualization_factor,
    )
    return {
        "rank_ic": rank_ic,
        "n_oos_obs": int(len(oos)),
        "n_oos_dates": int(oos.index.get_level_values("datetime").nunique()),
        "cost_bps": float(spec.cost_bps),
        **portfolio,
    }


def run_frozen_ablation(
    *,
    panel: pd.DataFrame,
    label: pd.Series,
    original_features: Sequence[str],
    candidate_features: Sequence[str],
    spec: FrozenAblationSpec,
    model_config: Mapping[str, Any] | None = None,
    model_factory: Callable[[Mapping[str, Any], int], Any] | None = None,
) -> dict:
    """在冻结切分、配置与种子上比较原池与原池+候选。

    入参:
        panel: MultiIndex(datetime,instrument) 特征面板。
        label: 与面板对齐的收益标签 Series。
        original_features/candidate_features: 原池与新增候选特征名。
        spec: 冻结切分与交易规则。
        model_config: 固定模型配置，原样深拷贝传给每个种子/每臂。
        model_factory: 可注入模型工厂；缺省使用确定性岭回归。
    出参:
        包含两臂指标、差值、规格指纹和 frozen/hyperparameter_tuning 标记的字典。
    边界:
        估计集为 train+valid；OOS 仅用于事后报告，绝不回流调参。
    异常:
        特征/标签/切分/OOS 缺失或模型接口非法时 fail-closed 抛出 ValueError。
    """
    original = list(dict.fromkeys(str(x) for x in original_features))
    candidate = list(dict.fromkeys(str(x) for x in candidate_features))
    if not original:
        raise ValueError("original_features 不能为空")
    if not candidate:
        raise ValueError("candidate_features 不能为空")
    overlap = sorted(set(original) & set(candidate))
    if overlap:
        raise ValueError(f"候选特征与原池重复: {overlap}")
    factory = model_factory or (lambda cfg, seed: DeterministicRidgeModel(cfg, seed))
    if not callable(factory):
        raise TypeError("model_factory 必须可调用")
    config = copy.deepcopy(dict(model_config or {}))

    estimation, oos, label_isolation = _prepare_frames(
        panel, label, original + candidate, spec
    )
    arms: dict[str, dict] = {}
    per_seed: dict[str, list[dict]] = {}
    for arm, names in (
        ("original", original),
        ("original_plus_candidate", original + candidate),
    ):
        pred, seeds_used = _fit_predict_arm(
            estimation, oos, names, spec, config, factory
        )
        arms[arm] = _arm_metrics(pred, oos, spec)
        per_seed[arm] = [{"seeds_used": seeds_used}]

    delta = {
        key: float(arms["original_plus_candidate"][key] - arms["original"][key])
        for key in ("rank_ic", "net_return_cumulative", "net_sharpe",
                    "max_drawdown", "turnover")
    }
    spec_payload = {
        "spec": asdict(spec),
        "spec_version": spec.version(),
        "original_features": original,
        "candidate_features": candidate,
        "model_config": config,
    }
    fingerprint = hashlib.sha1(
        json.dumps(spec_payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()[:16]
    return {
        "schema_version": "frozen_model_ablation_v1",
        "spec_fingerprint": fingerprint,
        "spec": spec_payload,
        "label_isolation": label_isolation,
        "arms": arms,
        "delta": delta,
        "frozen": True,
        "hyperparameter_tuning": False,
        "evidence_status": "offline_synthetic_or_provided_panel",
    }
