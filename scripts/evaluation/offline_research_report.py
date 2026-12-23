# -*- coding: utf-8 -*-
"""离线研究运营报告入口。

用途:
    运行阶段 1-4 的离线能力（shadow/champion、容量情景、前向监测、研究卡），
    输出单一 JSON 报告。不会启动真实 shadow 服务，也不会读写生产候选池或注册表。

用法:
    python scripts/evaluation/offline_research_report.py --demo --output outputs/report.json
    python scripts/evaluation/offline_research_report.py --input-dir <bundle_dir> --output <path>
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from qlworks.evaluation.ashare_portfolio import run_capacity_curve  # noqa: E402
from qlworks.evaluation.offline_acceptance import validate_offline_report  # noqa: E402
from qlworks.evaluation.forward_monitor import (  # noqa: E402
    ForwardMonitorData,
    ForwardMonitorSpec,
    run_forward_monitor,
)
from qlworks.evaluation.research_card import build_research_card  # noqa: E402
from qlworks.evaluation.shadow import run_shadow_comparison  # noqa: E402
from qlworks.experiment_identity import build_experiment_identity  # noqa: E402
from qlworks.mining import grammar as G  # noqa: E402
from qlworks.models.ablation import FrozenAblationSpec  # noqa: E402
from qlworks.output_safety import is_safe_output_path  # noqa: E402


EXTERNAL_ACCEPTANCE = [
    "真实成交价差、冲击成本与线上前向表现需在实盘/准实盘环境验收",
    "完整生产回测与真实资金容量结论需在受控生产数据上验收",
    "GP 优越性需在真实重复 A/B 实验中复核，离线结果不作优越性宣称",
    "真实 shadow 服务部署、监控告警及人工审批流程不在本离线入口范围",
]


def _json_default(value: Any):
    """把 numpy/pandas 标量转为可 JSON 序列化类型。"""
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return None if not math.isfinite(float(value)) else float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (pd.Timestamp, datetime)):
        return value.isoformat()
    raise TypeError(f"JSON 不支持类型: {type(value).__name__}")


def _output_allowed(path: Path) -> bool:
    """拒绝写入生产数据目录，确保离线报告只落用户指定输出位置。"""
    return is_safe_output_path(path, repo_root=ROOT)


def _atomic_write_json(path: Path, payload: dict) -> None:
    """原子写入报告 JSON，避免中断产生截断文件。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name, suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(
                payload,
                handle,
                ensure_ascii=False,
                indent=2,
                default=_json_default,
            )
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _build_demo_bundle() -> tuple[dict, dict, dict, dict]:
    """构造完全确定性的小规模 demo 输入，不读取任何生产数据。"""
    rng = np.random.default_rng(2026)
    dates = pd.bdate_range("2020-01-02", periods=60)
    stocks = [f"S{i:02d}" for i in range(12)]
    idx = pd.MultiIndex.from_product([dates, stocks], names=["datetime", "instrument"])
    n = len(idx)
    f0 = rng.normal(size=n)
    f1 = rng.normal(size=n)
    cand = rng.normal(size=n)
    y = 0.02 * f0 + 0.01 * f1 + 0.004 * cand + rng.normal(0, 0.02, n)
    feature_panel = pd.DataFrame({"f0": f0, "f1": f1, "candidate": cand}, index=idx)
    label = pd.Series(y, index=idx, name="ret")
    spec = FrozenAblationSpec(
        train_end=str(dates[14].date()),
        valid_end=str(dates[29].date()),
        oos_start=str(dates[32].date()),
        oos_end=str(dates[54].date()),
        seeds=(7, 11),
        cost_bps=25.0,
        top_k=4,
        label_horizon=5,
        embargo_days=2,
    )
    shadow = run_shadow_comparison(
        panel=feature_panel,
        label=label,
        champion_features=["f0", "f1"],
        challenger_features=["f0", "f1", "candidate"],
        spec=spec,
        model_config={"alpha": 0.1},
    )

    cap_dates = pd.bdate_range("2020-01-02", periods=6)
    cap_stocks = [f"C{i}" for i in range(8)]
    cap_rows = []
    for di, dt in enumerate(cap_dates):
        for si, stock in enumerate(cap_stocks):
            cap_rows.append({
                "datetime": dt,
                "instrument": stock,
                "score": float(8 - si) + 0.1 * di,
                "ret": 0.0015 * (si + 1),
                "industry": f"I{si % 2}",
                "amount": 1e9,
                "volume": 1e7,
                "suspended": False,
                "limit_up": False,
                "limit_down": False,
            })
    cap_panel = pd.DataFrame(cap_rows).set_index(["datetime", "instrument"])
    benchmark = pd.Series(0.0008, index=cap_dates, name="benchmark")
    capacity = run_capacity_curve(
        cap_panel,
        benchmark,
        aum_levels=(1e8, 1e9),
        max_participation=0.10,
        cost_bps=25.0,
        top_k=2,
        max_position_weight=0.5,
        max_industry_weight=0.5,
        rebalance_days=1,
    )

    fwd_dates = pd.bdate_range("2023-01-02", periods=40)
    fwd_stocks = [f"F{i:02d}" for i in range(16)]
    fwd_idx = pd.MultiIndex.from_product(
        [fwd_dates, fwd_stocks], names=["datetime", "instrument"]
    )
    alpha = np.tile(np.linspace(-1.0, 1.0, len(fwd_stocks)), len(fwd_dates))
    factor = pd.Series(-alpha + rng.normal(0, 0.8, len(fwd_idx)), index=fwd_idx)
    label_fwd = pd.Series(alpha + rng.normal(0, 0.2, len(fwd_idx)), index=fwd_idx)
    returns = label_fwd * 0.01
    holdings_rows = []
    for di, dt in enumerate(fwd_dates):
        selected = set(fwd_stocks[:8] if di % 2 == 0 else fwd_stocks[4:12])
        for stock in fwd_stocks:
            holdings_rows.append({
                "datetime": dt,
                "instrument": stock,
                "weight": 1.0 / 8.0 if stock in selected else 0.0,
            })
    holdings = pd.DataFrame(holdings_rows).set_index(
        ["datetime", "instrument"]
    ).sort_index()
    executions = pd.DataFrame([
        {
            "datetime": fwd_dates[i],
            "instrument": fwd_stocks[i % len(fwd_stocks)],
            "arrival_price": 10.0,
            "fill_price": 10.01 if i % 2 == 0 else 9.99,
            "quantity": 1000,
            "side": "buy" if i % 2 == 0 else "sell",
        }
        for i in range(0, len(fwd_dates), 5)
    ])
    peers = pd.DataFrame(
        {
            "peer_a": rng.normal(size=len(fwd_idx)),
            "peer_b": rng.normal(size=len(fwd_idx)),
        },
        index=fwd_idx,
    )
    market_return = pd.Series(
        rng.normal(0.0, 0.01, len(fwd_dates)), index=fwd_dates, name="mkt"
    )
    fwd_data = ForwardMonitorData(
        factor=factor.rename("factor"),
        label=label_fwd.rename("label"),
        returns=returns.rename("ret"),
        holdings=holdings,
        executions=executions,
        peer_factors=peers,
        market_return=market_return,
    )
    fwd_spec = ForwardMonitorSpec(
        factor_name="F_DEMO",
        expected_direction=1,
        training_end="2022-12-31",
        rolling_window=20,
        min_new_periods=10,
        downgrade_icir=0.20,
        direction_realization_min=0.55,
    )
    forward = run_forward_monitor(
        fwd_data, fwd_spec, last_processed_date="2023-01-01"
    )
    identity = build_experiment_identity(
        "fp_offline_demo",
        panel_version="synthetic_demo_v1",
        label_version="LABEL_5D",
        horizon=5,
        searcher="offline_demo",
        trial_kind="auto",
        universe_version="synthetic_universe_v1",
        window_start="2010-01-01",
        window_end="2022-12-31",
    )
    card = build_research_card(
        factor_name="F_DEMO",
        identity=identity,
        mechanism_hypothesis="合成演示：高盈利质量在风险厌恶阶段获得溢价",
        expected_direction=1,
        applicable_states=["normal", "high_uncertainty"],
        invalidation_states=["行业政策冲击"],
        data_fields=[G.load_registry()["$roe"]],
        ex_ante={
            "research_window": "2010-2022",
            "entry_rule": "industry_market_neutral",
            "pre_registered": True,
        },
        ex_post={"evidence": "offline_demo_only", "not_tuned_on_oos": True},
        falsifiability=["连续12周方向兑现率低于40%"],
        exit_conditions=["连续12周滚动ICIR低于0.20且方向失效"],
        limitations=["仅为离线演示，未完成真实前向与实盘验收"],
        created_at="2026-12-23",
    )
    return shadow, capacity, forward, card.to_dict()


def _read_table(directory: Path, stem: str) -> pd.DataFrame:
    """读取 bundle 中 parquet 或 csv 表，缺失时 fail-closed。"""
    for suffix, reader in ((".parquet", pd.read_parquet), (".csv", pd.read_csv)):
        path = directory / f"{stem}{suffix}"
        if path.exists():
            frame = reader(path)
            if frame.empty:
                raise ValueError(f"输入文件为空: {path.name}")
            return frame
    raise FileNotFoundError(f"缺少输入文件: {stem}.parquet|csv")


def _load_input_bundle(directory: Path) -> tuple[dict, dict, dict, dict]:
    """从离线目录读取配置与 CSV/Parquet，生成报告四段内容。"""
    config_path = directory / "config.json"
    if not config_path.exists():
        raise FileNotFoundError("离线 bundle 缺少 config.json")
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    panel_table = _read_table(directory, "panel")
    for col in ("datetime", "instrument"):
        if col not in panel_table.columns:
            raise ValueError(f"panel 缺少 {col}")
    panel_table["datetime"] = pd.to_datetime(panel_table["datetime"])
    indexed = panel_table.set_index(["datetime", "instrument"]).sort_index()
    shadow_cfg = cfg["shadow"]
    champion = list(shadow_cfg["champion_features"])
    challenger = list(shadow_cfg["challenger_features"])
    feature_cols = sorted(set(champion + challenger))
    if shadow_cfg["label_col"] not in indexed.columns:
        raise ValueError("panel 缺少 label_col")
    spec = FrozenAblationSpec(
        train_end=shadow_cfg["train_end"],
        valid_end=shadow_cfg["valid_end"],
        oos_start=shadow_cfg["oos_start"],
        oos_end=shadow_cfg["oos_end"],
        seeds=tuple(int(x) for x in shadow_cfg.get("seeds", [7, 11])),
        cost_bps=float(shadow_cfg.get("cost_bps", 25.0)),
        top_k=int(shadow_cfg.get("top_k", 10)),
        annualization_factor=float(shadow_cfg.get("annualization_factor", 252.0)),
        label_horizon=int(shadow_cfg.get("label_horizon", 5)),
        embargo_days=int(shadow_cfg.get("embargo_days", 0)),
    )
    shadow = run_shadow_comparison(
        panel=indexed[feature_cols],
        label=indexed[shadow_cfg["label_col"]],
        champion_features=champion,
        challenger_features=challenger,
        spec=spec,
        model_config=shadow_cfg.get("model_config") or {},
    )

    cap_cfg = cfg["capacity"]
    required_cap = {
        "score", "ret", "industry", "amount", "volume",
        "suspended", "limit_up", "limit_down", "benchmark_ret",
    }
    missing_cap = sorted(required_cap - set(indexed.columns))
    if missing_cap:
        raise ValueError(f"panel 缺少容量情景列: {missing_cap}")
    benchmark = indexed.groupby(level="datetime")["benchmark_ret"].first()
    capacity = run_capacity_curve(
        indexed[sorted(required_cap - {"benchmark_ret"})],
        benchmark,
        aum_levels=tuple(float(x) for x in cap_cfg.get("aum_levels", [1e8, 1e9])),
        max_participation=float(cap_cfg.get("max_participation", 0.10)),
        cost_bps=float(cap_cfg.get("cost_bps", 25.0)),
        top_k=int(cap_cfg.get("top_k", 10)),
        max_position_weight=float(cap_cfg.get("max_position_weight", 0.10)),
        max_industry_weight=float(cap_cfg.get("max_industry_weight", 0.30)),
        rebalance_days=int(cap_cfg.get("rebalance_days", 5)),
        impact_coeff_bps=float(cap_cfg.get("impact_coeff_bps", 10.0)),
    )

    fwd_cfg = cfg["forward_monitor"]
    factor_df = _read_table(directory, "factor").set_index(["datetime", "instrument"])
    holdings_df = _read_table(directory, "holdings").set_index(["datetime", "instrument"])
    executions_df = _read_table(directory, "executions")
    peers_df = _read_table(directory, "peers").set_index(["datetime", "instrument"])
    market_df = _read_table(directory, "market_returns")
    market_col = fwd_cfg.get("market_return_col") or market_df.columns[-1]
    market_s = pd.Series(
        pd.to_numeric(market_df[market_col], errors="coerce").to_numpy(),
        index=pd.to_datetime(market_df["datetime"]),
        name=market_col,
    )
    fwd_data = ForwardMonitorData(
        factor=factor_df["factor"],
        label=factor_df["label"],
        returns=factor_df["ret"],
        holdings=holdings_df,
        executions=executions_df,
        peer_factors=peers_df,
        market_return=market_s,
    )
    fwd_spec = ForwardMonitorSpec(
        factor_name=fwd_cfg["factor_name"],
        expected_direction=int(fwd_cfg.get("expected_direction", 1)),
        training_end=str(fwd_cfg.get("training_end", "2022-12-31")),
        rolling_window=int(fwd_cfg.get("rolling_window", 20)),
        min_new_periods=int(fwd_cfg.get("min_new_periods", 10)),
        downgrade_icir=float(fwd_cfg.get("downgrade_icir", 0.20)),
        direction_realization_min=float(
            fwd_cfg.get("direction_realization_min", 0.55)
        ),
        turnover_max=float(fwd_cfg.get("turnover_max", 0.80)),
        slippage_bps_max=float(fwd_cfg.get("slippage_bps_max", 30.0)),
        crowding_max=float(fwd_cfg.get("crowding_max", 0.70)),
        conditional_corr_max=float(fwd_cfg.get("conditional_corr_max", 0.70)),
    )
    forward = run_forward_monitor(
        fwd_data,
        fwd_spec,
        last_processed_date=fwd_cfg.get("last_processed_date"),
    )

    card_cfg = cfg["research_card"]
    identity_ctx = card_cfg.get("identity", {})
    identity = build_experiment_identity(
        card_cfg["expression_fingerprint"],
        panel_version=identity_ctx.get("panel_version", ""),
        label_version=identity_ctx.get("label_version", ""),
        horizon=identity_ctx.get("horizon"),
        searcher=identity_ctx.get("searcher", "offline_report"),
        trial_kind=identity_ctx.get("trial_kind", "offline_report"),
        universe_version=identity_ctx.get("universe_version", ""),
        window_start=identity_ctx.get("window_start", ""),
        window_end=identity_ctx.get("window_end", ""),
    )
    card = build_research_card(
        factor_name=card_cfg["factor_name"],
        identity=identity,
        mechanism_hypothesis=card_cfg["mechanism_hypothesis"],
        expected_direction=int(card_cfg["expected_direction"]),
        applicable_states=card_cfg["applicable_states"],
        invalidation_states=card_cfg["invalidation_states"],
        data_fields=card_cfg["data_dependencies"],
        ex_ante=card_cfg["ex_ante"],
        ex_post=card_cfg["ex_post"],
        falsifiability=card_cfg["falsifiability"],
        exit_conditions=card_cfg["exit_conditions"],
        limitations=card_cfg.get("limitations", ()),
        created_at=card_cfg.get("created_at", ""),
    )
    return shadow, capacity, forward, card.to_dict()


def build_report(
    demo: bool = False,
    input_dir: Optional[str] = None,
    *,
    local: bool = False,
    local_spec=None,
) -> dict:
    """构造统一离线报告载荷，强制 --demo / --input-dir / --local 三选一。"""
    if sum((bool(demo), bool(input_dir), bool(local))) != 1:
        raise ValueError("必须且只能指定 --demo、--input-dir 或 --local 之一")
    extra: dict[str, Any] = {}
    if demo:
        shadow, capacity, forward, card = _build_demo_bundle()
        mode = "demo"
    elif input_dir:
        shadow, capacity, forward, card = _load_input_bundle(Path(input_dir))
        mode = "input_dir"
    else:
        if local_spec is None:
            raise ValueError("--local 模式需要 LocalOfflineSpec")
        from qlworks.evaluation.offline_acceptance import run_local_offline_sections

        sections = run_local_offline_sections(local_spec)
        shadow = sections["shadow"]
        capacity = sections["capacity"]
        forward = sections["forward_monitor"]
        card = sections["research_card"]
        extra = {
            key: value for key, value in sections.items()
            if key not in {"shadow", "capacity", "forward_monitor", "research_card"}
        }
        mode = "local_real_history"
    payload = {
        "schema_version": "offline_research_report_v1",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "mode": mode,
        "shadow": shadow,
        "capacity": capacity,
        "forward_monitor": forward,
        "research_card": card,
        "external_acceptance": list(EXTERNAL_ACCEPTANCE),
        "limitations": [
            "仅覆盖可测试的离线研究运营能力",
            "不修改生产候选池、注册表、账本或共享数据",
            "未完成真实成交、线上前向与完整生产回测验收",
        ],
    }
    payload.update(extra)
    payload["validation_checks"] = validate_offline_report(payload)
    return payload


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Qlibworks 离线研究运营报告")
    parser.add_argument("--demo", action="store_true", help="使用确定性合成 demo 数据")
    parser.add_argument("--input-dir", help="离线 bundle 目录（含 config.json 与 csv/parquet）")
    parser.add_argument("--local", action="store_true",
                        help="使用本地真实 qlib_data 与因子仓库做只读离线验收")
    parser.add_argument("--qlib-data-dir", default=str(ROOT / "qlib_data"),
                        help="本地 Qlib 数据目录（--local）")
    parser.add_argument("--warehouse-root", default=str(ROOT / "factor_data" / "warehouse"),
                        help="本地因子仓库目录（--local）")
    parser.add_argument("--factor-set",
                        default=str(ROOT / "factor_data" / "factor_sets" / "mining_admitted_h5.json"),
                        help="本地因子集 JSON（--local）")
    parser.add_argument("--start", default="2020-01-02", help="--local 起始日")
    parser.add_argument("--end", default="2024-12-31", help="--local 结束日")
    parser.add_argument("--horizon", type=int, default=5, help="--local 标签周期")
    parser.add_argument("--n-instruments", type=int, default=40, help="--local 抽样股票数")
    parser.add_argument("--max-factors", type=int, default=4, help="--local 最多使用因子数")
    parser.add_argument("--top-k", type=int, default=10, help="--local 组合持仓数")
    parser.add_argument("--output", required=True, help="JSON 报告输出路径")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    """CLI 入口；输入/输出不合法时 fail-closed 返回非零。"""
    args = _parse_args(argv)
    if sum((bool(args.demo), bool(args.input_dir), bool(args.local))) != 1:
        print(
            "[offline-report] 必须且只能指定 --demo、--input-dir 或 --local 之一",
            file=sys.stderr,
        )
        return 2
    output = Path(args.output)
    if not _output_allowed(output):
        print(f"[offline-report] 拒绝写入生产数据目录: {output}", file=sys.stderr)
        return 2
    try:
        if args.local:
            from qlworks.evaluation.offline_acceptance import LocalOfflineSpec

            spec = LocalOfflineSpec(
                qlib_data_dir=Path(args.qlib_data_dir),
                warehouse_root=Path(args.warehouse_root),
                factor_set_path=Path(args.factor_set),
                start_time=args.start,
                end_time=args.end,
                horizon=int(args.horizon),
                n_instruments=int(args.n_instruments),
                max_factors=int(args.max_factors),
                top_k=int(args.top_k),
            )
            payload = build_report(local=True, local_spec=spec)
        else:
            payload = build_report(demo=bool(args.demo), input_dir=args.input_dir)
        _atomic_write_json(output, payload)
    except Exception as exc:  # noqa: BLE001 - CLI 以非零码明确失败
        print(f"[offline-report] 生成失败: {exc}", file=sys.stderr)
        return 2
    status = payload.get("validation_checks", {}).get("offline_ready")
    print(f"[offline-report] 已生成: {output} | offline_ready={status}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
