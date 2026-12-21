# -*- coding: utf-8 -*-
"""NautilusTrader 2.x 回测入口（由 Qlib 侧以子进程方式调用）。

职责：
    1. 读取 Qlib 侧导出的长表 parquet（行情 bars、预测分数 scores）；
    2. 构造 ParquetDataCatalog（Equity 标的 + 按 bar_type 分别写入日线）；
    3. 用 BacktestNode 跑 EnhancedQlibNautilusStrategy；
    4. 输出中间结果 JSON（成交明细、逐日收益、期末净值、引擎统计）。

约定：
    - 所有标的挂在同一个 venue（默认 ASHARE），保证单一 CASH 账户，便于组合级风控；
    - 该脚本只能由 Nautilus 环境（Python 3.13 venv）执行，不导入 qlib / qlworks；
    - 滑点由 ``PercentSlippageFillModel`` 在 bar 撮合时按 ``slippage_perc`` 比例偏移
      成交价（与 Backtrader ``set_slippage_perc`` 对齐），价格按最小报价精度就近取整；
      成交口径为「当日收盘决策 → 当日收盘价（含滑点）成交」，详见 _strategy.py。

用法：
    python _runner_entry.py <job.json>
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import pandas as pd

from nautilus_trader.backtest import (
    BacktestDataConfig,
    BacktestEngineConfig,
    BacktestNode,
    BacktestRunConfig,
    BacktestVenueConfig,
)
from nautilus_trader.common import LogLevel, LoggerConfig
from nautilus_trader.model import (
    AccountType,
    Bar,
    BarType,
    BookType,
    Currency,
    Equity,
    InstrumentId,
    NautilusDataType,
    OmsType,
    Price,
    Quantity,
    Symbol,
    Venue,
)
from nautilus_trader.persistence import DataCatalogConfig, ParquetDataCatalog

from _strategy import AShareFeeModel, EnhancedQlibNautilusStrategy, PercentSlippageFillModel


def _day_to_ns(day) -> int:
    """交易日 → 纳秒时间戳：A 股日线固定以 15:00 Asia/Shanghai 作为 bar 事件时间。"""
    return int(pd.Timestamp(f"{day} 15:00", tz="Asia/Shanghai").value)


def _build_catalog(root: Path, bars_df: pd.DataFrame, venue: Venue, currency: Currency):
    """写 catalog：先写标的，再按 bar_type 分组写日线。

    返回:
        (instrument_ids, bar_types, bar_count)
    边界:
        - 同一 bar_type 的 bar 必须升序，且价格统一两位小数（Price 精度由字符串决定）；
        - 不同 bar_type 不能混写（catalog 会报 mixed identities）；
        - volume 为 0 的停牌 bar 记为 1，仅用于撮合，策略量能限制使用导出原值。
    """
    catalog = ParquetDataCatalog(str(root))
    instruments: list[Equity] = []
    ids: list[InstrumentId] = []
    bar_types: list[BarType] = []
    grouped: dict[str, list[Bar]] = {}

    for code, grp in bars_df.groupby("code", sort=False):
        iid = InstrumentId(Symbol(str(code)), venue)
        bar_type = BarType.from_str(f"{iid}-1-DAY-LAST-EXTERNAL")
        ids.append(iid)
        bar_types.append(bar_type)
        instruments.append(Equity(
            instrument_id=iid,
            raw_symbol=Symbol(str(code)),
            currency=currency,
            price_precision=2,
            price_increment=Price.from_str("0.01"),
            lot_size=Quantity.from_int(100),
            ts_event=0,
            ts_init=0,
        ))
        rows: list[Bar] = []
        for row in grp.sort_values("date").itertuples(index=False):
            ts = _day_to_ns(row.date)
            rows.append(Bar(
                bar_type=bar_type,
                open=Price.from_str(f"{float(row.open):.2f}"),
                high=Price.from_str(f"{float(row.high):.2f}"),
                low=Price.from_str(f"{float(row.low):.2f}"),
                close=Price.from_str(f"{float(row.close):.2f}"),
                volume=Quantity.from_int(max(int(float(row.volume)), 1)),
                ts_event=ts,
                ts_init=ts,
            ))
        grouped[str(bar_type)] = rows

    catalog.write_instruments(instruments)
    bar_count = 0
    for rows in grouped.values():
        if not rows:
            continue
        rows.sort(key=lambda bar: int(bar.ts_event))
        catalog.write_bars(rows)
        bar_count += len(rows)
    return ids, bar_types, bar_count


def run_job(job: dict) -> dict:
    """执行一次回测并返回中间结果字典。

    入参（job 字段）:
        bars_path / scores_path: 长表 parquet 路径
        output_path: 中间结果 JSON 落盘路径
        catalog_dir: catalog 目录（默认在 output_path 同级 _catalog）
        venue / currency: 交易所与币种，默认 ASHARE / CNY
        initial_cash: 初始资金
        commission / stamp_duty: 费率
        slippage_perc: 按比例滑点（默认 0.001），由 PercentSlippageFillModel 施加
        strategy_params: 策略参数字典（与 EnhancedQlibStrategy.params 同名）
    """
    bars_df = pd.read_parquet(job["bars_path"])
    scores_path = job.get("scores_path")
    scores_df = pd.read_parquet(scores_path) if scores_path else pd.DataFrame(columns=["code", "date", "score"])
    if bars_df.empty:
        raise RuntimeError("行情长表为空，无法回测")

    venue = Venue(job.get("venue", "ASHARE"))
    currency = Currency.from_str(job.get("currency", "CNY"))
    initial_cash = float(job.get("initial_cash", 100000.0))
    commission = float(job.get("commission", 0.0003))
    stamp_duty = float(job.get("stamp_duty", 0.0005))
    slippage_perc = float(job.get("slippage_perc", 0.001))
    strategy_params = dict(job.get("strategy_params") or {})
    output_path = Path(job["output_path"])
    catalog_dir = Path(job.get("catalog_dir") or output_path.parent / "_catalog")

    # catalog 每次重建，避免不同回测区间/标的口径串扰
    if catalog_dir.exists():
        shutil.rmtree(catalog_dir)
    catalog_dir.mkdir(parents=True, exist_ok=True)

    instrument_ids, bar_types, bar_count = _build_catalog(catalog_dir, bars_df, venue, currency)
    start_ns = min(_day_to_ns(d) for d in bars_df["date"].dropna().unique())
    end_ns = max(_day_to_ns(d) for d in bars_df["date"].dropna().unique()) + 1

    venue_config = BacktestVenueConfig(
        name=venue.value,
        oms_type=OmsType.NETTING,
        account_type=AccountType.CASH,
        starting_balances=[f"{initial_cash:.2f} {currency.code}"],
        base_currency=currency,
        book_type=BookType.L1_MBP,
        fill_model=PercentSlippageFillModel(slippage_perc=slippage_perc),
        fee_model=AShareFeeModel(commission=commission, stamp_duty=stamp_duty),
    )
    data_config = BacktestDataConfig(
        data_type=NautilusDataType.Bar,
        catalog=DataCatalogConfig(path=str(catalog_dir)),
        instrument_ids=instrument_ids,
        bar_types=[str(bar_type) for bar_type in bar_types],
        start_time=start_ns,
        end_time=end_ns,
    )
    run_id = "qlworks-nautilus"
    run_config = BacktestRunConfig(
        id=run_id,
        venues=[venue_config],
        data=[data_config],
        engine=BacktestEngineConfig(
            logging=LoggerConfig(stdout_level=LogLevel.ERROR),
        ),
    )

    strategy = EnhancedQlibNautilusStrategy(
        instrument_ids=instrument_ids,
        bar_types=bar_types,
        bars_df=bars_df,
        scores_df=scores_df,
        venue_name=venue.value,
        currency_code=currency.code,
        **strategy_params,
    )

    node = BacktestNode(configs=[run_config])
    results = None
    try:
        node.build()
        node.add_strategy(run_config_id=run_id, strategy=strategy)
        results = node.run()
    finally:
        node.dispose()

    if not results:
        raise RuntimeError("Nautilus 回测未返回结果")
    result = results[0]

    # 逐日收益 → 日期字符串（UTC ns → Asia/Shanghai）
    returns_series = {
        pd.Timestamp(int(ts), unit="ns", tz="UTC").tz_convert("Asia/Shanghai").strftime("%Y-%m-%d"): float(ret)
        for ts, ret in (result.returns_series or {}).items()
    }
    final_equity = initial_cash
    for ret in returns_series.values():
        final_equity *= 1.0 + ret

    payload = {
        "initial_cash": initial_cash,
        "final_equity": final_equity,
        "bar_count": bar_count,
        "instrument_count": len(instrument_ids),
        "orders": strategy.get_orders(),
        "returns_series": returns_series,
        "run_info": {
            "run_id": getattr(result, "run_id", run_id),
            "backtest_start": str(getattr(result, "backtest_start", "")),
            "backtest_end": str(getattr(result, "backtest_end", "")),
            "elapsed_time_secs": getattr(result, "elapsed_time_secs", None),
            "total_orders": getattr(result, "total_orders", None),
            "total_positions": getattr(result, "total_positions", None),
        },
        "stats": {
            "pnls": getattr(result, "stats_pnls", None),
            "returns": getattr(result, "stats_returns", None),
            "general": getattr(result, "stats_general", None),
        },
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return payload


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("用法: python _runner_entry.py <job.json>")
    job = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    payload = run_job(job)
    print(
        f"[nautilus] 完成: 标的 {payload['instrument_count']} 只 | bar {payload['bar_count']} 根 | "
        f"成交 {len(payload['orders'])} 笔 | 期末净值 {payload['final_equity']:.2f}"
    )


if __name__ == "__main__":
    main()
