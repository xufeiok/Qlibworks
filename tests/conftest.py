"""
pytest 共享 Fixtures

提供量化测试常用的 mock 数据工厂，各子目录测试文件可直接使用。
"""

import sys
from pathlib import Path

# 确保 src 在 path 中（让 pytest 可以 import qlworks）
_src = str(Path(__file__).resolve().parents[1] / "src")
if _src not in sys.path:
    sys.path.insert(0, _src)

from typing import List
import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def sample_instruments() -> List[str]:
    """标准 4 只股票代码池"""
    return ["000001.SZ", "000002.SZ", "600000.SH", "600001.SH"]


@pytest.fixture
def sample_dates() -> pd.DatetimeIndex:
    """10 个交易日序列"""
    return pd.date_range("2020-01-02", periods=10, freq="B")


@pytest.fixture
def sample_multi_index(sample_dates, sample_instruments) -> pd.MultiIndex:
    """标准量化面板 MultiIndex (datetime, instrument)"""
    return pd.MultiIndex.from_product(
        [sample_dates, sample_instruments],
        names=["datetime", "instrument"],
    )


@pytest.fixture
def sample_panel_frame(sample_multi_index) -> pd.DataFrame:
    """标准量价面板数据"""
    n = len(sample_multi_index)
    np.random.seed(42)
    return pd.DataFrame(
        {
            "open": np.random.randn(n) + 10,
            "high": np.random.randn(n) + 11,
            "low": np.random.randn(n) + 9,
            "close": np.random.randn(n) + 10,
            "volume": np.random.randint(100000, 10000000, size=n),
            "LABEL0": np.random.randn(n) * 0.02,
        },
        index=sample_multi_index,
    )


# 依赖真实行情库 / Qlib 数据目录 / 本地数仓文件的信号：命中即归入 slow 层。
# 注意纯字符串编译（如 QlibAdapter.compile）不含这些信号，仍留在 fast 层。
_SLOW_SOURCE_PATTERNS = (
    "qlib.init(",
    "QLIB_DATA_DIR",
    "qlib_data",
    "factor_data/warehouse",
    "factor_data\\warehouse",
    "factor_data/mining/trials.db",
    "warehouse_status.json",
    "import tushare",
    "ts.pro_api",
)


def pytest_collection_modifyitems(items):
    """自动给访问真实行情/Qlib 数据目录的用例打 slow 标记。

    入参: items 为 pytest 收集到的 Item 列表（原地修改，无返回值）。
    边界: 仅按测试函数及其模块源码中的显式路径/接口特征判定；已显式标记
          slow 的用例不重复打标，避免 -m 统计失真。
    """
    import inspect

    module_cache: dict = {}
    for item in items:
        if item.get_closest_marker("slow") is not None:
            continue
        haystacks = []
        try:
            haystacks.append(inspect.getsource(item.function))
        except (OSError, TypeError):
            pass
        path = str(item.path)
        if path not in module_cache:
            try:
                module_cache[path] = Path(path).read_text(encoding="utf-8")
            except OSError:
                module_cache[path] = ""
        haystacks.append(module_cache[path])
        if any(pat in text for text in haystacks for pat in _SLOW_SOURCE_PATTERNS):
            item.add_marker(pytest.mark.slow)
