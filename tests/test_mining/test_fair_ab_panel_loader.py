"""公平 A/B 面板加载器的缓存键解析与显式覆盖行为。"""

import importlib.util
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]


def _load_script(name: str, rel_path: str):
    """按仓库相对路径加载脚本模块，避免依赖 scripts 目录进入 sys.path。

    入参:
        name: 模块名（唯一即可）。
        rel_path: 相对仓库根的脚本路径。
    出参:
        已执行的模块对象。
    边界:
        脚本 import 失败时直接抛出，便于测试暴露依赖缺失。
    """
    spec = importlib.util.spec_from_file_location(name, ROOT / rel_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def fairab():
    """加载 run_fair_ab 脚本模块（只读其加载器辅助函数）。"""
    return _load_script("fair_ab_panel_loader", "scripts/mining/run_fair_ab.py")


def _write_long_panel(path: Path, fields=("$close",), n_dates: int = 4):
    """写一份 LiteEval 口径长表缓存（index=(datetime, instrument)）。

    入参:
        path: 目标 parquet 路径。
        fields: 字段列名元组。
        n_dates: 交易日数量。
    出参:
        写入的 DataFrame。
    边界:
        固定 3 只股票，仅用于结构校验，不承载业务数值含义。
    """
    idx = pd.MultiIndex.from_product(
        [pd.date_range("2010-01-04", periods=n_dates, freq="D"), ["a", "b", "c"]],
        names=["datetime", "instrument"],
    )
    frame = pd.DataFrame({f: range(len(idx)) for f in fields}, index=idx, dtype="float64")
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path)
    return frame


def test_read_panel_wide_roundtrip(tmp_path, fairab):
    """长表面板读成字段宽表：字段集合、轴与取值与写入一致。"""
    path = tmp_path / "panel.parquet"
    long = _write_long_panel(path, fields=("$close", "$volume"))
    wide = fairab._read_panel_wide(path)
    assert set(wide) == {"$close", "$volume"}
    assert wide["$close"].shape == (4, 3)
    assert list(wide["$close"].index) == list(pd.date_range("2010-01-04", periods=4, freq="D"))
    assert float(wide["$volume"].iloc[-1, -1]) == float(long["$volume"].iloc[-1])


def test_read_panel_wide_rejects_single_index(tmp_path, fairab):
    """缺少 instrument 轴时 fail-closed，避免静默读成整表 NaN。"""
    path = tmp_path / "bad.parquet"
    pd.DataFrame({"$close": [1.0, 2.0]}, index=pd.date_range("2010-01-04", periods=2)).to_parquet(path)
    with pytest.raises(ValueError):
        fairab._read_panel_wide(path)


def test_resolve_cache_paths_pairs_label_by_sample_sig(tmp_path, fairab):
    """显式旧签名面板会按文件名末尾 sample_sig 反推配对标签，而不是用当前缓存键。"""
    from qlworks.mining.lite_eval import LiteEval

    lite = LiteEval(
        n_instruments=8, start="2010-01-01", end="2019-12-31", seed=7, cache_dir=str(tmp_path)
    )
    old_panel = tmp_path / "panel_8_2010-01-01_2019-12-31_s7_19764fdb_deadbee1.parquet"
    old_label = tmp_path / "label_8_2010-01-01_2019-12-31_s7_deadbee1.parquet"
    _write_long_panel(old_panel)
    _write_long_panel(old_label)
    default_label = lite._label_path(5)  # noqa: SLF001
    assert default_label != old_label and not default_label.exists()

    panel_path, label_path = fairab._resolve_cache_paths(
        lite, panel_file=str(old_panel), label_file=None, horizon=5
    )
    assert panel_path == old_panel
    assert label_path == old_label


def test_cache_candidates_lists_matching_files(tmp_path, fairab):
    """报错候选清单只列同 (股票数, 种子) 的缓存，并附带体积。"""
    from qlworks.mining.lite_eval import LiteEval

    lite = LiteEval(
        n_instruments=8, start="2010-01-01", end="2019-12-31", seed=7, cache_dir=str(tmp_path)
    )
    hit = tmp_path / "panel_8_2010-01-01_2019-12-31_s7_19764fdb_737bc343.parquet"
    other_seed = tmp_path / "panel_8_2010-01-01_2019-12-31_s11_19764fdb_737bc343.parquet"
    _write_long_panel(hit)
    _write_long_panel(other_seed)
    text = fairab._cache_candidates(lite, "panel")
    assert hit.name in text
    assert other_seed.name not in text
    assert "MB" in text
