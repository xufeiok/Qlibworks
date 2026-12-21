"""Qlib instruments 生成回归测试。"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))


class _FakeAPI:
    """只提供 instruments 生成所需的最小 API 替身。"""

    def __init__(self, listed: pd.DataFrame):
        self._listed = listed

    def get_stock_list(self) -> pd.DataFrame:
        return self._listed.copy()

    def query(self, _sql: str) -> pd.DataFrame:
        return pd.DataFrame()


def _syncer(tmp_path: Path, listed: pd.DataFrame):
    from qlworks.data.qlib_sync import QlibSynchronizer

    sync = QlibSynchronizer.__new__(QlibSynchronizer)
    sync.api = _FakeAPI(listed)
    sync.qlib_dir = tmp_path / "qlib_data"
    sync.features_dir = sync.qlib_dir / "features"
    sync.calendars_dir = sync.qlib_dir / "calendars"
    sync.instruments_dir = sync.qlib_dir / "instruments"
    for directory in (sync.features_dir, sync.calendars_dir, sync.instruments_dir):
        directory.mkdir(parents=True, exist_ok=True)
    sync._load_delist_dates = lambda: {"600001.SH": "2009-12-15"}
    return sync


def _read_rows(path: Path) -> dict[str, tuple[str, str]]:
    rows: dict[str, tuple[str, str]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        code, start, end = line.split("\t")
        rows[code] = (start, end)
    return rows


def test_save_instruments_skips_delisted_before_fallback_start(tmp_path):
    """退市日早于默认起始边界时，不应写出 end < start 的 instruments 行。"""
    listed = pd.DataFrame([
        {"ts_code": "600001.SH", "list_date": "1970-01-01", "delist_date": "1970-01-01"},
        {"ts_code": "600002.SH", "list_date": "2012-03-01", "delist_date": "1970-01-01"},
        {"ts_code": "600003.SH", "list_date": "2015-01-01", "delist_date": "2014-12-31"},
        {"ts_code": "600004.SH", "list_date": "2010-01-04", "delist_date": "1970-01-01"},
        {"ts_code": "000001.SZ", "list_date": "1991-04-03", "delist_date": "1970-01-01"},
    ])
    sync = _syncer(tmp_path, listed)

    sync._save_instruments([])

    for filename in ("all.txt", "all_sh.txt"):
        rows = _read_rows(sync.instruments_dir / filename)
        assert "600001.SH" not in rows
        assert "600003.SH" not in rows
        assert rows["600002.SH"] == ("2012-03-01", "9999-12-31")
        assert rows["600004.SH"] == ("2010-01-04", "9999-12-31")
        assert all(start <= end for start, end in rows.values())

    sz_rows = _read_rows(sync.instruments_dir / "all_sz.txt")
    assert sz_rows["000001.SZ"] == ("1991-04-03", "9999-12-31")
    assert all(start <= end for start, end in sz_rows.values())
