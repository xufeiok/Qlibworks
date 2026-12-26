"""P0-1 面板缓存作用域（window / strict）与清理保留的回归测试。

覆盖点：
1. 非法 cache_scope 直接报错；
2. window 签名不受"数据源文件 mtime 摘要"影响（qlib 追加刷新不失效）；
3. strict 与 window 签名互不相同（命名可区分，不会互相覆盖）；
4. cleanup_stale_cache 同时保留两种作用域的面板文件，不误删复核缓存。
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

lite_mod = pytest.importorskip("qlworks.mining.lite_eval", reason="需要 qlworks 包可导入")
LiteEval = lite_mod.LiteEval


def test_invalid_cache_scope_raises():
    with pytest.raises(ValueError):
        LiteEval(n_instruments=1, cache_scope="loose")


def test_window_sig_ignores_source_mtime():
    """window 作用域下，数据源签名（含 800×8 个 bin 的 mtime）变化不影响缓存键。"""
    a = LiteEval(n_instruments=1, cache_scope="window")
    b = LiteEval(n_instruments=1, cache_scope="window")
    sig_a = a._sample_sig()
    b.qlib_source_sig = lambda: "deadbeef"  # 模拟数据刷新导致的数据源签名变化
    b._sample_sig_value = None
    assert sig_a == b._sample_sig()


def test_window_sig_differs_from_strict():
    """两种作用域签名必须不同，否则会共用同一份文件而互相污染。"""
    strict = LiteEval(n_instruments=1, cache_scope="strict")
    window = LiteEval(n_instruments=1, cache_scope="window")
    assert strict._sample_sig() != window._sample_sig()


def test_window_sig_stable_without_change():
    """同一口径两次构造签名一致（无随机成分，可跨进程复用）。"""
    a = LiteEval(n_instruments=1, cache_scope="window")
    b = LiteEval(n_instruments=1, cache_scope="window")
    assert a._sample_sig() == b._sample_sig()


def test_cleanup_keeps_both_scopes(tmp_path):
    """cleanup_stale_cache 必须同时认 strict 与 window 两套签名，否则复核缓存被误删。"""
    strict = LiteEval(n_instruments=1, cache_scope="strict")
    window = LiteEval(n_instruments=1, cache_scope="window")
    fields = strict._fields_sig()
    s_sig, w_sig = strict._sample_sig(), window._sample_sig()

    tail = "_2010-01-01_2019-12-31_s13"
    ok_strict = tmp_path / f"panel_800{tail}_{fields}_{s_sig}.parquet"
    ok_window = tmp_path / f"panel_800{tail}_{fields}_{w_sig}.parquet"
    ok_label = tmp_path / f"label_800{tail}_{w_sig}.parquet"
    stale = tmp_path / f"panel_800{tail}_{fields}_ffffffff.parquet"
    for p in (ok_strict, ok_window, ok_label, stale):
        p.write_bytes(b"x")

    info = lite_mod.cleanup_stale_cache(tmp_path, dry_run=True, min_age_seconds=0.0)
    listed = {Path(item).name for item in info["files"]}
    assert stale.name in listed
    assert ok_strict.name not in listed
    assert ok_window.name not in listed
    assert ok_label.name not in listed


def test_cleanup_keeps_elig_mask(tmp_path):
    """资格掩码快路径（elig_ 前缀）同样按签名保留，否则命中路径退回 36s 重算。"""
    window = LiteEval(n_instruments=1, cache_scope="window")
    fields, sig = window._fields_sig(), window._sample_sig()
    keep = tmp_path / f"elig_800_2010-01-01_2019-12-31_s13_{fields}_{sig}.npz"
    stale = tmp_path / f"elig_800_2010-01-01_2019-12-31_s13_{fields}_ffffffff.npz"
    for p in (keep, stale):
        p.write_bytes(b"x")

    info = lite_mod.cleanup_stale_cache(tmp_path, dry_run=True, min_age_seconds=0.0)
    listed = {Path(item).name for item in info["files"]}
    assert stale.name in listed
    assert keep.name not in listed


def test_elig_path_naming():
    """掩码缓存文件名必须同时带字段签名与作用域签名，避免跨口径复用。"""
    window = LiteEval(n_instruments=1, cache_scope="window")
    name = window._elig_path().name
    assert name.startswith("elig_1_")  # 探针实例 n_instruments=1
    assert name.endswith(f"_{window._fields_sig()}_{window._sample_sig()}.npz")


def test_cleanup_keeps_other_windows(tmp_path):
    """非默认窗口的有效面板必须保留：判据要从文件名里枚举出实际窗口的签名。

    背景：清理只按默认窗口（2010-01-01~2019-12-31）算签名，用 --start/--end
    或别的股票数跑出的面板签名不可复现，会被当成 stale 每天删一次。
    """
    other = LiteEval(n_instruments=1, start="2010-01-01", end="2022-12-31",
                     cache_scope="window")
    fields, sig = other._fields_sig(), other._sample_sig()
    keep_other = tmp_path / f"panel_500_2010-01-01_2022-12-31_s13_{fields}_{sig}.parquet"
    keep_other.write_bytes(b"x")

    info = lite_mod.cleanup_stale_cache(tmp_path, dry_run=True, min_age_seconds=0.0)
    listed = {Path(item).name for item in info["files"]}
    assert keep_other.name not in listed


def test_cleanup_still_drops_unknown_signature(tmp_path):
    """签名不可复现（数据快照/股票池已变）的面板仍必须删掉，枚举窗口不能放宽这一点。"""
    window = LiteEval(n_instruments=1, cache_scope="window")
    fields = window._fields_sig()
    stale = tmp_path / f"panel_800_2010-01-01_2019-12-31_s13_{fields}_ffffffff.parquet"
    stale.write_bytes(b"x")

    info = lite_mod.cleanup_stale_cache(tmp_path, dry_run=True, min_age_seconds=0.0)
    listed = {Path(item).name for item in info["files"]}
    assert stale.name in listed
