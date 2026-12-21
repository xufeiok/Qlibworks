"""报告去重归档回归测试。

覆盖：
  1) 单因子报告同因子只保留最新一份，旧文件移入 _archive/<tier>/（不删除）；
  2) 不同因子/非时间戳文件不受影响；
  3) 审计快照保留最新 N 组，旧组移入 _archive。
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from qlworks.evaluation.report_archive import (  # noqa: E402
    archive_previous_reports,
    archive_stale_snapshots,
    factor_report_key,
)


def test_factor_report_key_matches_only_same_factor():
    """分组键必须按因子名前缀精确匹配，避免 M_ABC 吞掉 M_ABCD。"""
    assert factor_report_key("M_ABC_2020-01-01_2022-12-31_20261220_161954.html", "M_ABC") == "M_ABC"
    assert factor_report_key("M_ABCD_2020-01-01_2022-12-31_20261220_161954.html", "M_ABC") is None
    assert factor_report_key("notes.txt", "M_ABC") is None
    # 无时间戳的裸因子名文件不参与归档（原 stem == factor_name 分支不可达，已移除）
    assert factor_report_key("M_ABC.html", "M_ABC") is None


def test_archive_previous_reports_keeps_latest(tmp_path):
    """同因子旧时间戳报告移入 _archive，最新一份保留在主目录。"""
    tier_dir = tmp_path / "reports" / "satellite"
    tier_dir.mkdir(parents=True)
    old1 = tier_dir / "M_ABC_2020-01-01_2022-12-31_20261220_030051.html"
    old2 = tier_dir / "M_ABC_2018-01-01_2022-12-31_20261215_002137.html"
    keep = tier_dir / "M_ABC_2020-01-01_2022-12-31_20261221_101500.html"
    other = tier_dir / "M_XYZ_2020-01-01_2022-12-31_20261220_030051.html"
    for path in (old1, old2, keep, other):
        path.write_text("x", encoding="utf-8")

    moved = archive_previous_reports(
        tier_dir, keep_path=keep, key_func=lambda n: factor_report_key(n, "M_ABC")
    )

    assert {p.name for p in moved} == {old1.name, old2.name}
    assert keep.exists() and other.exists()
    assert not old1.exists() and not old2.exists()
    archive_dir = tmp_path / "reports" / "_archive" / "satellite"
    assert {p.name for p in archive_dir.iterdir()} == {old1.name, old2.name}


def test_archive_previous_reports_is_idempotent(tmp_path):
    """重复归档不覆盖已有归档文件，也不报错。"""
    tier_dir = tmp_path / "reports" / "watch"
    tier_dir.mkdir(parents=True)
    old = tier_dir / "M_ABC_2020-01-01_2022-12-31_20261220_030051.html"
    old.write_text("x", encoding="utf-8")
    keep = tier_dir / "M_ABC_2020-01-01_2022-12-31_20261221_101500.html"
    keep.write_text("x", encoding="utf-8")

    archive_previous_reports(
        tier_dir, keep_path=keep, key_func=lambda n: factor_report_key(n, "M_ABC")
    )
    # 主目录再出现同名旧文件（模拟崩溃重跑）时，第二次归档应跳过而非覆盖
    old.write_text("y", encoding="utf-8")
    moved = archive_previous_reports(
        tier_dir, keep_path=keep, key_func=lambda n: factor_report_key(n, "M_ABC")
    )
    assert moved == []
    archive_dir = tmp_path / "reports" / "_archive" / "watch"
    assert (archive_dir / old.name).read_text(encoding="utf-8") == "x"


def test_archive_stale_snapshots_keeps_latest_groups(tmp_path):
    """审计快照保留最新 keep_last 组，同组 json/md 一起归档，latest 不动。"""
    out = tmp_path / "admitted_audit"
    out.mkdir()
    for ts in ("20261221_010000", "20261221_020000", "20261221_030000", "20261221_040000"):
        (out / f"audit_{ts}.json").write_text("{}", encoding="utf-8")
        (out / f"audit_{ts}.md").write_text("#", encoding="utf-8")
    (out / "latest.json").write_text("{}", encoding="utf-8")
    (out / "latest.md").write_text("#", encoding="utf-8")
    (out / "factor_audit_registry.json").write_text("{}", encoding="utf-8")

    moved = archive_stale_snapshots(out, prefixes=("audit_",), keep_last=3)

    assert len(moved) == 2  # 最早一组 json+md
    assert (out / "audit_20261221_040000.json").exists()
    assert (out / "audit_20261221_020000.json").exists()
    assert not (out / "audit_20261221_010000.json").exists()
    assert (out / "latest.json").exists()
    assert (out / "factor_audit_registry.json").exists()
    assert (out / "_archive" / "audit_20261221_010000.json").exists()
    assert (out / "_archive" / "audit_20261221_010000.md").exists()


def test_move_into_archive_cleans_crash_residue_same_inode(tmp_path):
    """模拟崩溃残留：上次已 link 成功但 unlink 前中断 → 重跑识别同 inode 并清理残留源文件。"""
    from qlworks.evaluation.report_archive import _move_into_archive

    src_dir = tmp_path / "reports"
    src_dir.mkdir()
    src = src_dir / "M_ABC_2020-01-01_2022-12-31_20261220_030051.html"
    src.write_text("payload", encoding="utf-8")
    archive_dir = tmp_path / "_archive"

    # 构造"已归档但源未删"的残留状态：归档位与源文件是同一 inode 的双链接
    archive_dir.mkdir()
    target = archive_dir / src.name
    os.link(src, target)
    assert src.exists() and target.exists()
    assert os.path.samefile(str(src), str(target))

    # 重跑归档：识别同 inode → 清理残留源文件，归档内容不变
    out = _move_into_archive(src, archive_dir)
    assert out == target
    assert not src.exists()
    assert target.read_text(encoding="utf-8") == "payload"


def test_move_into_archive_keeps_source_when_target_is_other_file(tmp_path):
    """归档位被不同内容的同名文件占用时不得删源（避免误删未归档数据）。"""
    from qlworks.evaluation.report_archive import _move_into_archive

    src_dir = tmp_path / "reports"
    src_dir.mkdir()
    src = src_dir / "M_ABC_2020-01-01_2022-12-31_20261220_030051.html"
    src.write_text("new-content", encoding="utf-8")
    archive_dir = tmp_path / "_archive"
    archive_dir.mkdir()
    other = archive_dir / src.name
    other.write_text("history-content", encoding="utf-8")

    out = _move_into_archive(src, archive_dir)
    assert out is None
    assert src.exists() and src.read_text(encoding="utf-8") == "new-content"
    assert other.read_text(encoding="utf-8") == "history-content"


def test_move_into_archive_concurrent_same_target_no_overwrite(tmp_path):
    """并发归档同名文件：只有一个成功占用归档位，另一个幂等跳过且不覆盖历史内容。"""
    import threading

    from qlworks.evaluation.report_archive import _move_into_archive

    target_dir = tmp_path / "shared_archive"
    srcs = []
    for tag in ("e", "f"):
        d = tmp_path / f"src_{tag}"
        d.mkdir()
        s = d / "same_name.txt"
        s.write_text(tag, encoding="utf-8")
        srcs.append(s)

    barrier = threading.Barrier(2)
    outcomes = {}

    def _run(idx, src):
        barrier.wait()
        outcomes[idx] = _move_into_archive(src, target_dir)

    threads = [threading.Thread(target=_run, args=(i, s)) for i, s in enumerate(srcs)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    archived = [p for p in target_dir.iterdir() if p.is_file()]
    assert len(archived) == 1
    winner_content = archived[0].read_text(encoding="utf-8")
    assert winner_content in ("e", "f")
    assert sum(v is not None for v in outcomes.values()) == 1
    # 只有一个源文件被移走，另一个停留在原位（幂等跳过），两个内容都未丢失
    remaining = [s for s in srcs if s.exists()]
    assert len(remaining) == 1
    assert remaining[0].read_text(encoding="utf-8") != winner_content
