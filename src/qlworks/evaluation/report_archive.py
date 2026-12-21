"""报告归档工具：同一因子/同一批快照只保留最新，旧文件移入 _archive（不删除）。

[背景]
    崩溃重跑、补评、多批次深评会让 factor_data/reports/<tier>/ 下同一因子产生
    多个时间戳报告；admitted_audit/ 下也会累积多份 audit_<ts> 快照。
    旧文件既不删除（保留可追溯性），也不留在主目录（避免误读为最新结论）。

[能力]
    archive_previous_reports(...)  单因子报告：同因子旧时间戳文件移入 _archive/<tier>/
    archive_stale_snapshots(...)   批次快照：保留最新 keep_last 份，其余移入 _archive/

[注意]
    - 只做移动，不删除；目标目录自动创建。
    - 移动失败（占用/权限）只告警，不中断调用方写报告的主流程。
    - 时间戳解析失败的文件不参与归档，避免误移人工产物。
"""

from __future__ import annotations

import os
import re
import shutil
import uuid
from datetime import datetime
from pathlib import Path
from typing import Callable, Iterable, List, Optional

# 单因子报告文件名：<因子名>[_<start>_<end>]_<YYYYmmdd_HHMMSS>.<ext>
_TS_SUFFIX = re.compile(r"^(?P<stem>.+)_(?P<ts>\d{8}_\d{6})$")


def _timestamp_of(path: Path) -> Optional[datetime]:
    """从文件名尾部解析时间戳；解析失败返回 None。"""
    match = _TS_SUFFIX.match(path.stem)
    if not match:
        return None
    try:
        return datetime.strptime(match.group("ts"), "%Y%m%d_%H%M%S")
    except ValueError:
        return None


def factor_report_key(filename: str, factor_name: str) -> Optional[str]:
    """判定文件是否属于该因子，返回归档分组键。

    入参:
        filename: 报告文件名（含扩展名）。
        factor_name: 因子名（已按落盘规则替换过非法字符）。
    出参:
        属于该因子时返回因子名（分组键），否则返回 None。
    说明:
        只按"文件名前缀 = 因子名_"匹配，避免 M_ABC 误吞 M_ABCD；
        不同评测区间也归为同一因子，保留最新一份，旧报告进归档目录可追溯。
    """
    stem = Path(filename).stem
    if _timestamp_of(Path(filename)) is None:
        return None
    if stem.startswith(f"{factor_name}_"):
        return factor_name
    return None


def _same_inode(a: Path, b: Path) -> bool:
    """判断两个路径是否指向同一文件（硬链接/同一 inode）。

    入参:
        a, b: 待比较路径。
    出参:
        同一文件返回 True；任一路径不存在或平台不支持 inode 比较时返回 False。
    说明:
        用于识别"上一次归档已 link 成功但 unlink 源文件前崩溃"的残留状态。
    """
    try:
        return os.path.samefile(str(a), str(b))
    except OSError:
        return False


def _move_into_archive(src: Path, archive_dir: Path) -> Optional[Path]:
    """把单个文件原子/幂等地移入归档目录，不覆盖已有归档文件。

    入参:
        src: 待归档源文件路径。
        archive_dir: 归档目录。
    出参:
        归档后的目标路径；移动失败返回 None。
    说明:
        用 os.link 在目标位置原子占位（并发下只有一个进程成功，已存在则
        FileExistsError），成功后 unlink 源文件，避免 exists→move 的 TOCTOU；
        硬链接不可用（跨设备/文件系统不支持）时退化为带唯一后缀的目标路径再 move，
        确保并发时也不会覆盖已有历史文件。
    边界:
        目标已存在时先判断是否与源同 inode：同 inode 说明上次归档已 link 成功、
        unlink 前崩溃，此时清理残留源文件并返回既有目标（幂等完成归档）；
        不同 inode 说明是别的文件占位，跳过且不动源文件。
    """
    archive_dir.mkdir(parents=True, exist_ok=True)
    target = archive_dir / src.name
    try:
        os.link(src, target)
    except FileExistsError:
        if _same_inode(src, target):
            # 上次 link 成功但 unlink 源文件前中断：清理残留源文件即完成归档
            try:
                os.unlink(src)
            except OSError as exc:
                print(f"[报告归档] 残留源文件清理失败 {src.name}: {exc}")
                return None
            print(f"[报告归档] 已归档（清理崩溃残留源文件）: {target.name}")
            return target
        print(f"[报告归档] 归档目录已存在同名文件，跳过: {target.name}")
        return None
    except OSError:
        target = archive_dir / (
            f"{src.stem}.dup_{os.getpid()}_{uuid.uuid4().hex[:8]}{src.suffix}"
        )
        try:
            shutil.move(str(src), str(target))
        except OSError as exc:
            print(f"[报告归档] 移动失败 {src.name}: {exc}")
            return None
        return target
    try:
        os.unlink(src)
    except OSError as exc:
        try:
            os.unlink(target)
        except OSError:
            pass
        print(f"[报告归档] 移动失败 {src.name}: {exc}")
        return None
    return target


def archive_previous_reports(
    output_dir: Path,
    *,
    keep_path: Path,
    key_func: Callable[[str], Optional[str]],
    archive_root: Optional[Path] = None,
) -> List[Path]:
    """把同组旧报告移动到归档目录，只保留 keep_path 这一份。

    入参:
        output_dir: 报告主目录（如 factor_data/reports/satellite）。
        keep_path: 本次刚写入的报告路径（永不移动）。
        key_func: 文件名 → 分组键（None 表示不参与归档）。
        archive_root: 归档根目录；None 时用 output_dir.parent / "_archive" / output_dir.name。
    出参:
        被移动的文件路径列表。
    边界:
        移动失败只打印告警；同一分组内非最新文件全部归档。
    """
    output_dir = Path(output_dir)
    keep_path = Path(keep_path)
    archive_dir = Path(archive_root) if archive_root else (
        output_dir.parent / "_archive" / output_dir.name
    )
    keep_key = key_func(keep_path.name)
    if keep_key is None:
        return []
    moved: List[Path] = []
    for path in sorted(output_dir.iterdir()):
        if not path.is_file() or path == keep_path:
            continue
        if key_func(path.name) != keep_key:
            continue
        target = _move_into_archive(path, archive_dir)
        if target is not None:
            moved.append(target)
    if moved:
        print(
            f"[报告归档] {keep_key}: 保留 {keep_path.name}，"
            f"归档 {len(moved)} 个旧报告 → {archive_dir}"
        )
    return moved


def archive_stale_snapshots(
    output_dir: Path,
    *,
    prefixes: Iterable[str],
    keep_last: int = 3,
    archive_root: Optional[Path] = None,
    extensions: Iterable[str] = ("json", "md"),
) -> List[Path]:
    """批次快照（如 admitted_audit/audit_<ts>.json）保留最新 keep_last 组，其余归档。

    入参:
        output_dir: 快照目录。
        prefixes: 参与归档的文件名前缀（如 ("audit_",)）。
        keep_last: 保留的最新时间戳组数（<=0 表示不归档）。
        archive_root: 归档目录；None 时用 output_dir / "_archive"。
        extensions: 参与归档的扩展名。
    出参:
        被移动的文件路径列表。
    说明:
        组键为时间戳（不含扩展名），同组 json/md 一起保留或一起归档；
        latest.json / latest.md 名字不含时间戳，不参与归档。
    """
    output_dir = Path(output_dir)
    if keep_last <= 0 or not output_dir.exists():
        return []
    archive_dir = Path(archive_root) if archive_root else output_dir / "_archive"
    exts = {e.lstrip(".").lower() for e in extensions}
    groups: dict[str, List[Path]] = {}
    for path in sorted(output_dir.iterdir()):
        if not path.is_file() or path.suffix.lstrip(".").lower() not in exts:
            continue
        if not any(path.name.startswith(p) for p in prefixes):
            continue
        ts = _timestamp_of(path)
        if ts is None:
            continue
        groups.setdefault(ts.strftime("%Y%m%d_%H%M%S"), []).append(path)
    if len(groups) <= keep_last:
        return []
    keep = sorted(groups)[-keep_last:]
    moved: List[Path] = []
    for key in sorted(groups):
        if key in keep:
            continue
        for path in groups[key]:
            target = _move_into_archive(path, archive_dir)
            if target is not None:
                moved.append(target)
    if moved:
        print(
            f"[报告归档] 快照保留最新 {keep_last} 组，归档 {len(moved)} 个文件 → {archive_dir}"
        )
    return moved
