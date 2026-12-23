"""离线报告输出路径安全校验。

默认只允许写入系统临时目录与仓库研究输出目录，并在解析绝对路径、符号链接
与 NTFS junction 后再次检查，防止经由链接逃逸到生产数据或凭据文件。
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Iterable, Optional


_FORBIDDEN_NAMES = {
    ".env",
    ".mcp.json",
    ".netrc",
    ".pypirc",
    ".git-credentials",
    "id_rsa",
    "id_ed25519",
}
_FORBIDDEN_PARTS = {".git", ".hg", ".svn"}


def _default_repo_root() -> Path:
    """返回仓库根目录。"""
    return Path(__file__).resolve().parents[2]


def _absolute_and_resolved(path: Path) -> tuple[Path, Path]:
    """返回规范化绝对路径与解析现有链接后的真实路径。

    入参:
        path: 用户提供的输出路径，父目录可能尚不存在。
    出参:
        (lexical, resolved)；两者均为绝对路径。
    边界:
        从最近存在的祖先开始 resolve，再拼接未创建的尾段，最后再 resolve；
        因而父目录不存在时仍能识别现有 junction/symlink 指向。
    """
    lexical = Path(os.path.abspath(os.fspath(path)))
    cur = lexical
    tail: list[str] = []
    while not cur.exists():
        parent = cur.parent
        if parent == cur:
            break
        tail.insert(0, cur.name)
        cur = parent
    try:
        base = cur.resolve(strict=False)
    except OSError:
        base = cur
    resolved = base.joinpath(*tail).resolve(strict=False)
    return lexical, resolved


def _is_within(path: Path, root: Path) -> bool:
    """判断 path 是否位于 root 或其任意子路径。"""
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def _has_forbidden_name(path: Path) -> bool:
    """检查凭据文件名与版本控制内部目录。"""
    for part in path.parts:
        lowered = part.lower()
        if lowered in _FORBIDDEN_NAMES or lowered.startswith(".env."):
            return True
        if lowered in _FORBIDDEN_PARTS:
            return True
    return False


def resolve_safe_output_path(
    path: str | os.PathLike,
    *,
    repo_root: Optional[Path] = None,
    allowed_roots: Optional[Iterable[str | os.PathLike]] = None,
) -> Path:
    """校验并返回安全输出路径；不安全时抛出 ValueError。

    入参:
        path: 待写入输出路径。
        repo_root: 仓库根目录；默认从模块位置推导。
        allowed_roots: 覆盖允许写入的根目录集合，仅测试/嵌入调用显式传入。
    出参:
        解析符号链接/junction 后的绝对路径。
    边界:
        默认允许系统临时目录、仓库 outputs/ 与 runtime/offline_reports/；
        凭据文件、VCS 内部目录、factor_data/ 与 qlib_data/ 任意子路径一律拒绝。
        同时检查 lexical 与 resolved 路径，确保链接不能绕过。
    异常:
        路径位于禁止位置、非允许根目录或最终目标为现有目录时抛出 ValueError。
    """
    root = Path(repo_root).resolve() if repo_root is not None else _default_repo_root()
    if allowed_roots is None:
        temp_root = Path(tempfile.gettempdir())
        allowed = (
            Path(os.path.abspath(os.fspath(temp_root))),
            temp_root.resolve(strict=False),
            (root / "outputs").resolve(strict=False),
            (root / "runtime" / "offline_reports").resolve(strict=False),
        )
    else:
        allowed = tuple(Path(item).resolve(strict=False) for item in allowed_roots)

    lexical, resolved = _absolute_and_resolved(Path(path))
    forbidden_roots = (
        (root / "factor_data").resolve(strict=False),
        (root / "qlib_data").resolve(strict=False),
    )
    for candidate in (lexical, resolved):
        if _has_forbidden_name(candidate):
            raise ValueError(f"禁止写入凭据文件或版本控制目录: {candidate}")
        for forbidden in forbidden_roots:
            if _is_within(candidate, forbidden):
                raise ValueError(f"禁止写入生产数据或因子库路径: {candidate}")
    if not any(_is_within(lexical, base) for base in allowed):
        raise ValueError(f"输出路径不在允许的临时/研究输出目录: {lexical}")
    if not any(_is_within(resolved, base) for base in allowed):
        raise ValueError(f"输出路径解析链接后逃逸允许目录: {resolved}")
    if resolved.exists() and resolved.is_dir():
        raise ValueError(f"输出路径不能是目录: {resolved}")
    return resolved


def is_safe_output_path(
    path: str | os.PathLike,
    *,
    repo_root: Optional[Path] = None,
    allowed_roots: Optional[Iterable[str | os.PathLike]] = None,
) -> bool:
    """安全路径检查的布尔封装，不抛出异常。"""
    try:
        resolve_safe_output_path(
            path, repo_root=repo_root, allowed_roots=allowed_roots
        )
        return True
    except (ValueError, OSError):
        return False
