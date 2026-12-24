"""backfill_ast.py — 为历史试次回填 AST 快照与执行引擎标记。

[背景]
    trials.ast_json / trials.backend 是本轮新增的可审计列。历史试次（约 1.8 万行）
    这两列为空，导致"因子资产的唯一权威定义是 qlib 表达式文本"这一语义倒置在
    账本层依然存在：想复核一条老因子走了哪个后端，只能靠人工读表达式猜。
    本脚本按 expr_qlib 反解析补 AST 与后端，纯增量写入，可重复执行（幂等）。

[为什么幂等]
    只更新 ast_json='' 或 backend='' 的行；已填写的行一律不动，避免覆盖后续人工订正。

[用法]
    python scripts/mining/backfill_ast.py --dry-run        # 只统计，不写库
    python scripts/mining/backfill_ast.py                  # 备份后写入
    python scripts/mining/backfill_ast.py --no-backup      # 跳过备份（不建议）

[边界]
    qlib 表达式无法解析（历史手写或非 grammar 语法）的行会被跳过并计入 unsupported，
    不会写入伪造 AST；这类行需要人工确认后再决定补录或归档。
"""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from qlworks.mining.ledger import Ledger, TrialRecord  # noqa: E402

DEFAULT_DB = ROOT / "factor_data" / "mining" / "trials.db"


def _backup(db_path: Path) -> Path:
    """用 sqlite 备份接口复制整库（含 WAL），返回备份文件路径。"""
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    target = db_path.with_suffix(f".db.bak_{stamp}")
    src = sqlite3.connect(str(db_path))
    dst = sqlite3.connect(str(target))
    try:
        src.backup(dst)
    finally:
        dst.close()
        src.close()
    return target


def _prune_backups(db_path: Path, keep: int = 5) -> list[Path]:
    """只保留最近的 keep 份本脚本自动生成的备份（.bak_YYYYMMDD_HHMMSS）；keep<=0 不清理。

    仅匹配严格时间戳后缀：人工加描述后缀（如 .bak_20261223_223714_direction_provenance）
    的历史备份一律不动，避免误删用户手工命名的存档。
    入参/出参: db_path 原库路径；返回被删除的备份路径列表。
    """
    if int(keep) <= 0 or not db_path.exists():
        return []
    pattern = re.compile(rf"^{re.escape(db_path.name)}\.bak_\d{{8}}_\d{{6}}$")
    candidates = sorted(
        (p for p in db_path.parent.iterdir() if p.is_file() and pattern.match(p.name)),
        key=lambda p: p.name,
        reverse=True,
    )
    removed: list[Path] = []
    for old in candidates[int(keep):]:
        try:
            old.unlink()
            removed.append(old)
        except OSError as exc:
            print(f"[备份清理] 删除失败 {old.name}: {exc}")
    return removed


def normalize_ast_json(conn: sqlite3.Connection, table: str, pk_col: str) -> dict:
    """把表内非空 ast_json 统一重写为 G.ast_payload 包装格式；无法解析的行保持原样。

    兼容历史裸 node_to_dict 与简包装（含 ast 键无 fingerprint）两种旧格式。
    """
    from qlworks.mining import grammar as G

    rows = conn.execute(
        f"SELECT {pk_col}, ast_json FROM {table} WHERE COALESCE(ast_json, '') <> ''"
    ).fetchall()
    updates = []
    for row in rows:
        pk_val, raw = row[0], row[1]  # 兼容默认 tuple 与 sqlite3.Row
        try:
            node = G.ast_from_json(raw)
            payload = G.ast_payload(node)
            blob = json.dumps(payload, ensure_ascii=False, sort_keys=True)
            updates.append((blob, str(payload["schema"]), str(payload["grammar_version"]), pk_val))
        except Exception:  # noqa: BLE001 单条旧快照损坏不阻断整批归一
            continue
    for blob, schema, grammar_version, pk in updates:
        if table == "factor_assets":
            conn.execute(
                "UPDATE factor_assets SET ast_json = ?, "
                "ast_schema = COALESCE(NULLIF(ast_schema,''), ?), "
                "grammar_version = COALESCE(NULLIF(grammar_version,''), ?) WHERE factor_id = ?",
                (blob, schema, grammar_version, pk),
            )
        else:
            conn.execute("UPDATE trials SET ast_json = ? WHERE trial_id = ?", (blob, pk))
    return {"scanned": len(rows), "updated": len(updates), "unsupported": len(rows) - len(updates)}


def _backfill_assets(db_path: Path, dry_run: bool = False,
                     library_exprs: dict[str, str] | None = None) -> int:
    """回填 factor_assets 的 AST 四列与缺失的 search_space_version。

    入参:
        db_path: 统一库路径（账本与资产目录同库）。
        dry_run: 只统计不写库。
        library_exprs: 可选的外部 name→qlib 字典；None 时自动加载项目因子库 YAML。
    出参:
        进程退出码（0 成功）。
    说明:
        与 trials 回填同一套推导逻辑（asset_catalog._ast_columns）。对 expr_qlib
        为空的历史资产，先从本地 factor_library YAML 字典按 name 找回权威表达式
        再解析 AST；仍找不到定义的行保持 AST 为空（不伪造），只如实汇报清单。
        空 search_space_version 优先沿 source_trial_id 取来源试次的空间，否则取
        默认空间指纹，与 ledger._resolve_search_space_version 口径一致。
    """
    from qlworks.asset_catalog import (
        FactorAssetCatalog,
        _CURATED_EXPR_REWRITES,
        _ast_columns,
        _library_qlib_fallbacks,
    )
    from qlworks.mining import grammar as G

    if library_exprs is None:
        root = db_path.resolve().parents[2]
        library_exprs = _library_qlib_fallbacks(root)
    library_exprs = {**library_exprs, **_CURATED_EXPR_REWRITES}

    with FactorAssetCatalog(db_path=str(db_path)) as catalog:
        rows = catalog.conn.execute(
            "SELECT factor_id, name, source_trial_id, expr_qlib, definition_json, "
            "ast_json, backend FROM factor_assets "
            "WHERE COALESCE(ast_json, '') = '' OR COALESCE(backend, '') = '' "
            "OR COALESCE(search_space_version, '') = ''"
        ).fetchall()
        print(f"[资产] 待补行数 = {len(rows)}")
        default_space = G.search_space_version()
        stats: Counter[str] = Counter()
        recovered_from_library: list[str] = []
        unresolved: list[str] = []
        pending: list[tuple] = []
        for row in rows:
            definition = {}
            try:
                loaded = json.loads(row["definition_json"] or "{}")
                if isinstance(loaded, dict):
                    definition = loaded
            except Exception:  # noqa: BLE001 脏 JSON 按空定义处理
                definition = {}
            expr_qlib = row["expr_qlib"] or ""
            from_library = False
            if not expr_qlib.strip() and row["name"] in library_exprs:
                expr_qlib = library_exprs[row["name"]]
                from_library = True
            ast_json, schema, grammar_version, backend = _ast_columns(
                definition, expr_qlib
            )
            # 已有 AST 的行不覆盖原快照，只补空列
            if not (row["ast_json"] or ""):
                if not ast_json:
                    stats["unsupported"] += 1
                    unresolved.append(row["name"])
                    ast_json, schema, grammar_version, backend = (
                        "", "", "", backend or ""
                    )
                else:
                    stats[backend or "unknown"] += 1
                    if from_library:
                        recovered_from_library.append(row["name"])
            space = ""
            is_cs_new = False
            if not (row["ast_json"] or "") and ast_json:
                stack = [G.ast_from_json(ast_json)]
                while stack:
                    cur = stack.pop()
                    if cur.op in G.CROSS_SECTION_OPS:
                        is_cs_new = True
                        break
                    stack.extend(cur.args)
            if is_cs_new:
                # 含截面算子的因子属于"开启截面"假设族，不能挂到默认非截面空间版本上
                space = G.search_space_version(enable_cross_section=True)
            else:
                if row["source_trial_id"]:
                    t_row = catalog.conn.execute(
                        "SELECT search_space_version FROM trials WHERE trial_id = ?",
                        (row["source_trial_id"],),
                    ).fetchone()
                    if t_row and t_row["search_space_version"]:
                        space = str(t_row["search_space_version"])
                space = space or default_space
            recovered_new_expr = from_library and bool(ast_json) and not (
                row["expr_qlib"] or ""
            ).strip()
            new_expr = expr_qlib if recovered_new_expr else (row["expr_qlib"] or "")
            if recovered_new_expr:
                new_def = dict(definition)
                new_def["expression"] = {
                    **(new_def.get("expression") or {}), "qlib": new_expr,
                }
            else:
                new_def = definition
            pending.append((
                ast_json, schema, grammar_version, backend, space, new_expr,
                json.dumps(new_def, ensure_ascii=False, sort_keys=True),
                row["factor_id"],
            ))
        print(f"[资产] 可补 AST {len(pending) - len(unresolved)} 行；按后端分布 {dict(stats)}")
        print(f"[资产] 其中从因子库 YAML 找回表达式并补齐 {len(recovered_from_library)} 行: "
              f"{sorted(recovered_from_library)}")
        print(f"[资产] 仍无权威定义、AST 保持留空（不伪造）{len(unresolved)} 行: "
              f"{sorted(unresolved)}")
        if dry_run:
            print("[dry-run] 未写库")
            return 0
        catalog.conn.executemany(
            "UPDATE factor_assets SET ast_json = CASE WHEN COALESCE(ast_json, '') = '' "
            "THEN ? ELSE ast_json END, "
            "ast_schema = CASE WHEN COALESCE(ast_schema, '') = '' THEN ? ELSE ast_schema END, "
            "grammar_version = CASE WHEN COALESCE(grammar_version, '') = '' "
            "THEN ? ELSE grammar_version END, "
            "backend = CASE WHEN COALESCE(backend, '') = '' THEN ? ELSE backend END, "
            "search_space_version = CASE WHEN COALESCE(ast_json, '') = '' "
            "THEN ? ELSE search_space_version END, expr_qlib = ?, definition_json = ? "
            "WHERE factor_id = ?",
            pending,
        )
        catalog.conn.commit()
        left = catalog.conn.execute(
            "SELECT COUNT(*) FROM factor_assets WHERE COALESCE(ast_json, '') = ''"
        ).fetchone()[0]
        space_left = catalog.conn.execute(
            "SELECT COUNT(*) FROM factor_assets "
            "WHERE COALESCE(search_space_version, '') = ''"
        ).fetchone()[0]
        print(f"[资产] 写入完成；AST 仍为空 {left} 行，空间版本仍为空 {space_left} 行")
        return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="回填 trials.ast_json / backend")
    parser.add_argument("--db", default=str(DEFAULT_DB), help="账本数据库路径")
    parser.add_argument("--dry-run", action="store_true", help="只统计不写库")
    parser.add_argument("--no-backup", action="store_true", help="跳过备份")
    parser.add_argument(
        "--refresh-backend",
        action="store_true",
        help="按当前 OperatorSpec 重算全部行的 backend（算子能力升级后使用）",
    )
    parser.add_argument(
        "--assets",
        action="store_true",
        help="回填 factor_assets 表的 AST/版本/后端四列（旧库加列后使用）",
    )
    parser.add_argument(
        "--normalize-ast",
        action="store_true",
        help="把 trials/factor_assets 的存量 ast_json 统一归一为 ast_payload 包装格式",
    )
    parser.add_argument(
        "--keep-backups",
        type=int,
        default=5,
        help="写入成功后仅保留最近 N 份本库 .bak_ 备份（默认 5；0 表示不清理）",
    )
    args = parser.parse_args()

    db_path = Path(args.db)
    if not db_path.exists():
        print(f"[错误] 账本不存在: {db_path}")
        return 2

    backup = None
    if not args.dry_run and not args.no_backup:
        backup = _backup(db_path)
        print(f"[备份] {backup}")

    def _cleanup_backups() -> None:
        if backup is not None:
            removed = _prune_backups(db_path, int(args.keep_backups))
            if removed:
                print(f"[备份清理] 按 keep={args.keep_backups} 清理旧备份 {len(removed)} 份")

    if args.normalize_ast:
        from qlworks.mining.ledger import Ledger as _L  # 确保 ic_weekly_dates 等新列迁移就位
        _led = _L(str(db_path))
        _led.conn.close()
        raw_conn = sqlite3.connect(str(db_path))
        try:
            res_t = normalize_ast_json(raw_conn, "trials", "trial_id")
            has_assets = raw_conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='factor_assets'"
            ).fetchone()
            res_a = normalize_ast_json(raw_conn, "factor_assets", "factor_id") if has_assets else None
            if args.dry_run:
                raw_conn.rollback()
            else:
                raw_conn.commit()
            print(f"[归一 AST] trials={res_t} factor_assets={res_a} dry_run={args.dry_run}")
        finally:
            raw_conn.close()
        _cleanup_backups()
        return 0

    ledger = Ledger(str(db_path))
    try:
        if args.assets:
            rc = _backfill_assets(db_path, dry_run=args.dry_run)
            _cleanup_backups()
            return rc
        where = (
            "SELECT trial_id, fingerprint, expr_qlib, ast_json, backend FROM trials"
            if args.refresh_backend
            else "SELECT trial_id, fingerprint, expr_qlib, ast_json, backend FROM trials "
                 "WHERE COALESCE(ast_json, '') = '' OR COALESCE(backend, '') = ''"
        )
        rows = ledger.conn.execute(where).fetchall()
        print(f"[范围] 待补行数 = {len(rows)}" + ("（refresh-backend 全量重算）" if args.refresh_backend else ""))
        if not rows:
            print("[完成] 无需回填")
            _cleanup_backups()
            return 0

        stats: Counter[str] = Counter()
        pending: list[tuple[str, str, int]] = []
        for row in rows:
            rec = TrialRecord(fingerprint=row["fingerprint"], expr_qlib=row["expr_qlib"])
            ast_json, backend = Ledger._ast_and_backend(rec)  # noqa: SLF001 与写入路径同源
            if not ast_json and not args.refresh_backend:
                stats["unsupported"] += 1
                continue
            stats[backend or "unknown"] += 1
            pending.append((ast_json, backend, row["trial_id"]))

        print(f"[解析] 可回填 {len(pending)} 行；按后端分布 {dict(stats)}")
        if args.dry_run:
            print("[dry-run] 未写库")
            return 0

        if args.refresh_backend:
            # 只改执行引擎标记，AST 快照保持写入时的原样，便于对照能力演进
            ledger.conn.executemany(
                "UPDATE trials SET backend = ? WHERE trial_id = ?",
                [(backend, trial_id) for _, backend, trial_id in pending],
            )
        else:
            ledger.conn.executemany(
                "UPDATE trials SET ast_json = ?, backend = ? "
                "WHERE trial_id = ? AND COALESCE(ast_json, '') = ''",
                pending,
            )
        ledger.conn.commit()
        left = ledger.conn.execute(
            "SELECT COUNT(*) FROM trials WHERE COALESCE(ast_json, '') = ''"
        ).fetchone()[0]
        print(f"[写入] 完成；仍为空 {left} 行（多为无法解析的历史表达式）")
        _cleanup_backups()
        return 0
    finally:
        ledger.conn.close()


if __name__ == "__main__":
    raise SystemExit(main())