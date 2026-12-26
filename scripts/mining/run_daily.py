"""run_daily.py — 因子自动挖掘日批编排（P0-3 无人值守入口）。

[定位]
    把原先分散的三步串成一条可定时执行的流水线：
      1) 快筛挖掘  scripts/mining/mine_factors.py   （随机种子按日期派生，日批不同）
      2) 深评+准入 scripts/mining/promote_pending.py --limit N --run [--admit]
      3) 收尾汇总  账本 verdict 分布 + 本批摘要 → factor_data/mining/_runs/<日期>/run_report.json

[用法]
    $env:PYTHONPATH="src"
    python scripts/mining/run_daily.py                    # 完整一轮（默认 budget=3000, 深评 6 条）
    python scripts/mining/run_daily.py --skip-mine        # 只推进积压队列的深评
    python scripts/mining/run_daily.py --skip-promote     # 只挖不快评
    python scripts/mining/run_daily.py --budget 500 --promote-limit 1 --admit

[注意]
    - 同一时间只允许一轮在跑：factor_data/mining/_runs/run.lock 使用原子创建，
      并通过 PID 存活校验区分真实运行与异常中断残留；--force 可显式覆盖。
    - 任一步子进程非 0 退出，汇总仍会写 run_report.json（便于排查），但本脚本返回非 0。
    - Windows 定时任务示例（每天 22:30）：
      schtasks /Create /SC DAILY /ST 22:30 /TN "QlibMiningDaily" /TR ^
        "powershell -NoProfile -Command \"$env:PYTHONPATH='E:\\Quant\\Qlibworks\\src'; & 'E:\\Conda_env\\Qlib_env\\python.exe' 'E:\\Quant\\Qlibworks\\scripts\\mining\\run_daily.py'\""
"""
from __future__ import annotations

import argparse
import json
import os
import sqlite3
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PY = sys.executable
MINING_DIR = ROOT / "factor_data" / "mining"
RUNS_DIR = MINING_DIR / "_runs"
LOCK_FILE = RUNS_DIR / "run.lock"
LEDGER_DB = MINING_DIR / "trials.db"
LOCK_MALFORMED_GRACE_SEC = 60
_LOCK_TOKEN: str | None = None
# 深评默认批量（保持既有节奏）；显式 --promote-limit 或 --adaptive-promote 会覆盖
DEFAULT_PROMOTE_LIMIT = 6

if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from qlworks.mining import quota_policy as quota  # noqa: E402 配额口径唯一定义处

from qlworks.mining.bridge import atomic_write_text  # noqa: E402
from qlworks.pipeline_config import END_TIME  # noqa: E402
from qlworks.runtime_manifest import collect_runtime_manifest  # noqa: E402


def _tee_run(cmd: list[str], log_path: Path, env: dict) -> int:
    """执行子进程并把 stdout/stderr 落盘到 log_path；返回退出码。"""
    t0 = time.time()
    with open(log_path, "a", encoding="utf-8") as fh:
        fh.write("\n$ " + " ".join(cmd) + "\n")
        fh.flush()
        rc = subprocess.run(cmd, cwd=str(ROOT), env=env, stdout=fh,
                            stderr=subprocess.STDOUT).returncode
        fh.write(f"\n[exit] rc={rc} elapsed={time.time() - t0:.1f}s\n")
    print(f"  -> 日志 {log_path.name}  rc={rc}  耗时 {time.time() - t0:.1f}s", flush=True)
    return rc


def _ledger_counts() -> dict:
    """读账本各 verdict 计数（只读，不建表；DB 不存在返回空 dict）。"""
    if not LEDGER_DB.exists():
        return {}
    try:
        conn = sqlite3.connect(
            f"file:{LEDGER_DB}?mode=ro", uri=True, timeout=30.0
        )
        try:
            conn.execute("PRAGMA busy_timeout=30000")
            rows = conn.execute("SELECT verdict, COUNT(*) FROM trials GROUP BY 1").fetchall()
            return {str(k): int(v) for k, v in rows}
        finally:
            conn.close()
    except Exception as exc:
        return {"_error": str(exc)}


# ── Alpha 入池口径 ───────────────────────────────────────────────────
# 账本 verdict='admit' 只表示"通过深评三关准入"，其中 risk 家族因子会被
# mining_risk_candidates.json / factor_assets.status='risk_staged' 隔离，不参与 Alpha 配权。
# 因此统计 Alpha 入池数时必须排除 risk 家族与 risk_staged 资产，否则会把风控备选
# 因子（如 M_D9D1045C）算成 Alpha 因子。
def _alpha_admit_stats() -> dict:
    """统计 Alpha 入池数（排除 risk 家族与 risk_staged 资产）。

    出参:
        {"alpha_admit": int, "admit_raw": int, "excluded_risk": [因子名...],
         "error": 可选错误串}
        账本不存在或不可读时返回 {"alpha_admit": 0, "admit_raw": 0, "excluded_risk": []}。
    """
    empty = {"alpha_admit": 0, "admit_raw": 0, "excluded_risk": []}
    if not LEDGER_DB.exists():
        return empty
    try:
        conn = sqlite3.connect(
            f"file:{LEDGER_DB}?mode=ro", uri=True, timeout=30.0
        )
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA busy_timeout=30000")
            rows = conn.execute(
                """
                SELECT t.fingerprint, COALESCE(t.family, '') AS family,
                       COALESCE(fa.asset_name, '') AS asset_name,
                       COALESCE(fa.asset_status, '') AS asset_status
                  FROM trials t
                  LEFT JOIN (
                        SELECT fingerprint,
                               MIN(name) AS asset_name,
                               MAX(status) AS asset_status
                          FROM factor_assets
                         WHERE fingerprint IS NOT NULL AND fingerprint != ''
                         GROUP BY fingerprint
                  ) fa ON fa.fingerprint = t.fingerprint
                 WHERE t.verdict = 'admit'
                """
            ).fetchall()
        finally:
            conn.close()
    except sqlite3.Error as exc:
        return {**empty, "error": str(exc)}
    excluded = []
    alpha = 0
    for row in rows:
        is_risk = (
            row["family"] == "risk"
            or row["asset_status"] == "risk_staged"
            or row["family"].startswith("risk")
        )
        if is_risk:
            excluded.append(row["asset_name"] or row["fingerprint"])
        else:
            alpha += 1
    return {"alpha_admit": alpha, "admit_raw": len(rows), "excluded_risk": excluded}


def _queue_depths() -> dict:
    """读取深评积压深度（deferred / computed / to_warehouse），供自适应批量判断。

    risk_deferred 合并计入 deferred：它同样是"过了快筛、尚未进下游"的积压，
    按总积压触发放大判据保持与拆分 verdict 之前完全一致的行为。

    出参:
        {"deferred": n, "computed": n, "to_warehouse": n}；账本不可读时全 0。
    """
    depths = {"deferred": 0, "computed": 0, "to_warehouse": 0}
    if not LEDGER_DB.exists():
        return depths
    try:
        conn = sqlite3.connect(
            f"file:{LEDGER_DB}?mode=ro", uri=True, timeout=30.0
        )
        try:
            conn.execute("PRAGMA busy_timeout=30000")
            rows = conn.execute(
                "SELECT verdict, COUNT(*) FROM trials "
                "WHERE verdict IN ('deferred', 'risk_deferred', 'computed', 'to_warehouse')"
                " GROUP BY 1"
            ).fetchall()
        finally:
            conn.close()
    except sqlite3.Error:
        return depths
    for verdict, count in rows:
        key = "deferred" if verdict == "risk_deferred" else verdict
        if key in depths:
            depths[key] += int(count)
    return depths


def resolve_promote_limit(
    explicit: int | None,
    *,
    adaptive: bool = False,
    depths: dict | None = None,
    base: int = DEFAULT_PROMOTE_LIMIT,
    deferred_threshold: int = 200,
    computed_threshold: int = 50,
    min_limit: int = 12,
    max_limit: int = 20,
) -> tuple[int, str]:
    """确定本批深评条数（显式 --promote-limit 优先，其次自适应，最后默认值）。

    入参:
        explicit: 显式传入的 --promote-limit；None 表示未显式指定。
        adaptive: 是否启用按积压深度自适应放大。
        depths: _queue_depths() 结果；None 时通过 depths_provider 读账本。
        base: 默认批量（6，保持既有节奏）。
        deferred_threshold: deferred 积压阈值（达到即触发放大）。
        computed_threshold: computed 积压阈值（达到即触发放大）。
        min_limit / max_limit: 触发后的放大区间（12~20）。
    出参:
        (本批深评条数, 判定说明)。判定说明用于日志与 run_report 留痕。
    说明:
        纯算法已下沉到 qlworks.mining.quota_policy（与 mine_factors 共用同一口径），
        本函数只负责把脚本层的账本查询 _queue_depths 注入进去，保持外部行为不变。
    """
    return quota.resolve_promote_limit(
        explicit,
        adaptive=adaptive,
        depths=depths,
        depths_provider=_queue_depths,
        base=base,
        deferred_threshold=deferred_threshold,
        computed_threshold=computed_threshold,
        min_limit=min_limit,
        max_limit=max_limit,
    )


def _latest_summary(exclude=None) -> str | None:
    """本批 mine_factors 产出的最新摘要 JSON 路径（无则 None）。

    入参:
        exclude: 本轮开始前已存在的摘要路径集合，用于避免回指旧批次。
    """
    excluded = {str(p) for p in (exclude or ())}
    cands = [
        p for p in MINING_DIR.glob("mine_summary_*.json")
        if str(p) not in excluded
    ]
    cands.sort(key=lambda p: p.stat().st_mtime)
    return str(cands[-1]) if cands else None


def _pid_alive(pid: int) -> bool:
    """检查 PID 是否仍存活，避免把长时间运行的真实任务误判为过期锁。"""
    try:
        pid = int(pid)
    except (TypeError, ValueError):
        return False
    if pid <= 0:
        return False
    if os.name == "nt":
        try:
            import ctypes

            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel32.OpenProcess.argtypes = [
                ctypes.c_ulong, ctypes.c_int, ctypes.c_ulong
            ]
            kernel32.OpenProcess.restype = ctypes.c_void_p
            kernel32.GetExitCodeProcess.argtypes = [
                ctypes.c_void_p, ctypes.POINTER(ctypes.c_ulong)
            ]
            kernel32.GetExitCodeProcess.restype = ctypes.c_int
            kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
            handle = kernel32.OpenProcess(0x1000, False, pid)
            if not handle:
                return ctypes.get_last_error() == 5
            try:
                code = ctypes.c_ulong()
                ok = kernel32.GetExitCodeProcess(handle, ctypes.byref(code))
                return bool(ok) and code.value == 259
            finally:
                kernel32.CloseHandle(handle)
        except Exception:
            return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def _lock_state() -> tuple[bool, str]:
    """判断现有锁是否仍由存活进程持有。

    出参: (active, reason)。PID 存活即视为有效；PID 已退出或锁损坏超过
    宽限期则视为陈旧锁。
    """
    try:
        age = max(time.time() - LOCK_FILE.stat().st_mtime, 0.0)
    except FileNotFoundError:
        return False, ""
    data = None
    try:
        data = json.loads(LOCK_FILE.read_text(encoding="utf-8"))
    except Exception:
        data = None
    pid = data.get("pid") if isinstance(data, dict) else None
    try:
        pid_int = int(pid) if pid is not None else 0
    except (TypeError, ValueError):
        pid_int = 0
    if pid_int > 0:
        if _pid_alive(pid_int):
            return True, f"PID {pid_int} 仍在运行（锁已存在 {age:.0f}s）"
        return False, f"PID {pid_int} 已退出，检测到陈旧锁"
    if age < LOCK_MALFORMED_GRACE_SEC:
        return True, f"锁文件尚未写完（{age:.0f}s）"
    return False, "锁文件损坏且超过宽限期"


def _lock_ok(force: bool) -> bool:
    """原子获取运行锁；存活 PID 持锁时拒绝，陈旧锁自动回收。"""
    global _LOCK_TOKEN
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    if LOCK_FILE.exists():
        if force:
            print(f"[锁定] --force 覆盖现有锁: {LOCK_FILE}", flush=True)
        else:
            active, why = _lock_state()
            if active:
                print(f"[锁定] {LOCK_FILE} 有效：{why}；等待或加 --force", flush=True)
                return False
            print(f"[锁定] 回收陈旧锁：{why}", flush=True)
        try:
            LOCK_FILE.unlink()
        except FileNotFoundError:
            pass
        except Exception as exc:
            print(f"[锁定] 无法移除旧锁: {exc}", flush=True)
            return False

    token = f"{os.getpid()}-{time.time_ns()}"
    payload = json.dumps({
        "pid": os.getpid(),
        "token": token,
        "started_at": datetime.now().isoformat(timespec="seconds"),
    }, ensure_ascii=False)
    try:
        fd = os.open(str(LOCK_FILE), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(payload)
                fh.flush()
                os.fsync(fh.fileno())
        except Exception:
            try:
                LOCK_FILE.unlink()
            except OSError:
                pass
            raise
    except FileExistsError:
        return False
    _LOCK_TOKEN = token
    return True


def _release_lock() -> None:
    """仅释放当前进程持有的锁，避免 --force 场景误删其他运行锁。"""
    global _LOCK_TOKEN
    token = _LOCK_TOKEN
    _LOCK_TOKEN = None
    if not token or not LOCK_FILE.exists():
        return
    try:
        data = json.loads(LOCK_FILE.read_text(encoding="utf-8"))
        if data.get("token") == token:
            LOCK_FILE.unlink()
    except Exception:
        pass


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="因子自动挖掘日批编排（快筛 → 深评准入 → 三项审计 → 汇总）")
    ap.add_argument("--budget", type=int, default=3000, help="快筛试次预算（默认 3000）")
    ap.add_argument("--family", default="auto", help="快筛家族（auto/quality/value/...）")
    ap.add_argument("--seed", type=int, default=0, help="随机种子；0=按日期 YYYYMMDD 派生")
    ap.add_argument("--revive-deferred", type=int, default=0,
                    help="从 deferred 池复活的条数（默认 0：实测 40 条 momentum 复活样本"
                         "alpha 放行率为 0，见 docs/deferred审计_20261225.md 第八节）")
    ap.add_argument("--promote-limit", type=int, default=None,
                    help=f"深评队列本批条数（默认 {DEFAULT_PROMOTE_LIMIT}；每条约 5-10 分钟；"
                         "显式传入时忽略 --adaptive-promote）")
    ap.add_argument("--quota", type=int, default=None,
                    help="快筛 alpha 放行条数；缺省与深评吞吐联动派生为 "
                         "max(1, promote_limit - risk_quota)，避免每日放行多于每日消化")
    ap.add_argument("--risk-quota", type=int, default=2,
                    help="risk 家族单独放行条数（不占 alpha 名额，默认 2）")
    ap.add_argument("--adaptive-promote", action="store_true",
                    help="按深评积压深度自适应放大批量：deferred>=阈值或 computed>=阈值时"
                         "在 12~20 条之间取值（未达阈值仍用默认 6）")
    ap.add_argument("--adaptive-deferred-threshold", type=int, default=200,
                    help="--adaptive-promote 的 deferred 积压阈值（默认 200）")
    ap.add_argument("--adaptive-computed-threshold", type=int, default=50,
                    help="--adaptive-promote 的 computed 积压阈值（默认 50）")
    ap.add_argument("--adaptive-max-limit", type=int, default=20,
                    help="--adaptive-promote 放大上限（默认 20，下限固定 12）")
    ap.add_argument("--admit", dest="admit", action="store_true", default=True,
                    help="深评后走三关准入（默认开）")
    ap.add_argument("--no-admit", dest="admit", action="store_false", help="只深评不准入")
    ap.add_argument("--walk-forward", action="store_true", help="深评启用 Walk-Forward（更慢）")
    ap.add_argument("--skip-mine", action="store_true", help="跳过快筛挖掘")
    ap.add_argument("--enable-cross-section", action="store_true",
                    help="向 mine_factors.py 透传截面算子开关（CSRank/CSGroup* 等）")
    ap.add_argument("--skip-promote", action="store_true", help="跳过深评")
    ap.add_argument("--skip-audit", action="store_true",
                    help="跳过入池因子三项审计（价格暴露/同质/2023+ OOS）")
    ap.add_argument("--no-audit-quarantine", action="store_true",
                    help="审计门发现未通过时不自动隔离（仅报告，不改为 retired）")
    ap.add_argument("--force", action="store_true", help="忽略未过期运行锁强跑")
    args = ap.parse_args(argv)

    if not _lock_ok(args.force):
        return 2
    day = datetime.now().strftime("%Y%m%d")
    run_dir = RUNS_DIR / day
    run_dir.mkdir(parents=True, exist_ok=True)
    prior_summaries = {str(p) for p in MINING_DIR.glob("mine_summary_*.json")}
    seed = args.seed or int(day)
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")

    t_start = time.time()
    report: dict = {
        "day": day, "seed": seed, "args": vars(args),
        "started_at": datetime.now().isoformat(timespec="seconds"),
        "manifest": collect_runtime_manifest(data_cutoff=END_TIME),
        "stages": {},
    }
    report_path = run_dir / "run_report.json"
    # 深评批量：显式 --promote-limit > --adaptive-promote（按积压深度放大 12~20）> 默认 6
    promote_limit, promote_limit_reason = resolve_promote_limit(
        args.promote_limit,
        adaptive=args.adaptive_promote,
        base=DEFAULT_PROMOTE_LIMIT,
        deferred_threshold=args.adaptive_deferred_threshold,
        computed_threshold=args.adaptive_computed_threshold,
        max_limit=args.adaptive_max_limit,
    )
    report["promote_limit"] = {
        "value": promote_limit,
        "reason": promote_limit_reason,
        "adaptive": bool(args.adaptive_promote and args.promote_limit is None),
    }
    # [P0-2] 配额与吞吐联动：快筛放行数不得超过当日深评条数，否则 to_warehouse 队列
    # 结构性堆积（历史曾积压 126 条而 computed 仅 21 条）。alpha 填满剩余名额，risk 独立。
    alpha_quota, risk_quota, quota_source = quota.derive_alpha_quota(
        promote_limit, quota=args.quota, risk_quota=args.risk_quota,
    )
    report["quota_plan"] = {
        "alpha": alpha_quota, "risk": risk_quota,
        "source": quota_source,
        "promote_limit": int(promote_limit),
    }
    notice = quota.quota_pressure_notice(alpha_quota, risk_quota, promote_limit)
    if notice:
        print(f"[配额提示] {notice}", flush=True)
    print(f"=== run_daily {day}  seed={seed}  budget={args.budget}  "
          f"promote_limit={promote_limit} quota={alpha_quota}+{risk_quota} "
          f"admit={args.admit} ===", flush=True)
    if args.adaptive_promote or args.promote_limit is not None:
        print(f"[深评批量] {promote_limit_reason}", flush=True)
    try:
        from qlworks.mining.lite_eval import cleanup_stale_cache

        cache_info = cleanup_stale_cache(MINING_DIR / "cache", dry_run=False)
        report["cache_cleanup"] = {
            "stale": cache_info.get("stale", 0),
            "deleted": cache_info.get("deleted", 0),
            "freed_bytes": cache_info.get("freed_bytes", 0),
            "freed_mb": cache_info.get("freed_mb", 0.0),
            # 删除必须可追溯：只记总数时无法判断"删的是旧签名还是有效面板"
            "files_total": len(cache_info.get("files", []) or []),
            "files_sample": (cache_info.get("files", []) or [])[:20],
            "errors": cache_info.get("errors", []),
        }
        try:
            from qlworks.evaluation import DEFAULT_CONFIG
            from qlworks.evaluation.factor_store import FactorStore

            scratch_info = FactorStore(DEFAULT_CONFIG).cleanup_scratch(
                max_age_days=14.0, dry_run=False
            )
            report["scratch_cleanup"] = scratch_info
        except Exception as scratch_exc:
            report["scratch_cleanup"] = {"error": str(scratch_exc)}
        if cache_info.get("deleted", 0):
            print(f"[缓存] 清理旧缓存 {cache_info['deleted']} 个，"
                  f"释放 {cache_info.get('freed_mb', 0.0)} MB", flush=True)
    except Exception as exc:
        report["cache_cleanup"] = {"error": str(exc)}
        print(f"[缓存] 清理跳过：{exc}", flush=True)
    try:
        if not args.skip_mine:
            print("[1/4] 快筛挖掘 ...", flush=True)
            cmd = [PY, str(ROOT / "scripts" / "mining" / "mine_factors.py"),
                   "--budget", str(args.budget), "--seed", str(seed),
                   "--family", args.family, "--revive-deferred", str(args.revive_deferred),
                   "--quota", str(alpha_quota), "--risk-quota", str(risk_quota)]
            if getattr(args, "enable_cross_section", False):
                cmd.append("--enable-cross-section")
            rc = _tee_run(cmd, run_dir / "mine.log", env)
            report["stages"]["mine"] = {"rc": rc, "log": str(run_dir / "mine.log")}
        if not args.skip_promote:
            print("[2/4] 深评准入 ...", flush=True)
            cmd = [PY, str(ROOT / "scripts" / "mining" / "promote_pending.py"),
                   "--limit", str(promote_limit), "--run"]
            if args.admit:
                cmd.append("--admit")
            if args.walk_forward:
                cmd.append("--walk-forward")
            rc = _tee_run(cmd, run_dir / "promote.log", env)
            report["stages"]["promote"] = {"rc": rc, "log": str(run_dir / "promote.log")}
        if not args.skip_audit:
            print("[3/4] 入池因子三项审计（暴露/同质/2023+ OOS，增量） ...", flush=True)
            cmd = [PY, str(ROOT / "scripts" / "mining" / "audit_admitted_factors.py"),
                   "--incremental"]
            if not args.no_audit_quarantine:
                cmd.append("--quarantine-failed")
            rc = _tee_run(cmd, run_dir / "audit.log", env)
            report["stages"]["audit"] = {"rc": rc, "log": str(run_dir / "audit.log")}
        bad = [k for k, v in report["stages"].items() if v.get("rc")]
        report["rc"] = 1 if bad else 0
    except Exception as exc:
        report["error"] = str(exc)
        report["rc"] = 1
        print(f"[异常] run_daily 中断: {exc}", flush=True)
    finally:
        print("[4/4] 汇总 ...", flush=True)
        if "ledger" not in report:
            report["ledger"] = _ledger_counts()
        # Alpha 入池口径：账本 admit 含 risk 家族（已转风控备选池），单独给出剔除后计数
        report["alpha_admit"] = _alpha_admit_stats()
        if "latest_summary" not in report:
            report["latest_summary"] = _latest_summary(exclude=prior_summaries)
        report["elapsed_sec"] = round(time.time() - t_start, 1)
        report["finished_at"] = datetime.now().isoformat(timespec="seconds")
        try:
            from qlworks.asset_catalog import FactorAssetCatalog

            _prod_mining = (ROOT / "factor_data" / "mining").resolve()
            _use_prod_catalog = Path(MINING_DIR).resolve() == _prod_mining
            with FactorAssetCatalog(
                db_path=None if _use_prod_catalog else LEDGER_DB,
                root=ROOT,
            ) as _catalog:
                if _use_prod_catalog:
                    _catalog.ensure_bootstrapped(ROOT)
                report["catalog_run_id"] = _catalog.record_run(
                    "run_daily",
                    manifest=report.get("manifest") or {},
                    inputs={"day": day, "seed": seed, "args": vars(args)},
                    outputs={
                        "report_path": str(report_path),
                        "stages": report.get("stages") or {},
                        "ledger": report.get("ledger") or {},
                        "rc": report.get("rc"),
                    },
                    status="completed" if not report.get("rc") else "failed",
                )
        except Exception as exc:
            print(f"[资产目录] 日批运行血缘登记跳过: {exc}", flush=True)
        try:
            atomic_write_text(
                report_path, json.dumps(report, ensure_ascii=False, indent=2)
            )
        except Exception as exc:
            print(f"[汇总] 报告写入失败: {exc}", flush=True)
        bad = [k for k, v in report.get("stages", {}).items() if v.get("rc")]
        if report.get("error"):
            end_note = f"异常={report['error']}"
        elif bad:
            end_note = f"失败阶段={bad}"
        else:
            end_note = "全部成功"
        print(f"[汇总] 账本: {report.get('ledger', {})}", flush=True)
        alpha = report.get("alpha_admit") or {}
        if alpha:
            print(
                f"[汇总] Alpha 入池: {alpha.get('alpha_admit', 0)} 条"
                f"（账本 admit 原始 {alpha.get('admit_raw', 0)} 条，"
                f"剔除 risk 家族 {len(alpha.get('excluded_risk') or [])} 条）",
                flush=True,
            )
        print(f"[汇总] 报告: {report_path}", flush=True)
        print(f"[结束] 耗时 {report['elapsed_sec']}s  {end_note}", flush=True)
        _release_lock()
    return int(report.get("rc", 1))


if __name__ == "__main__":
    sys.exit(main())
