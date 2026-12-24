"""运行环境与数据快照清单，用于挖掘摘要和日批报告复现。"""
from __future__ import annotations

import hashlib
import platform
import subprocess
from pathlib import Path
from typing import Optional

from qlworks.asset_catalog import CATALOG_SCHEMA_VERSION


def _sha1_file(path: Path) -> Optional[str]:
    try:
        return hashlib.sha1(path.read_bytes()).hexdigest()[:16]
    except Exception:
        return None


def _git_rev(root: Path) -> Optional[str]:
    try:
        out = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=5, check=False,
        )
        return out.stdout.strip() or None
    except Exception:
        return None


def _last_calendar_date(root: Path) -> Optional[str]:
    path = root / "qlib_data" / "calendars" / "day.txt"
    try:
        lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        return lines[-1] if lines else None
    except Exception:
        return None


def collect_runtime_manifest(data_cutoff: Optional[str] = None) -> dict:
    """收集低开销的可复现清单，失败项用 None 表示不阻断主流程。"""
    root = Path(__file__).resolve().parents[2]
    try:
        from qlworks.mining.lite_eval import SAMPLE_ALGO_VERSION
    except Exception:
        SAMPLE_ALGO_VERSION = None
    try:
        from qlworks.mining.grammar import GRAMMAR_VERSION, search_space_version
        SEARCH_SPACE_VERSION = search_space_version()
    except Exception:
        GRAMMAR_VERSION = None
        SEARCH_SPACE_VERSION = None
    try:
        from qlworks.pipeline_config import COST_MODEL_VERSION, ELIGIBILITY_VERSION
    except Exception:
        COST_MODEL_VERSION = None
        ELIGIBILITY_VERSION = None
    try:
        from qlworks.config import QLIB_DATA_DIR
        from qlworks.evaluation.factor_stats import qlib_source_signature
        from qlworks.pipeline_config import INSTRUMENTS

        qlib_source_sig = qlib_source_signature(Path(QLIB_DATA_DIR), INSTRUMENTS)
    except Exception:
        qlib_source_sig = None
    manifest = {
        "git_rev": _git_rev(root),
        "python": platform.python_version(),
        "sample_algo_version": SAMPLE_ALGO_VERSION,
        "grammar_version": GRAMMAR_VERSION,
        "cost_model_version": COST_MODEL_VERSION,
        "eligibility_version": ELIGIBILITY_VERSION,
        "qlib_source_sig": qlib_source_sig,
        "field_registry_sha1": _sha1_file(root / "factor_data" / "field_registry.yaml"),
        "qlib_calendar_last_date": _last_calendar_date(root),
        "data_cutoff": str(data_cutoff)[:10] if data_cutoff else None,
        "catalog_schema_version": CATALOG_SCHEMA_VERSION,
        "search_space_version": SEARCH_SPACE_VERSION,
    }
    snapshot_seed = "|".join([
        str(manifest.get("git_rev") or ""),
        str(manifest.get("sample_algo_version") or ""),
        str(manifest.get("field_registry_sha1") or ""),
        str(manifest.get("qlib_calendar_last_date") or ""),
        str(manifest.get("data_cutoff") or ""),
    ])
    manifest["data_snapshot_id"] = hashlib.sha1(
        snapshot_seed.encode("utf-8")
    ).hexdigest()[:16]
    return manifest
