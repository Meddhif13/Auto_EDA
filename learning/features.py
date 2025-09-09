"""Feature extraction layer for behaviour cloning (Milestone 4.5).

This module adds a *backwards-compatible* feature builder that can
optionally consume an expert corpus manifest and a lightweight dataset
manifest. If those artifacts are absent, it gracefully falls back to the
existing per-log statistics.

Design goals:
- Minimal disruption to current training pipeline.
- Central location for feature schema (exported deterministically).
- Future extension points: rich dataset meta, correlation clusters, RL state alignment.
"""
from __future__ import annotations

from pathlib import Path
import json
from typing import Dict, Any, List, Optional
import hashlib
import pandas as pd

# Core column-level numeric features we always try to extract
_BASE_NUMERIC_FIELDS = [
    "missing_pct",
    "n_unique",
    "skew",
    "max_corr",
]

_GLOBAL_FIELDS = [
    "num_rows_log10",
    "num_cols",
]


def _safe(val, default=0.0):
    return val if val is not None else default


def build_feature_rows(log_json: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Convert a single log JSON object into feature rows.

    Each action step becomes one training row. Backwards compatible with the
    existing dataset builder: we produce a superset of its columns.
    """
    rows: List[Dict[str, Any]] = []
    steps = log_json.get("steps", [])
    for step in steps:
        action_block = step.get("action", {})
        action = action_block.get("action")
        col = action_block.get("column")
        if not action or not col:
            continue
        meta_before = step.get("metadata_before", {})
        cols_meta = meta_before.get("columns", {})
        col_meta = cols_meta.get(col, {})
        num_rows = _safe(meta_before.get("num_rows"), 0)
        num_cols = _safe(meta_before.get("num_columns"), 0)

        # Core per-column stats
        row: Dict[str, Any] = {
            "action": action,
            "column": col,
            "missing_pct": _safe(col_meta.get("missing_pct"), 0.0),
            "n_unique": _safe(col_meta.get("n_unique"), 0),
            "skew": _safe(col_meta.get("skew"), 0.0),
            "dtype": col_meta.get("dtype"),
            "max_corr": _max_corr(meta_before, col),
            "num_rows_log10": (0 if num_rows <= 0 else __import__("math").log10(num_rows)),
            "num_cols": num_cols,
        }
        # Simple derived flags
        row["has_missing"] = float(row["missing_pct"] > 0)
        row["high_missing"] = float(row["missing_pct"] > 0.3)
        row["unique_eq1"] = float(row["n_unique"] == 1)
        # Label format kept consistent with legacy builder
        row["label"] = f"{action}::{col}"
        rows.append(row)
    return rows


def _max_corr(meta_before: Dict[str, Any], column: str) -> float:
    matrix = meta_before.get("correlation_matrix", {})
    col_corrs = matrix.get(column, {})
    m = 0.0
    for k, v in col_corrs.items():
        if k == column:
            continue
        try:
            if v is not None:
                m = max(m, abs(float(v)))
        except (TypeError, ValueError):
            continue
    return m


def export_feature_schema(df: pd.DataFrame, path: str) -> str:
    """Export sorted feature names & return SHA256 hash."""
    features = sorted(c for c in df.columns if c not in {"label"})
    payload = {"version": 1, "features": features}
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    h = hashlib.sha256(text.encode("utf-8")).hexdigest()
    payload["sha256"] = h
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, sort_keys=True, separators=(",", ":"))
    return h
