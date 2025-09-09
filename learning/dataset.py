"""Utilities for building a behaviour cloning dataset from EDA logs.

This module parses the JSON logs produced by :mod:`logs.logger` and
converts each decision step into a flat feature vector.  The resulting
examples can then be used to train a supervised learning model that
mimics the rule-based planner.

The main entry point is :func:`build_dataset` which accepts one or more
log paths and returns a :class:`pandas.DataFrame` containing numeric
features and a ``label`` column of the form ``"action::column"``.
A small command line interface is also provided to regenerate the
processed dataset.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence, Dict, Any, List

import pandas as pd
import yaml

try:
    from .features import build_feature_rows, export_feature_schema  # Milestone 4.5 extension
    _HAS_FEATURE_LAYER = True
except Exception:  # pragma: no cover - fallback if missing
    _HAS_FEATURE_LAYER = False


def max_correlation(metadata: Dict[str, Any], column: str) -> float:
    """Return the maximum absolute correlation for ``column``.

    Parameters
    ----------
    metadata:
        The full ``metadata_before`` dictionary for the current step.
    column:
        Name of the column whose correlations are inspected.
    """

    matrix = metadata.get("correlation_matrix", {})
    col_corrs = matrix.get(column, {})
    max_corr = 0.0
    for other, val in col_corrs.items():
        if other == column:
            continue
        try:
            if val is not None:
                max_corr = max(max_corr, abs(float(val)))
        except (TypeError, ValueError):
            continue
    return max_corr


def _step_to_row(step: Dict[str, Any], cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Flatten a log ``step`` into a feature dictionary."""

    col = step["action"]["column"]
    action = step["action"]["action"]
    if action == "add_indicator":
        source = step["action"].get("params", {}).get("source", col.replace("_missing", ""))
        col_meta = step["metadata_before"]["columns"].get(source, {})
    else:
        col_meta = step["metadata_before"]["columns"][col]

    kurt = col_meta.get("kurtosis", 0.0)
    mn = col_meta.get("min")
    q1 = col_meta.get("q1")
    q3 = col_meta.get("q3")
    mx = col_meta.get("max")

    row: Dict[str, Any] = {
        "column": col,
        "dtype": col_meta.get("dtype"),
        "missing_pct": col_meta.get("missing_pct", 0.0),
        "n_unique": col_meta.get("n_unique", 0),
        "skew": col_meta.get("skew", 0.0),
        "max_corr": max_correlation(step["metadata_before"], col),
    }

    # Derived flags based on rule thresholds
    row["missing_gt_thresh"] = row["missing_pct"] > cfg.get("missing_threshold", 0)
    row["unique_eq1"] = row["n_unique"] == 1
    row["skew_gt_thresh"] = abs(row["skew"]) > cfg.get("skew_threshold", 0)
    # R15 uniqueness flag
    num_rows = step["metadata_before"].get("num_rows", 0)
    dtype = row["dtype"] or ""
    name = col.lower()
    if dtype.startswith("int") or dtype.startswith("object"):
        non_null = (1 - row["missing_pct"]) * num_rows if num_rows else 0
        ratio = row["n_unique"] / non_null if non_null else 0
        uniq_th = cfg.get("R15", {}).get("uniqueness_threshold", 0.95)
        row["unique_ratio_ge_thresh"] = float(
            non_null >= 20
            and ratio >= uniq_th
            and any(k in name for k in ("id", "identifier", "number", "ticket", "no"))
        )
    else:
        row["unique_ratio_ge_thresh"] = 0.0

    # Flags mirroring conditions for new rules
    kurt_th = cfg.get("kurtosis_threshold", 0)
    row["kurt_gt_thresh"] = float(kurt > kurt_th)
    rob_th = cfg.get("robust_scale_outlier_threshold", 0)
    if q1 is not None and q3 is not None and mn is not None and mx is not None:
        iqr = q3 - q1
        low = q1 - rob_th * iqr
        high = q3 + rob_th * iqr
        row["outliers_gt_robust"] = float((mn < low) or (mx > high))
    else:
        row["outliers_gt_robust"] = 0.0
    row["min_ge0"] = float((mn or 0) >= 0)

    row["label"] = f"{action}::{col}"
    return row


def build_dataset(log_paths: Sequence[str], export_schema_path: str | None = None) -> pd.DataFrame:
    """Parse ``log_paths`` and return a processed dataset.

    Parameters
    ----------
    log_paths:
        Sequence of paths to JSON log files.
    """

    with open("config/eda_rules.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    rows: List[Dict[str, Any]] = []
    expert_weight_decay = 0.0  # stub (Milestone 4.5 weight schedule); 0.0 => constant weight
    base_expert_weight = 1.5  # multiplier for expert sessions vs others (example default)
    step_counter = 0

    for path in log_paths:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if _HAS_FEATURE_LAYER and 'build_feature_rows' in globals():
            for r in build_feature_rows(data):  # type: ignore[name-defined]
                # Recompute legacy engineered flags for backwards compatibility
                # (mirrors logic in _step_to_row for tests expecting them)
                if 'missing_threshold' in cfg:
                    r["missing_gt_thresh"] = r.get("missing_pct", 0) > cfg.get("missing_threshold", 0)
                if 'skew_threshold' in cfg:
                    r["skew_gt_thresh"] = abs(r.get("skew", 0)) > cfg.get("skew_threshold", 0)
                # uniqueness ratio flag (R15 style)
                num_rows = 10 ** r.get("num_rows_log10", 0)
                n_unique = r.get("n_unique", 0) or 0
                missing_pct = r.get("missing_pct", 0) or 0
                non_null = (1 - missing_pct) * num_rows if num_rows else 0
                if non_null:
                    ratio = n_unique / non_null
                else:
                    ratio = 0
                uniq_th = cfg.get("R15", {}).get("uniqueness_threshold", 0.95)
                name = str(r.get("column", "")).lower()
                dtype = str(r.get("dtype", ""))
                r["unique_ratio_ge_thresh"] = float(
                    non_null >= 20 and ratio >= uniq_th and any(k in name for k in ("id", "identifier", "number", "ticket", "no")) and (dtype.startswith("int") or dtype.startswith("object"))
                )
                # Assign sample_weight (expert vs other) with optional decay (no-op if decay=0)
                src = r.get("source", "")
                if src == "expert":
                    # simple decay schedule: weight = base * exp(-decay * step_index)
                    if expert_weight_decay > 0:
                        import math
                        r["sample_weight"] = base_expert_weight * math.exp(-expert_weight_decay * step_counter)
                    else:
                        r["sample_weight"] = base_expert_weight
                else:
                    r["sample_weight"] = 1.0
                step_counter += 1
                rows.append(r)
        else:
            for step in data.get("steps", []):
                rows.append(_step_to_row(step, cfg))

    df = pd.DataFrame(rows)
    if _HAS_FEATURE_LAYER:
        # Drop raw non-numeric categorical strings by one-hot similar to legacy to keep model training working
        cat_cols = [c for c in ["action", "column", "dtype"] if c in df.columns]
        if cat_cols:
            df = pd.get_dummies(df, columns=cat_cols, drop_first=False)
    else:
        df = pd.get_dummies(df, columns=["column", "dtype"], drop_first=False)

    if export_schema_path and not df.empty and _HAS_FEATURE_LAYER and 'export_feature_schema' in globals():
        export_feature_schema(df.drop(columns=["label"], errors="ignore"), export_schema_path)  # type: ignore[name-defined]
    return df


def save_splits(df: pd.DataFrame, output_dir: str) -> None:
    """Split ``df`` into train/val/test and save as CSV files."""

    from sklearn.model_selection import train_test_split

    Path(output_dir).mkdir(parents=True, exist_ok=True)

    train, temp = train_test_split(df, test_size=0.3, random_state=0, stratify=df["label"])
    val, test = train_test_split(temp, test_size=0.5, random_state=0, stratify=temp["label"])

    train.to_csv(Path(output_dir) / "train.csv", index=False)
    val.to_csv(Path(output_dir) / "val.csv", index=False)
    test.to_csv(Path(output_dir) / "test.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build behaviour-cloning dataset from logs")
    parser.add_argument("--logs", nargs="+", required=True, help="Paths to log JSON files")
    parser.add_argument("--output", required=True, help="Directory to store processed dataset")
    parser.add_argument("--feature-schema", required=False, help="Optional path to write feature schema JSON (Milestone 4.5)")
    args = parser.parse_args()

    df = build_dataset(args.logs, export_schema_path=args.feature_schema)
    save_splits(df, args.output)


if __name__ == "__main__":
    main()
