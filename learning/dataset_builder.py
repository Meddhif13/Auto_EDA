"""Behavior Cloning Dataset Builder

Generates a per-column training dataset for behavior cloning from:
  * Pipeline logs in `logs/` (rule / hybrid runs)
  * Expert session action sequences in `corpora/expert/sessions/*.actions.json`
  * Optional dataset manifest for global metadata (rows / cols) fallback to log metadata otherwise.

Output: `learning/data/columns.parquet`
Also emits a metrics JSON summarizing class distribution & coverage.

Usage:
  python learning/dataset_builder.py \
      --logs-dir logs \
      --expert-sessions corpora/expert/sessions \
      --out-dir learning/data

Design Notes:
  - Deterministic ordering: rows sorted by (dataset_id, column_name_hash, action_step_idx).
  - One row per decisive action application on a column (avoid duplicates for pseudo-actions).
  - If multiple decisive actions hit same column sequentially (e.g., impute then scale) we create multiple rows capturing state *before* each action.
  - Missing numeric stats imputed (NaN -> 0) for skew/kurtosis.
  - Column name hash: first 8 hex digest of sha256 -> int base16.
"""
from __future__ import annotations

import argparse, json, hashlib, math, re
from pathlib import Path
from typing import Dict, List, Any, Tuple, TYPE_CHECKING
import pandas as pd
if TYPE_CHECKING:  # typing-only; avoid runtime import errors when running as a script
    from metadata.metadata_extractor import MetadataExtractor  # pragma: no cover

SCHEMA_PATH = Path("learning/feature_schema.json")
DECISIVE_PREFIXES = (
    "drop_column", "drop_idlike", "impute_missing", "impute_mode", "add_indicator",
    "remove_outliers", "scale_standard", "scale_robust", "encode_one_hot",
    "log_transform", "yeo_johnson_transform"
)


def load_schema() -> dict:
    return json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))


def hash_column_name(name: str) -> int:
    h = hashlib.sha256(name.encode("utf-8")).hexdigest()[:8]
    return int(h, 16)


def canonical_label(action: str) -> str | None:
    # Action may include column (e.g., encode_one_hot::Sex) or be dict-based from logs.
    base = action.split("::", 1)[0]
    if base in DECISIVE_PREFIXES:
        return base
    return None


def extract_from_expert_sessions(sessions_dir: Path) -> List[dict]:
    rows = []
    for f in sorted(sessions_dir.glob("*.actions.json")):
        try:
            data = json.loads(f.read_text(encoding="utf-8"))
        except Exception:
            continue
        ds_id = data.get("dataset_id") or f.stem.split("_v", 1)[0]
        actions = data.get("actions", [])
        for idx, act in enumerate(actions):
            # Actions may be strings like 'drop_column::PassengerId' or dicts {action:..., column:...}
            if isinstance(act, dict):
                act_str = act.get("action")
                col = act.get("column")
            else:
                act_str = act
                col = act.split("::", 1)[1] if isinstance(act, str) and "::" in act else None
            if not isinstance(act_str, str):
                continue
            label = canonical_label(act_str)
            if not label:
                continue
            # col already extracted above
            # Expert sessions lack per-action pre-metadata; mark stats as None (imputed later) -> rely on logs for rich features
            rows.append({
                "dataset_id": ds_id,
                "column": col,
                "column_name_hash": hash_column_name(col or "__GLOBAL__"),
                "semantic_type": None,
                "dtype": None,
                "missing_frac": None,
                "n_unique": None,
                "is_constant": None,
                "skew": None,
                "kurtosis": None,
                "pct_numeric_values": None,
                "length_mean": None,
                "global_n_rows": None,
                "global_n_cols": None,
                "action_label": label,
                "source": "expert_session",
                "action_step_idx": idx,
            })
    return rows


def extract_from_logs(logs_dir: Path) -> List[dict]:
    rows: List[dict] = []
    for f in sorted(logs_dir.glob("*.json")):
        if f.name.endswith("threshold_history.json"):
            continue
        try:
            data = json.loads(f.read_text(encoding="utf-8"))
        except Exception:
            continue
        steps = data.get("steps") or []
        # Derive dataset_id heuristically (prefix before first underscore if present in session_id)
        session_id = data.get("session_id", f.stem)
        dataset_id = session_id.split("_", 1)[0].lower()
        for s in steps:
            act_obj = s.get("action")
            if not act_obj or not isinstance(act_obj, dict):
                continue
            act_name = act_obj.get("action")
            if not isinstance(act_name, str):
                continue
            col = act_obj.get("column")
            label = canonical_label(act_name)
            if not label:
                continue
            meta_before = s.get("metadata_before", {})
            cols_meta = meta_before.get("columns", {})
            cstats = cols_meta.get(col, {}) if col else {}
            n_rows = meta_before.get("num_rows")
            n_cols = meta_before.get("num_columns")
            # Feature extraction
            dtype = cstats.get("dtype")
            sem = cstats.get("semantic_type") or infer_semantic(dtype, cstats)
            missing_frac = safe_float(cstats.get("missing_pct"))
            n_unique = safe_int(cstats.get("n_unique"))
            is_const = 1 if (n_unique == 1 and n_unique is not None) else 0
            skew = safe_float(cstats.get("skew"))
            kurt = safe_float(cstats.get("kurtosis"))
            mean = safe_float(cstats.get("mean"))
            median = safe_float(cstats.get("median"))
            std = safe_float(cstats.get("std")) or safe_float(cstats.get("stddev"))
            q1 = safe_float(cstats.get("q1"))
            q3 = safe_float(cstats.get("q3"))
            vmin = safe_float(cstats.get("min"))
            vmax = safe_float(cstats.get("max"))
            iqr = (q3 - q1) if (q3 is not None and q1 is not None) else None
            pct_zeros = safe_float(cstats.get("pct_zeros"))
            entropy = safe_float(cstats.get("entropy"))
            # Mixed type heuristic placeholders (could be enhanced later)
            pct_num = 1.0 if sem in ("float", "int", "numeric") else 0.0
            length_mean = safe_float(cstats.get("length_mean")) or 0.0
            # Compute max correlation for this column if matrix present
            def _max_corr(meta_before: dict, col_name: str) -> float:
                try:
                    matrix = meta_before.get("correlation_matrix") or {}
                    col_map = matrix.get(col_name) or {}
                    m = 0.0
                    for k, v in col_map.items():
                        if k == col_name:
                            continue
                        if v is None:
                            continue
                        m = max(m, abs(float(v)))
                    return float(m)
                except Exception:
                    return 0.0

            rows.append({
                "dataset_id": dataset_id,
                "column": col,
                "column_name_hash": hash_column_name(col or "__GLOBAL__"),
                "semantic_type": sem,
                "dtype": dtype,
                "missing_frac": missing_frac,
                "n_unique": n_unique,
                "is_constant": is_const,
                "skew": 0.0 if skew is None or math.isnan(skew) else skew,
                "kurtosis": 0.0 if kurt is None or math.isnan(kurt) else kurt,
                "max_corr": _max_corr(meta_before, col) if col else 0.0,
                "mean": mean if mean is not None else 0.0,
                "median": median if median is not None else 0.0,
                "std": std if std is not None else 0.0,
                "iqr": iqr if iqr is not None else 0.0,
                "min": vmin if vmin is not None else 0.0,
                "max": vmax if vmax is not None else 0.0,
                "pct_zeros": pct_zeros if pct_zeros is not None else 0.0,
                "entropy": entropy if entropy is not None else 0.0,
                "pct_numeric_values": pct_num,
                "length_mean": length_mean,
                "global_n_rows": safe_int(n_rows),
                "global_n_cols": safe_int(n_cols),
                # Derived placeholders (computed in main):
                "missing_rank": None,
                "uniqueness_ratio": None,
                "log_n_unique": None,
                # Name heuristics (computed in main for consistency)
                "is_id": None,
                "is_date": None,
                "is_timestamp": None,
                "is_code": None,
                "is_flag": None,
                "is_age": None,
                "is_numeric_string": None,
                "is_boolean_flag": None,
                "action_label": label,
                "source": "log",
                "action_step_idx": safe_int(s.get("step")),
            })
    return rows


def safe_float(v) -> float | None:
    try:
        if v is None:
            return None
        return float(v)
    except Exception:
        return None


def safe_int(v) -> int | None:
    try:
        if v is None:
            return None
        return int(v)
    except Exception:
        return None


def infer_semantic(dtype: str | None, cstats: dict) -> str | None:
    if not dtype:
        return None
    d = dtype.lower()
    if any(k in d for k in ["float", "int", "double"]):
        return "numeric"
    if "bool" in d:
        return "bool"
    if any(k in d for k in ["date", "time"]):
        return "date"
    return "categorical"


def compute_metrics(df: pd.DataFrame) -> dict:
    total = len(df)
    class_counts = df["action_label"].value_counts().to_dict()
    max_c = max(class_counts.values()) if class_counts else 0
    non_tiny = [v for v in class_counts.values() if v >= 5]
    min_non_tiny = min(non_tiny) if non_tiny else 0
    imbalance_ratio = (max_c / min_non_tiny) if (max_c and min_non_tiny) else None
    metrics = {
        "total_rows": total,
        "class_counts": class_counts,
        "num_classes": len(class_counts),
        "imbalance_ratio_non_tiny": imbalance_ratio,
        "needs_reweighting": bool(imbalance_ratio and imbalance_ratio > 25),
    }
    labeled_columns = df["column"].nunique()
    metrics["unique_columns"] = int(labeled_columns)
    return metrics


def main():
    ap = argparse.ArgumentParser(description="Build behavior cloning dataset")
    ap.add_argument("--logs-dir", default="logs")
    ap.add_argument("--expert-sessions", default="corpora/expert/sessions")
    ap.add_argument("--out-dir", default="learning/data")
    ap.add_argument("--metrics-out", default=None, help="Optional metrics JSON path")
    args = ap.parse_args()

    schema = load_schema()  # presently unused aside from existence validation
    logs_dir = Path(args.logs_dir)
    sess_dir = Path(args.expert_sessions)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    log_rows = extract_from_logs(logs_dir)
    expert_rows = extract_from_expert_sessions(sess_dir)
    rows = log_rows + expert_rows
    if not rows:
        print(json.dumps({"status": "empty"}))
        return 0
    df = pd.DataFrame(rows)
    # Fill missing numeric with 0 where appropriate
    for col in [
        "missing_frac", "n_unique", "is_constant", "skew", "kurtosis", "pct_numeric_values",
        "length_mean", "global_n_rows", "global_n_cols", "max_corr", "mean", "median", "std",
        "iqr", "min", "max", "pct_zeros", "entropy"
    ]:
        if col in df.columns:
            df[col] = df[col].fillna(0)
    # Semantic / dtype fill
    for col in ["semantic_type", "dtype"]:
        if col in df.columns:
            df[col] = df[col].fillna("unknown")
    # Derived fields
    if "missing_frac" in df.columns:
        # Rank per dataset_id: higher missing -> rank 1
        try:
            df["missing_rank"] = df.groupby("dataset_id")["missing_frac"].rank(method="dense", ascending=False)
        except Exception:
            df["missing_rank"] = 0.0
    else:
        df["missing_rank"] = 0.0
    if set(["n_unique", "global_n_rows"]).issubset(df.columns):
        # Robust division handling zeros and non-numeric values without NA casting issues
        num = pd.to_numeric(df["n_unique"], errors="coerce")
        denom = pd.to_numeric(df["global_n_rows"], errors="coerce").replace(0, float("nan"))
        df["uniqueness_ratio"] = (num / denom).fillna(0.0)
    else:
        df["uniqueness_ratio"] = 0.0
    if "n_unique" in df.columns:
        df["log_n_unique"] = (df["n_unique"].astype(float) + 1.0).map(lambda v: math.log10(v) if v > 0 else 0.0)
    else:
        df["log_n_unique"] = 0.0
    # Name heuristic flags from column names
    def name_flags(name: str | None) -> dict:
        s = (name or "").lower()
        return {
            "is_id": bool(re.search(r"(^|[_\-]|\s)(id|identifier|uuid)($|[_\-]|\s)", s)),
            "is_date": ("date" in s) or ("dob" in s),
            "is_timestamp": ("timestamp" in s) or ("time" in s and "zone" not in s),
            "is_code": any(k in s for k in ["code", "zipcode", "zip", "postal", "hs_code"]),
            "is_flag": any(k in s for k in ["flag", "is_", "has_", "bool_", "indicator"]),
            "is_age": "age" in s,
            "is_numeric_string": any(k in s for k in ["num", "number", "count"]),
            "is_boolean_flag": any(k in s for k in ["is_", "has_"]) or ("flag" in s),
        }
    if "column" in df.columns:
        list_flags = [name_flags(str(c)) for c in df["column"].tolist()]
    else:
        list_flags = [{} for _ in range(len(df))]
    nf_df = pd.DataFrame(list_flags).fillna(False)
    for c in ["is_id", "is_date", "is_timestamp", "is_code", "is_flag", "is_age", "is_numeric_string", "is_boolean_flag"]:
        vals = nf_df[c] if c in nf_df.columns else False
        df[c] = pd.Series(vals, index=df.index).astype(int)
    # Deterministic ordering
    df.sort_values(by=["dataset_id", "column_name_hash", "action_step_idx"], inplace=True)
    out_file = out_dir / "columns.parquet"
    df.to_parquet(out_file, index=False)
    metrics = compute_metrics(df)
    metrics["output"] = str(out_file)
    if args.metrics_out:
        Path(args.metrics_out).write_text(json.dumps(metrics, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps({"status": "ok", "rows": metrics["total_rows"], "classes": metrics["num_classes"], "needs_reweighting": metrics["needs_reweighting"]}))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
