"""Generate expert trajectories (JSONL) from real ground-truth YAMLs and CSVs.

Each line in the output JSONL is a step with:
- dataset_id, step, column, action (base action), and state (feature dict)

Feature set aligns with the v2 BC schema where practical using only pandas:
  missing_frac, n_unique, is_constant, skew, kurtosis,
  mean, median, std, iqr, min, max, pct_zeros, entropy,
  pct_numeric_values, length_mean,
  global_n_rows, global_n_cols,
  missing_rank, uniqueness_ratio, log_n_unique,
  name-flag features: is_id, is_date, is_timestamp, is_code, is_flag, is_age, is_numeric_string, is_boolean_flag,
  semantic_type, dtype, source

Notes:
- Correlations are skipped for speed; max_corr is set to 0.0.
- Columns and actions are ordered per YAML expected_actions for determinism.
"""
from __future__ import annotations

import argparse, json, math, re
from pathlib import Path
from typing import Dict, Any, List, Tuple

import pandas as pd
import yaml

DECISIVE_PREFIXES = (
    "drop_column", "drop_idlike", "impute_missing", "impute_mode", "add_indicator",
    "remove_outliers", "scale_standard", "scale_robust", "encode_one_hot",
    "log_transform", "yeo_johnson_transform",
)


def _name_flags(name: str | None) -> Dict[str, int]:
    s = (name or "").lower()
    return {
        "is_id": 1 if re.search(r"(^|[_\-]|\s)(id|identifier|uuid)($|[_\-]|\s)", s) else 0,
        "is_date": 1 if ("date" in s or "dob" in s) else 0,
        "is_timestamp": 1 if ("timestamp" in s or ("time" in s and "zone" not in s)) else 0,
        "is_code": 1 if any(k in s for k in ["code", "zipcode", "zip", "postal", "hs_code"]) else 0,
        "is_flag": 1 if any(k in s for k in ["flag", "is_", "has_", "bool_", "indicator"]) else 0,
        "is_age": 1 if ("age" in s) else 0,
        "is_numeric_string": 1 if any(k in s for k in ["num", "number", "count"]) else 0,
        "is_boolean_flag": 1 if ("is_" in s or "has_" in s or "flag" in s) else 0,
    }


def _entropy(series: pd.Series) -> float:
    try:
        vc = series.value_counts(dropna=True)
        total = int(vc.sum())
        if total == 0:
            return 0.0
        p = (vc / total).astype(float)
        return float(- (p * (p + 1e-12).map(lambda v: math.log(v + 1e-12))).sum())
    except Exception:
        return 0.0


def _semantic_from_dtype(dtype: str) -> str:
    d = str(dtype).lower()
    if any(k in d for k in ("int", "float", "double", "decimal")):
        return "numeric"
    if "bool" in d:
        return "bool"
    if any(k in d for k in ("date", "time")):
        return "date"
    return "categorical"


def _col_features(df: pd.DataFrame, col: str, global_n_rows: int, global_n_cols: int) -> Dict[str, Any]:
    s = df[col]
    dtype = str(s.dtype)
    semantic_type = _semantic_from_dtype(dtype)
    # numeric mask
    is_num = pd.api.types.is_numeric_dtype(s)
    # stats
    missing_frac = float(s.isna().mean())
    try:
        n_unique = int(s.nunique(dropna=True))
    except Exception:
        n_unique = 0
    is_constant = 1 if n_unique == 1 else 0
    # numeric-only stats
    if is_num:
        skew = float(s.astype(float).skew(skipna=True)) if len(s) else 0.0
        kurt = float(s.astype(float).kurt(skipna=True)) if len(s) else 0.0
        mean = float(s.astype(float).mean(skipna=True))
        median = float(s.astype(float).median(skipna=True))
        std = float(s.astype(float).std(skipna=True)) if s.count() > 1 else 0.0
        q1 = float(s.astype(float).quantile(0.25))
        q3 = float(s.astype(float).quantile(0.75))
        iqr = float(q3 - q1)
        try:
            vmin = float(pd.to_numeric(s, errors="coerce").min())
            vmax = float(pd.to_numeric(s, errors="coerce").max())
        except Exception:
            vmin = 0.0
            vmax = 0.0
        pct_zeros = float((pd.to_numeric(s, errors="coerce") == 0).mean())
        ent = 0.0
    else:
        skew = 0.0
        kurt = 0.0
        mean = 0.0
        median = 0.0
        std = 0.0
        iqr = 0.0
        vmin = 0.0
        vmax = 0.0
        pct_zeros = 0.0
        ent = _entropy(s.astype(str))
    pct_numeric_values = 1.0 if is_num else 0.0
    try:
        length_mean = float(s.astype(str).str.len().mean())
    except Exception:
        length_mean = 0.0
    feat = {
        "missing_frac": missing_frac,
        "n_unique": n_unique,
        "is_constant": is_constant,
        "skew": skew,
        "kurtosis": kurt,
        "max_corr": 0.0,
        "mean": mean,
        "median": median,
        "std": std,
        "iqr": iqr,
        "min": vmin,
        "max": vmax,
        "pct_zeros": pct_zeros,
        "entropy": ent,
        "pct_numeric_values": pct_numeric_values,
        "length_mean": length_mean,
        "global_n_rows": int(global_n_rows),
        "global_n_cols": int(global_n_cols),
        "dtype": dtype,
        "semantic_type": semantic_type,
        "source": "trajectory",
    }
    # name flags
    feat.update(_name_flags(col))
    return feat


def _parse_expected_actions(yaml_path: Path) -> List[Tuple[str, str]]:
    y = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
    items = []
    for entry in y.get("expected_actions", []) or []:
        if not isinstance(entry, str):
            continue
        if "::" not in entry:
            continue
        action, column = entry.split("::", 1)
        if action in DECISIVE_PREFIXES:
            items.append((action, column))
    return items


def generate_for_dataset(csv_path: Path, yaml_path: Path) -> List[Dict[str, Any]]:
    dataset_id = csv_path.stem
    # Robust CSV read: try utf-8, then fallback to latin-1
    try:
        df = pd.read_csv(csv_path)
    except UnicodeDecodeError:
        df = pd.read_csv(csv_path, encoding="latin-1")
    global_n_rows, global_n_cols = df.shape
    actions = _parse_expected_actions(yaml_path)
    # Pre-compute per-column base stats
    col_feats: Dict[str, Dict[str, Any]] = {
        c: _col_features(df, c, global_n_rows, global_n_cols) for c in df.columns
    }
    # Derived ranks and uniqueness metrics
    if len(df.columns):
        miss_series = pd.Series({c: col_feats[c]["missing_frac"] for c in df.columns})
        missing_ranks = miss_series.rank(method="dense", ascending=False).to_dict()
        for c in df.columns:
            col_feats[c]["missing_rank"] = float(missing_ranks.get(c, 0.0))
            nuniq = float(col_feats[c]["n_unique"] or 0.0)
            col_feats[c]["uniqueness_ratio"] = (nuniq / float(global_n_rows)) if global_n_rows else 0.0
            col_feats[c]["log_n_unique"] = math.log10(nuniq + 1.0) if nuniq > 0 else 0.0
    steps: List[Dict[str, Any]] = []
    # Determine order by YAML; fallback to original column order for any extras
    ordered_cols = [col for _, col in actions]
    seen = set(ordered_cols)
    ordered_cols += [c for c in df.columns if c not in seen]
    action_iter = iter(actions)
    action_lookup = {(a, c): i for i, (a, c) in enumerate(actions)}
    # Build steps
    step_idx = 0
    for (act, col) in actions:
        state = dict(col_feats.get(col, {}))
        if not state:
            # unseen column in CSV (mismatch); synthesize empty state
            state = {
                "missing_frac": 0.0, "n_unique": 0, "is_constant": 0, "skew": 0.0, "kurtosis": 0.0,
                "max_corr": 0.0, "mean": 0.0, "median": 0.0, "std": 0.0, "iqr": 0.0, "min": 0.0, "max": 0.0,
                "pct_zeros": 0.0, "entropy": 0.0, "pct_numeric_values": 0.0, "length_mean": 0.0,
                "global_n_rows": int(global_n_rows), "global_n_cols": int(global_n_cols),
                "missing_rank": 0.0, "uniqueness_ratio": 0.0, "log_n_unique": 0.0,
                "dtype": "unknown", "semantic_type": "unknown", "source": "trajectory",
                **_name_flags(col),
            }
        steps.append({
            "dataset_id": dataset_id,
            "step": step_idx,
            "column": col,
            "action": act,
            "state": state,
        })
        step_idx += 1
    return steps


def main():  # pragma: no cover
    ap = argparse.ArgumentParser(description="Generate expert trajectories from real YAMLs")
    ap.add_argument("--real-data-dir", default="stress_data/real")
    ap.add_argument("--truth-dir", default="ground_truth_templates/real")
    ap.add_argument("--out-dir", default="learning/data/trajectories")
    ap.add_argument("--augment", action="store_true", help="Generate simple synthetic trajectory variants (stub)")
    args = ap.parse_args()

    real_dir = Path(args.real_data_dir)
    truth_dir = Path(args.truth_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Optional stem mapping used elsewhere
    name_map = {
        "creditcard": "creditcardfraud",
        "house_Prices": "house_prices",
        "household_power_consumption": "electric_power_consumption",
    }

    summary = {}
    for csv in sorted(real_dir.glob("*.csv")):
        stem = csv.stem
        truth_stem = name_map.get(stem, stem)
        yaml_path = truth_dir / f"{truth_stem}.yaml"
        if not yaml_path.exists():
            summary[stem] = {"error": f"Missing YAML: {yaml_path.name}"}
            continue
        try:
            steps = generate_for_dataset(csv, yaml_path)
        except Exception as e:  # pragma: no cover
            summary[stem] = {"error": str(e)}
            continue
        out_path = out_dir / f"real_{truth_stem}.jsonl"
        with out_path.open("w", encoding="utf-8") as f:
            for rec in steps:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        summary[stem] = {"steps": len(steps), "output": str(out_path)}
        # Simple augmentation stub: reversed order variant (if requested)
        if args.augment and steps:
            aug_path = out_dir / f"real_{truth_stem}.rev.jsonl"
            with aug_path.open("w", encoding="utf-8") as f:
                for rec in reversed(steps):
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            summary[stem]["augment"] = {"reversed": str(aug_path)}

    print(json.dumps({"status": "ok", "generated": summary}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
