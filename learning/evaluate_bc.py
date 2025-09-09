"""Behavior Cloning Evaluation

Evaluates a trained BC model on:
- Held-out self split from the parquet dataset (accuracy, macro-F1).
- Each real dataset using the hybrid evaluator in advisory mode to compute
    override precision, override rate, and net improvement (filtered and raw).

Writes consolidated JSON under the model directory: ``eval_summary.json``.
"""
from __future__ import annotations

import argparse, json
from pathlib import Path
import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

# Reuse hybrid evaluator for advisory metrics on datasets
try:
    from research.evaluate_hybrid import evaluate as eval_hybrid  # type: ignore
except Exception:
    import sys as _sys
    from pathlib import Path as _P
    _ROOT = _P(__file__).resolve().parents[1]
    if str(_ROOT) not in _sys.path:
        _sys.path.insert(0, str(_ROOT))
    from research.evaluate_hybrid import evaluate as eval_hybrid  # type: ignore

NUMERIC_FEATURES = [
    "missing_frac",
    "n_unique",
    "is_constant",
    "skew",
    "kurtosis",
    "max_corr",
    "mean",
    "median",
    "std",
    "iqr",
    "min",
    "max",
    "pct_zeros",
    "entropy",
    "pct_numeric_values",
    "length_mean",
    "global_n_rows",
    "global_n_cols",
    "missing_rank",
    "uniqueness_ratio",
    "log_n_unique",
]
CAT_FEATURES = [
    "semantic_type",
    "dtype",
    "source",
    "is_id", "is_date", "is_timestamp", "is_code", "is_flag", "is_age", "is_numeric_string", "is_boolean_flag",
]


def prep_features(df: pd.DataFrame, feature_columns):
    for col in NUMERIC_FEATURES:
        if col not in df.columns:
            df[col] = 0
    for col in CAT_FEATURES:
        if col not in df.columns:
            df[col] = "unknown"
    X_num = df[NUMERIC_FEATURES].astype(float)
    X_cat = pd.get_dummies(df[CAT_FEATURES].astype(str), prefix=CAT_FEATURES, dummy_na=False)
    X = pd.concat([X_num, X_cat], axis=1)
    X = X.reindex(columns=feature_columns, fill_value=0)
    y = df["action_label"].astype(str) if "action_label" in df.columns else None
    return X, y


def main():  # pragma: no cover
    ap = argparse.ArgumentParser(description="Evaluate BC model (self + real datasets advisory)")
    ap.add_argument("--dataset", default="learning/data/columns.parquet")
    ap.add_argument("--model", required=True)
    ap.add_argument("--metrics-out", default=None, help="Optional override for output JSON path")
    ap.add_argument("--threshold", type=float, default=None, help="Optional BC override threshold for advisory evals")
    args = ap.parse_args()

    dpath = Path(args.dataset)
    if not dpath.exists():
        raise SystemExit(f"Dataset parquet not found: {dpath}")
    df = pd.read_parquet(dpath)
    payload = joblib.load(args.model)
    model = payload["model"]
    feature_columns = payload.get("features") or payload.get("columns")
    X, y = prep_features(df, feature_columns)
    preds = model.predict(X)
    if y is None:
        raise SystemExit("Dataset missing action_label column for evaluation")
    acc = accuracy_score(y, preds)
    macro_f1 = f1_score(y, preds, average="macro")
    # Advisory evaluations across real datasets (reuse lists from research/run_hybrid_bench_real.py)
    root = Path(__file__).resolve().parents[1]
    real_data = root / "stress_data" / "real"
    real_truth = root / "ground_truth_templates" / "real"
    # Optional stem map (keep in sync with run_hybrid_bench_real)
    name_map = {
        "creditcard": "creditcardfraud",
        "house_Prices": "house_prices",
        "household_power_consumption": "electric_power_consumption",
    }
    real_results = {}
    for csv in sorted(real_data.glob("*.csv")):
        stem = csv.stem
        truth_stem = name_map.get(stem, stem)
        yaml_path = real_truth / f"{truth_stem}.yaml"
        if not yaml_path.exists():
            real_results[stem] = {"error": f"Missing truth template: {yaml_path.name}"}
            continue
        try:
            m = eval_hybrid(str(csv), str(yaml_path), args.model, threshold_override=args.threshold)
        except Exception as e:  # pragma: no cover
            m = {"error": str(e)}
        real_results[stem] = m  # type: ignore[assignment]

    # Aggregate macro metrics
    nets_f = []
    precisions = []
    override_rates = []
    for v in real_results.values():
        if not isinstance(v, dict):
            continue
        nf = v.get("net_improvement_filtered")
        if isinstance(nf, (int, float)):
            nets_f.append(float(nf))
        pr = v.get("override_precision")
        if isinstance(pr, (int, float)):
            precisions.append(float(pr))
        rr = v.get("override_rate")
        if isinstance(rr, (int, float)):
            override_rates.append(float(rr))

    metrics = {
        "dataset_rows": int(len(df)),
        "accuracy_self": float(acc),
        "macro_f1_self": float(macro_f1),
        "class_counts": y.value_counts().to_dict(),
        "model_path": str(args.model),
        "feature_count": len(feature_columns),
        "advisory_real": real_results,
        "macro_avg_override_precision": (sum(precisions) / len(precisions)) if precisions else None,
        "macro_avg_override_rate": (sum(override_rates) / len(override_rates)) if override_rates else None,
        "macro_avg_net_improvement_filtered": (sum(nets_f) / len(nets_f)) if nets_f else None,
        "notes": "Self-eval + advisory real-dataset metrics via hybrid evaluator",
    }
    # Default output next to the model
    model_dir = Path(args.model).resolve().parent
    out_path = Path(args.metrics_out) if args.metrics_out else (model_dir / "eval_summary.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(metrics, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps({"status": "ok", "accuracy": acc, "macro_f1": macro_f1, "metrics_path": str(out_path)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
