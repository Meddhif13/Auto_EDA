"""Model evaluation & governance gating (Milestone 5).

Computes overall + stratified (expert/user/synthetic) accuracy for a trained
behaviour cloning model, compares against an active baseline (if provided),
and enforces regression + schema hash guards.

Exit codes:
 0 success / metrics written / (optionally) promotion allowed
 1 usage / IO / validation error (missing files, parse errors)
 2 regression blocked (accuracy drop beyond tolerance)
 3 feature schema mismatch (unless --allow-schema-change)

Usage example:
  python scripts/evaluate_model.py \
     --model-path models/new.pkl \
     --sidecar models/new.sidecar.json \
     --eval-csv data/eval_combined.csv \
     --output-json reports/new_eval.json \
     --active-sidecar models/active.sidecar.json \
     --tolerance-drop 0.02
"""
from __future__ import annotations

import argparse, json, sys, hashlib
from pathlib import Path
from typing import Dict, Any
import pandas as pd
import joblib


SEGMENTS = ("expert", "user", "synthetic")


def _load_sidecar(path: str) -> Dict[str, Any]:
    p = Path(path)
    if not p.exists():
        raise SystemExit(f"Sidecar not found: {path}")
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception as e:
        raise SystemExit(f"Failed to parse sidecar JSON: {e}")


def _compute_accuracy(df, preds):
    correct = (df["label"].astype(str).values == preds)
    return float(correct.mean()) if len(correct) else 0.0


def evaluate(model_path: str, sidecar_path: str, eval_csv: str, output_json: str, active_sidecar: str | None, tolerance_drop: float, allow_schema_change: bool, simulate_noise: bool) -> int:
    sc_new = _load_sidecar(sidecar_path)
    feature_schema_hash_new = sc_new.get("feature_schema_hash")
    # Baseline metrics
    baseline_acc = None
    feature_schema_hash_active = None
    if active_sidecar:
        sc_active = _load_sidecar(active_sidecar)
        feature_schema_hash_active = sc_active.get("feature_schema_hash")
        baseline_acc = sc_active.get("metrics", {}).get("val_accuracy") or sc_active.get("val_accuracy")

    if feature_schema_hash_active and feature_schema_hash_new and feature_schema_hash_active != feature_schema_hash_new and not allow_schema_change:
        return 3

    df = pd.read_csv(eval_csv)
    if "label" not in df.columns:
        raise SystemExit("Evaluation CSV missing 'label' column")
    # Load model
    payload = joblib.load(model_path)
    model = payload.get("model")
    cols = payload.get("columns")
    # Basic schema consistency check (column set) - not strict order
    missing_cols = set(cols) - set(df.columns)
    if missing_cols:
        raise SystemExit(f"Evaluation dataset missing columns required by model: {sorted(missing_cols)}")
    X = df.reindex(columns=cols, fill_value=0)
    preds = model.predict(X)
    preds = [str(p) for p in preds]
    if simulate_noise:
        # Deterministically perturb predictions by flipping half (hash-based)
        for i, p in enumerate(preds):
            if hashlib.sha256(f"{i}|{p}".encode()).hexdigest()[0] in "01234567":
                preds[i] = "__NOISE__"  # unlikely true label; reduces accuracy
    overall_acc = _compute_accuracy(df, preds)

    breakdown: Dict[str, float] = {}
    if "segment" in df.columns:
        for seg in SEGMENTS:
            sub = df[df["segment"] == seg]
            if not sub.empty:
                breakdown[seg] = _compute_accuracy(sub, [preds[i] for i in sub.index])

    out = {
        "model_path": model_path,
        "sidecar_path": sidecar_path,
        "overall": {"accuracy": overall_acc},
        "breakdown": breakdown,
        "baseline_accuracy": baseline_acc,
        "tolerance_drop": tolerance_drop,
    }

    # Regression gating
    status_code = 0
    if baseline_acc is not None:
        drop = baseline_acc - overall_acc
        out["accuracy_drop"] = drop
        if drop > tolerance_drop:
            out["regression_blocked"] = True
            status_code = 2
        else:
            out["regression_blocked"] = False

    Path(output_json).parent.mkdir(parents=True, exist_ok=True)
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, sort_keys=True)
    return status_code


def main():
    ap = argparse.ArgumentParser(description="Evaluate model & enforce governance tolerances")
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--sidecar", required=True, help="Path to model sidecar JSON")
    ap.add_argument("--eval-csv", required=True, help="Evaluation dataset CSV with label column and optional segment column")
    ap.add_argument("--output-json", required=True, help="Where to write evaluation results JSON")
    ap.add_argument("--active-sidecar", default=None, help="Active (baseline) model sidecar for regression comparison")
    ap.add_argument("--tolerance-drop", type=float, default=0.02, help="Max allowed absolute accuracy drop vs baseline")
    ap.add_argument("--allow-schema-change", action="store_true", help="Permit feature schema hash change without blocking")
    ap.add_argument("--simulate-noise", action="store_true", help="(Test only) artificially degrade predictions to force regression path")
    args = ap.parse_args()
    try:
        rc = evaluate(
            args.model_path,
            args.sidecar,
            args.eval_csv,
            args.output_json,
            args.active_sidecar,
            args.tolerance_drop,
            args.allow_schema_change,
            args.simulate_noise,
        )
    except SystemExit as e:
        if e.code not in (0, None):
            raise
        return
    sys.exit(rc)


if __name__ == "__main__":  # pragma: no cover
    main()
