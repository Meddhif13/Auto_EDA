"""Sweep hybrid override thresholds and report metrics.

Runs evaluate_hybrid over representative datasets for a grid of thresholds and
selects a threshold that maximizes filtered net improvement subject to a minimum
override precision (if specified).

Outputs:
  reports/threshold_sweep_summary.json
  reports/threshold_sweep_details_<dataset>.json

Usage:
  python research/sweep_hybrid_thresholds.py --bc-model learning/models/bc_hgb_v1/model.joblib \
      --out reports --min-precision 0.7 --grid 0.5 0.6 0.7 0.8 0.85 0.9 0.92 0.94 0.96 0.98
"""
from __future__ import annotations

import argparse, json
from pathlib import Path
from typing import Dict, List, Tuple

# Robust import of evaluate
try:
    from evaluate_hybrid import evaluate
except Exception:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from evaluate_hybrid import evaluate  # type: ignore

DATASETS: List[Tuple[str, str]] = [
    ("stress_data/demo_missing.csv", "ground_truth_templates/example.yaml"),
    ("stress_data/demo_constant.csv", "ground_truth_templates/demo_constant.yaml"),
    ("stress_data/demo_corr.csv", "ground_truth_templates/demo_corr.yaml"),
    ("stress_data/demo_skew.csv", "ground_truth_templates/demo_skew.yaml"),
]


def main():  # pragma: no cover
    ap = argparse.ArgumentParser(description="Sweep hybrid thresholds and summarize results")
    ap.add_argument("--bc-model", required=True)
    ap.add_argument("--out", default="reports")
    ap.add_argument("--grid", nargs="*", type=float, default=[0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.92, 0.94, 0.96, 0.98])
    ap.add_argument("--min-precision", type=float, default=0.7)
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary: Dict[str, dict] = {}
    global_records: List[dict] = []

    for data_path, truth_path in DATASETS:
        stem = Path(data_path).stem
        details: Dict[str, dict] = {}
        best = None
        for thr in args.grid:
            m = evaluate(
                data_path,
                truth_path,
                args.bc_model,
                threshold_override=thr,
            )
            details[str(thr)] = m
            # Choose by filtered net improvement and precision constraint
            net_f = m.get("net_improvement_filtered")
            prec = m.get("override_precision") or 0.0
            if isinstance(net_f, (int, float)):
                if (best is None) or (net_f > best["net"]) and (prec >= args.min_precision):
                    best = {"thr": thr, "net": float(net_f), "precision": float(prec)}
            global_records.append({"dataset": stem, "thr": thr, "net_filtered": net_f, "precision": prec})
        summary[stem] = {"best": best, "grid": args.grid}
        (out_dir / f"threshold_sweep_details_{stem}.json").write_text(json.dumps(details, indent=2), encoding="utf-8")

    # Macro suggest threshold: pick thr that maximizes average net_filtered while meeting precision
    by_thr: Dict[float, List[float]] = {}
    for rec in global_records:
        thr = float(rec["thr"])
        prec = float(rec.get("precision") or 0.0)
        if prec < args.min_precision:
            continue
        nf = rec.get("net_filtered")
        if isinstance(nf, (int, float)):
            by_thr.setdefault(thr, []).append(float(nf))
    macro_scores = {thr: sum(vals) / len(vals) for thr, vals in by_thr.items() if vals}
    macro_best = max(macro_scores.items(), key=lambda kv: kv[1]) if macro_scores else None

    out = {
        "datasets": summary,
        "macro_scores": macro_scores,
        "macro_best": {"thr": macro_best[0], "score": macro_best[1]} if macro_best else None,
        "min_precision": args.min_precision,
        "grid": args.grid,
        "bc_model": args.bc_model,
    }
    (out_dir / "threshold_sweep_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
