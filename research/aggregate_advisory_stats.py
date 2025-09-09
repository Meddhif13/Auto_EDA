"""Aggregate advisory per-action precision across real datasets and propose a safe whitelist.

This runs evaluate_hybrid in advisory-only mode over all datasets in stress_data/real,
collects per-action advisory stats for BC, GAIL, and hybrid-gated advisory, and sweeps
BC thresholds to find per-action thresholds that achieve a target precision with a
minimum number of samples. Outputs JSON reports under reports/.

Usage (example):
  python research/aggregate_advisory_stats.py \
    --bc-model learning/models/bc_hgb_v1/model.joblib \
    --thresholds 0.6 0.7 0.8 0.9 0.95 \
    --min-precision 0.7 \
    --min-count 5 \
    --out reports
"""
from __future__ import annotations

import argparse, json
from pathlib import Path
from typing import Dict, List, Tuple, Any

# Robust import of evaluate
try:
    from evaluate_hybrid import evaluate
except Exception:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from evaluate_hybrid import evaluate  # type: ignore

ROOT = Path(__file__).resolve().parents[1]
REAL_DATA = ROOT / "stress_data" / "real"
REAL_TRUTH = ROOT / "ground_truth_templates" / "real"

# Map dataset stem to truth stem when names differ
NAME_MAP = {
    "creditcard": "creditcardfraud",
    "house_Prices": "house_prices",
    "household_power_consumption": "electric_power_consumption",
}


def _iter_real():
    for csv in sorted(REAL_DATA.glob("*.csv")):
        stem = csv.stem
        truth_stem = NAME_MAP.get(stem, stem)
        yml = REAL_TRUTH / f"{truth_stem}.yaml"
        if not yml.exists():
            continue
        yield str(csv), str(yml), stem


def _merge_stats(dst: Dict[str, Dict[str, float]], src: Dict[str, Dict[str, float]]):
    for act, d in src.items():
        t = dst.setdefault(act, {"count": 0.0, "correct": 0.0})
        t["count"] += float(d.get("count", 0.0))
        t["correct"] += float(d.get("correct", 0.0))


def main():  # pragma: no cover
    ap = argparse.ArgumentParser(description="Aggregate advisory per-action precision across real datasets")
    ap.add_argument("--bc-model", required=True)
    ap.add_argument("--out", default="reports")
    ap.add_argument("--thresholds", nargs="*", type=float, default=[0.6, 0.7, 0.8, 0.9, 0.95])
    ap.add_argument("--min-precision", type=float, default=0.7)
    ap.add_argument("--min-count", type=int, default=5)
    ap.add_argument("--advisory-agree", type=int, choices=[0,1], default=0, help="Hybrid advisory requires agreement? 0=BC-only gating")
    ap.add_argument("--min-margin", type=float, default=None, help="Optional min margin for gating")
    args = ap.parse_args()

    out_dir = ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    # Accumulators per threshold
    per_thr_bc: Dict[float, Dict[str, Dict[str, float]]] = {}
    per_thr_hybrid: Dict[float, Dict[str, Dict[str, float]]] = {}
    dataset_metrics: Dict[str, Dict[str, Any]] = {}

    for thr in args.thresholds:
        per_thr_bc[thr] = {}
        per_thr_hybrid[thr] = {}

    for csv, truth, stem in _iter_real():
        per_ds: Dict[str, Any] = {"thresholds": {}}
        for thr in args.thresholds:
            m = evaluate(
                csv,
                truth,
                args.bc_model,
                threshold_override=thr,
                advisory_only=True,
                advisory_agree=bool(args.advisory_agree),
                min_margin=args.min_margin,
            )
            per_ds["thresholds"][str(thr)] = m
            # per-action breakdowns
            adv = m.get("advisory_per_action", {}) or {}
            bc_stats = adv.get("bc", {})
            hy_stats = adv.get("hybrid", {})
            _merge_stats(per_thr_bc[thr], bc_stats)
            _merge_stats(per_thr_hybrid[thr], hy_stats)
        dataset_metrics[stem] = per_ds

    # Compute precisions and propose a whitelist with per-action thresholds
    def _compute_prec(d: Dict[str, Dict[str, float]]):
        out = {}
        for act, s in d.items():
            cnt = float(s.get("count", 0.0))
            cor = float(s.get("correct", 0.0))
            out[act] = {"count": cnt, "correct": cor, "precision": (cor / cnt) if cnt else None}
        return out

    bc_by_thr = {thr: _compute_prec(stats) for thr, stats in per_thr_bc.items()}
    hy_by_thr = {thr: _compute_prec(stats) for thr, stats in per_thr_hybrid.items()}

    # For each action, find the best threshold meeting min-precision and min-count (BC-based)
    proposal: Dict[str, Dict[str, Any]] = {}
    for thr, acts in bc_by_thr.items():
        for act, s in acts.items():
            cnt = s.get("count") or 0.0
            prec = s.get("precision")
            if cnt >= args.min_count and isinstance(prec, (int, float)) and prec >= args.min_precision:
                cur = proposal.get(act)
                score = prec  # prefer higher precision; tie-break by higher count, then higher thr
                if (cur is None) or (score > cur["precision"]) or (score == cur["precision"] and cnt > cur["count"]) or (score == cur["precision"] and cnt == cur["count"] and thr > cur["threshold"]):
                    proposal[act] = {"threshold": float(thr), "precision": float(prec), "count": float(cnt)}

    report = {
        "bc_by_threshold": {str(k): v for k, v in bc_by_thr.items()},
        "hybrid_by_threshold": {str(k): v for k, v in hy_by_thr.items()},
        "proposal": proposal,
        "min_precision": args.min_precision,
        "min_count": args.min_count,
        "thresholds": args.thresholds,
    }

    (out_dir / "advisory_aggregate.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (out_dir / "advisory_aggregate_datasets.json").write_text(json.dumps(dataset_metrics, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
