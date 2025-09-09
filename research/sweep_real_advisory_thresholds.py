"""Sweep advisory thresholds on real datasets to find per-dataset safe thresholds.

Outputs reports/sweep_real_advisory_thresholds.json with per-dataset grids and best picks.
"""
from __future__ import annotations

import argparse, json
from pathlib import Path
from typing import Dict, List, Any

# Import evaluate with robust path handling
try:
    from research.evaluate_hybrid import evaluate
except Exception:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from evaluate_hybrid import evaluate  # type: ignore

ROOT = Path(__file__).resolve().parents[1]
REAL_DATA = ROOT / "stress_data" / "real"
REAL_TRUTH = ROOT / "ground_truth_templates" / "real"

NAME_MAP: Dict[str, str] = {
    "creditcard": "creditcardfraud",
    "house_Prices": "house_prices",
    "household_power_consumption": "electric_power_consumption",
}


def main():  # pragma: no cover
    ap = argparse.ArgumentParser(description="Sweep advisory thresholds on real datasets")
    ap.add_argument("--bc-model", default=None)
    ap.add_argument("--out", default="reports/sweep_real_advisory_thresholds.json")
    ap.add_argument("--min-precision", type=float, default=0.7)
    ap.add_argument("--grid", nargs="*", type=float,
                    default=[0.95, 0.9, 0.85, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2])
    ap.add_argument("--margin-grid", nargs="*", type=float, default=[0.0, 0.1, 0.2, 0.3])
    ap.add_argument("--no-abstain", action="store_true", help="Disable abstain window during hybrid advisory gating")
    ap.add_argument("--use-config-thresholds", action="store_true", help="Do not force a global threshold; use per-action config thresholds instead")
    args = ap.parse_args()

    results: Dict[str, Any] = {"grid": args.grid, "margin_grid": args.margin_grid, "min_precision": args.min_precision, "datasets": {}}

    for csv in sorted(REAL_DATA.glob("*.csv")):
        stem = csv.stem
        truth_stem = NAME_MAP.get(stem, stem)
        yaml_path = REAL_TRUTH / f"{truth_stem}.yaml"
        if not yaml_path.exists():
            results["datasets"][stem] = {"error": f"Missing truth template: {yaml_path.name}"}
            continue
        grid_stats: List[Dict[str, Any]] = []
        best = None
        thr_values = args.grid if not args.use_config_thresholds else [None]
        for thr in thr_values:
            for mg in args.margin_grid:
                try:
                    m = evaluate(
                        str(csv), str(yaml_path), args.bc_model,
                        threshold_override=thr,
                        advisory_only=True,
                        min_margin=mg,
                        abstain_window=(0.0, 0.0) if args.no_abstain else None,
                        advisory_agree=False,
                    )
                except Exception as e:
                    grid_stats.append({"thr": thr, "margin": mg, "error": str(e)})
                    continue
                # Prefer hybrid-gated advisory metrics (evaluate() already computes these
                # and falls back to BC/GAIL if hybrid is unavailable)
                prec = m.get("advisory_override_precision")
                rate = m.get("advisory_override_rate")
                grid_stats.append({"thr": thr, "margin": mg, "precision": prec, "rate": rate, "raw": m})
                if prec is not None and prec >= args.min_precision:
                    # Prefer higher precision; tie-break by lower rate to be conservative
                    cand = {"thr": thr, "margin": mg, "precision": prec, "rate": rate}
                    if (best is None) or (prec > best["precision"]) or (prec == best["precision"] and rate < best["rate"]):
                        best = cand
        results["datasets"][stem] = {"best": best, "grid": grid_stats}

    outp = ROOT / args.out
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
