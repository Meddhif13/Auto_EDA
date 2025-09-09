"""Run hybrid evaluation across real datasets with ground-truth templates.

Writes per-dataset JSONs under reports/ and a summary JSON reports/hybrid_eval_real_summary.json.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

# Import evaluate with robust path handling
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
NAME_MAP: Dict[str, str] = {
    # dataset.csv -> truth.yaml
    "creditcard": "creditcardfraud",
    "house_Prices": "house_prices",  # case & underscore normalization
    "household_power_consumption": "electric_power_consumption",
}


def main(model: str | None = None, out_dir: str = "reports", threshold: float | None = None, advisory: bool = False,
         quick_check: bool = False, qc_sample: int = 20, qc_metric: str = 'accuracy', qc_delta_min: float = 0.01) -> None:
    outp = ROOT / out_dir
    outp.mkdir(parents=True, exist_ok=True)

    results: Dict[str, dict] = {}

    for csv in sorted(REAL_DATA.glob("*.csv")):
        stem = csv.stem
        truth_stem = NAME_MAP.get(stem, stem)
        yaml_path = REAL_TRUTH / f"{truth_stem}.yaml"
        key = stem
        if not yaml_path.exists():
            results[key] = {"error": f"Missing truth template: {yaml_path.name}"}
            continue
        try:
            metrics = evaluate(
                str(csv), str(yaml_path), model,
                threshold_override=threshold,
                advisory_only=advisory,
                quick_check=quick_check,
                qc_sample=qc_sample,
                qc_metric=qc_metric,
                qc_delta_min=qc_delta_min,
            )
        except Exception as e:
            metrics = {"error": str(e)}
        results[key] = metrics  # type: ignore[assignment]
        (outp / f"hybrid_eval_real_{key}.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    # Aggregate summary: macro-avg net improvements (filtered and unfiltered)
    nets, nets_f = [], []
    for m in results.values():
        if isinstance(m, dict):
            v = m.get("net_improvement")
            if isinstance(v, (int, float)):
                nets.append(float(v))
            v2 = m.get("net_improvement_filtered")
            if isinstance(v2, (int, float)):
                nets_f.append(float(v2))
    summary = {
        "datasets": results,
        "avg_net_improvement": (sum(nets) / len(nets)) if nets else None,
        "avg_net_improvement_filtered": (sum(nets_f) / len(nets_f)) if nets_f else None,
    }
    (outp / "hybrid_eval_real_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--bc-model", default=None)
    p.add_argument("--out", default="reports")
    p.add_argument("--threshold", type=float, default=None)
    p.add_argument("--advisory", action="store_true")
    p.add_argument("--quick-check", action="store_true")
    p.add_argument("--qc-sample", type=int, default=20)
    p.add_argument("--qc-metric", choices=["accuracy","auc"], default="accuracy")
    p.add_argument("--qc-delta-min", type=float, default=0.01)
    args = p.parse_args()
    main(args.bc_model, args.out, args.threshold, args.advisory, args.quick_check, args.qc_sample, args.qc_metric, args.qc_delta_min)
