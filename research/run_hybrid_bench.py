"""Run hybrid evaluation across representative synthetic datasets and aggregate results.

Writes consolidated JSON to reports/hybrid_eval_summary.json and individual per-dataset files.
"""
from __future__ import annotations
import json
from pathlib import Path
try:
    # When executed as `python research/run_hybrid_bench.py`
    from evaluate_hybrid import evaluate
except Exception:
    # Fallback when executed from other CWDs
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from evaluate_hybrid import evaluate  # type: ignore

DATASETS = [
    ("stress_data/demo_missing.csv", "ground_truth_templates/example.yaml"),
    ("stress_data/demo_constant.csv", "ground_truth_templates/demo_constant.yaml"),
    ("stress_data/demo_corr.csv", "ground_truth_templates/demo_corr.yaml"),
    ("stress_data/demo_skew.csv", "ground_truth_templates/demo_skew.yaml"),
]

def main(model: str | None = None, out_dir: str = "reports", threshold: float | None = None, advisory: bool = False):
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    aggregate = {}
    for data_path, truth_path in DATASETS:
        key = Path(data_path).stem
        try:
            metrics = evaluate(data_path, truth_path, model, threshold_override=threshold, advisory_only=advisory)
        except FileNotFoundError as e:
            metrics = {"error": str(e)}
        aggregate[key] = metrics
        (Path(out_dir) / f"hybrid_eval_{key}.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    # Simple macro averages where available
    net_improvements = []
    for m in aggregate.values():
        if isinstance(m, dict):
            val = m.get("net_improvement")
            if isinstance(val, (int, float)):
                net_improvements.append(float(val))
    avg_net = (sum(net_improvements) / len(net_improvements)) if net_improvements else None
    aggregate_summary = {"datasets": aggregate, "avg_net_improvement": avg_net}
    (Path(out_dir) / "hybrid_eval_summary.json").write_text(json.dumps(aggregate_summary, indent=2), encoding="utf-8")
    print(json.dumps(aggregate_summary, indent=2))

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--bc-model", help="BC model path", default=None)
    p.add_argument("--out", default="reports")
    p.add_argument("--threshold", type=float, default=None, help="Optional BC override threshold")
    p.add_argument("--advisory", action="store_true", help="Run in advisory-only mode")
    args = p.parse_args()
    main(args.bc_model, args.out, args.threshold, args.advisory)
