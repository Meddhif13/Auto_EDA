"""Promotion Gating Script

Evaluates whether a behaviour cloning (BC) model is eligible for activation
based on metrics JSON (from evaluate_bc.py or hybrid evaluation) and policy
thresholds defined either via CLI or governance defaults.

Exit Codes:
 0 -> Eligible (meets or exceeds all thresholds)
 1 -> Hard failure (metrics file unreadable / missing required fields)
 2 -> Rejected (one or more gating criteria not satisfied)

Gating Criteria (defaults can be overridden):
  --min-accuracy (float)
  --min-macro-f1 (float)
  --min-override-precision (float, if override_precision present)
  --max-over-fire-delta (float, requires both over_fire_rule & over_fire_hybrid)
  --min-net-improvement (float, if net_improvement_metric present)

The metrics JSON may come from a richer evaluation tool; this script reads
only the fields it needs and ignores the rest. Missing optional fields simply
skip related gating tests.

Usage:
  python scripts/promotion_gating.py --metrics learning/models/bc_eval_metrics.json \
      --min-accuracy 0.75 --min-macro-f1 0.70
"""
from __future__ import annotations

import argparse, json, sys
from pathlib import Path

def load_metrics(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as e:
        print(json.dumps({"status": "error", "error": f"Failed reading metrics: {e}"}))
        sys.exit(1)

def gate(metrics: dict, args) -> int:
    reasons = []
    acc = metrics.get("accuracy_val") or metrics.get("accuracy_self") or metrics.get("val_accuracy")
    macro_f1 = metrics.get("macro_f1_val") or metrics.get("macro_f1_self") or metrics.get("macro_f1")
    over_fire_rule = metrics.get("over_fire_rule")
    over_fire_hybrid = metrics.get("over_fire_hybrid")
    override_precision = metrics.get("override_precision")
    net_improvement = metrics.get("net_improvement_metric")

    if acc is None:
        reasons.append("missing_accuracy")
    elif acc < args.min_accuracy:
        reasons.append(f"accuracy<{args.min_accuracy}")

    if macro_f1 is not None and macro_f1 < args.min_macro_f1:
        reasons.append(f"macro_f1<{args.min_macro_f1}")

    if override_precision is not None and override_precision < args.min_override_precision:
        reasons.append(f"override_precision<{args.min_override_precision}")

    if (over_fire_rule is not None and over_fire_hybrid is not None and
            (over_fire_hybrid - over_fire_rule) > args.max_over_fire_delta):
        reasons.append("over_fire_delta_exceeds")

    if net_improvement is not None and net_improvement < args.min_net_improvement:
        reasons.append(f"net_improvement<{args.min_net_improvement}")

    status = "eligible" if not reasons else "rejected"
    print(json.dumps({
        "status": status,
        "reasons": reasons,
        "accuracy": acc,
        "macro_f1": macro_f1,
        "override_precision": override_precision,
        "over_fire_rule": over_fire_rule,
        "over_fire_hybrid": over_fire_hybrid,
        "net_improvement_metric": net_improvement,
    }, indent=2, sort_keys=True))
    return 0 if status == "eligible" else 2


def main():  # pragma: no cover
    ap = argparse.ArgumentParser(description="BC Promotion Gating")
    ap.add_argument("--metrics", required=True)
    ap.add_argument("--min-accuracy", type=float, default=0.80)
    ap.add_argument("--min-macro-f1", type=float, default=0.70)
    ap.add_argument("--min-override-precision", type=float, default=0.80)
    ap.add_argument("--max-over-fire-delta", type=float, default=0.02)
    ap.add_argument("--min-net-improvement", type=float, default=0.05)
    args = ap.parse_args()

    metrics_path = Path(args.metrics)
    if not metrics_path.exists():
        print(json.dumps({"status": "error", "error": "metrics_file_missing"}))
        return 1
    metrics = load_metrics(metrics_path)
    return gate(metrics, args)

if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
