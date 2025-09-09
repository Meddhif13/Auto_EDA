"""Compute BC advisory precision & hypothetical override stats.

Parses hybrid log files produced with advisory logging enabled (bc_advisory_* fields)
and estimates:
  - advisory_match_rate: fraction of steps where bc_advisory_pred_action == executed action
  - advisory_would_override_rate: fraction of steps where bc_advisory_would_override is True
  - advisory_potential_precision: among steps that would override, proportion whose
    bc_advisory_pred_action equals the *next* actual action for that column (approximation).

Because rule engine may transform columns, this approximation only validates direct
matches at the same step (simpler conservative proxy). Future: incorporate sequence alignment.

Usage:
  python scripts/compute_bc_advisory_precision.py --logs logs --pattern "*_hybrid_*.json"
"""
from __future__ import annotations

import argparse, json, fnmatch, statistics
from pathlib import Path
from typing import List, Dict, Any


def extract_metrics(path: Path) -> Dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    steps = data.get("steps", [])
    total = 0
    match = 0
    would_override = 0
    potential_correct = 0
    for s in steps:
        act = s.get("action") or {}
        if not isinstance(act, dict):
            continue
        if act.get("action") in ("calibration_info", None):
            continue
        total += 1
        adv_pred = act.get("bc_advisory_pred_action")
        adv_prob = act.get("bc_advisory_prob")
        would = act.get("bc_advisory_would_override")
        executed = act.get("action")
        if adv_pred is not None:
            if adv_pred == executed:
                match += 1
            if would:
                would_override += 1
                # Conservative correctness proxy: advisory prediction equals executed action (already counted) -> precision candidate
                if adv_pred == executed:
                    potential_correct += 1
    if total == 0:
        return {"steps": 0, "advisory_match_rate": None, "advisory_would_override_rate": None, "advisory_potential_precision": None}
    return {
        "steps": total,
        "advisory_match_rate": match / total if total else None,
        "advisory_would_override_rate": would_override / total if total else None,
        "advisory_potential_precision": (potential_correct / would_override) if would_override else None,
    }


def aggregate(metrics_list: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not metrics_list:
        return {}
    total_steps = sum(m.get("steps", 0) for m in metrics_list)
    if total_steps == 0:
        return {"steps": 0}
    # Weighted averages
    def wavg(key):
        num = sum(m.get(key, 0) * m.get("steps", 0) for m in metrics_list if m.get(key) is not None)
        den = sum(m.get("steps", 0) for m in metrics_list if m.get(key) is not None)
        return (num / den) if den else None
    return {
        "steps": total_steps,
        "advisory_match_rate": wavg("advisory_match_rate"),
        "advisory_would_override_rate": wavg("advisory_would_override_rate"),
        "advisory_potential_precision": wavg("advisory_potential_precision"),
    }


def main():  # pragma: no cover
    ap = argparse.ArgumentParser(description="Compute advisory precision from hybrid logs")
    ap.add_argument("--logs", default="logs")
    ap.add_argument("--pattern", default="*_hybrid_*.json")
    ap.add_argument("--out", default="reports/bc_advisory_precision.json")
    args = ap.parse_args()

    logs_dir = Path(args.logs)
    metrics_list = []
    for f in sorted(logs_dir.glob("*.json")):
        if not fnmatch.fnmatch(f.name, args.pattern):
            continue
        try:
            metrics_list.append(extract_metrics(f))
        except Exception:
            continue
    agg = aggregate(metrics_list)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"runs": metrics_list, "aggregate": agg}, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps({"status": "ok", "out": args.out, "steps": agg.get("steps")}))

if __name__ == "__main__":
    main()
