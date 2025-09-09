"""Compare fired actions from a fresh pipeline run vs YAML expected_actions.

This script executes the rule-based pipeline on a given CSV (using
``research.run_pipeline.run``), loads the YAML file with the current ground
truth tokens (string format: action::column), and prints a diff summary.

It does NOT mutate files; it surfaces what to add/remove.

Usage:
  python scripts/compare_yaml.py --csv stress_data/real/titanic.csv \
      --yaml ground_truth_templates/real/titanic.yaml [--keep-log]

Output sections:
  Fired tokens (ordered unique)
  YAML tokens
  Missing in YAML (fired but absent)
  Spurious in YAML (present in YAML but not fired)

Exit code is 0 always (informational) unless the YAML could not be parsed.
"""
from __future__ import annotations

import argparse
import sys
import yaml
from pathlib import Path

# Import run() dynamically (repository root assumed two levels up from this file)
import json
import sys

# Ensure repository root (parent of scripts/) is on sys.path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research.run_pipeline import run as run_pipeline  # type: ignore


def parse_yaml_tokens(yaml_path: str) -> list[str]:
    with open(yaml_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    actions = data.get("expected_actions", []) or []
    # Support both legacy dict format and new string token format
    tokens: list[str] = []
    for item in actions:
        if isinstance(item, str):
            tokens.append(item.strip())
        elif isinstance(item, dict):
            # Legacy: expects keys like rule_id / column; we can't translate rule→action
            # here without the RULE_ACTIONS map; keep raw representation.
            rule_id = item.get("rule_id")
            col = item.get("column")
            if rule_id and col:
                tokens.append(f"{rule_id}::{col}")
    return tokens


def extract_tokens_from_log(log_path: str) -> list[str]:
    with open(log_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    seen = set()
    ordered: list[str] = []
    for step in data.get("steps", []):
        action = step.get("action", {})
        a = action.get("action")
        col = action.get("column")
        if not a:
            continue
        token = f"{a}::{col}" if col else a
        if token not in seen:
            seen.add(token)
            ordered.append(token)
    return ordered


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, help="CSV file to run the pipeline on")
    ap.add_argument("--yaml", required=True, help="YAML ground truth file")
    ap.add_argument("--keep-log", action="store_true", help="Do not delete the generated log file")
    args = ap.parse_args()

    log_path = run_pipeline(args.csv)
    fired_tokens = extract_tokens_from_log(log_path)
    yaml_tokens = parse_yaml_tokens(args.yaml)

    fired_set = set(fired_tokens)
    yaml_set = set(yaml_tokens)
    missing_in_yaml = [t for t in fired_tokens if t not in yaml_set]
    spurious_in_yaml = [t for t in yaml_tokens if t not in fired_set]

    print("CSV:", args.csv)
    print("Log:", log_path)
    print("YAML:", args.yaml)
    print("\nFired tokens (unique, ordered):")
    for t in fired_tokens:
        print("  ", t)
    print("\nYAML tokens:")
    for t in yaml_tokens:
        print("  ", t)
    print("\nMissing in YAML (should consider adding):")
    for t in missing_in_yaml or ["<none>"]:
        print("  ", t)
    print("\nSpurious in YAML (consider removing or marking aspirational):")
    for t in spurious_in_yaml or ["<none>"]:
        print("  ", t)

    if not args.keep_log:
        try:
            Path(log_path).unlink()
        except OSError:
            pass


if __name__ == "__main__":  # pragma: no cover
    main()
