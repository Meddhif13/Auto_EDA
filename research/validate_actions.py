"""Simple validator comparing logged actions to expected ones.

This module loads one or more log JSON files produced by :class:`EDALogger`
and a YAML file describing the ground truth actions that should have been
fired.  It then
computes simple validation metrics:

* **coverage**  – fraction of expected actions that actually fired.
* **over_fire** – fraction of fired actions that were not expected.

The script can be invoked as ``python validate_actions.py LOG_PATTERN TRUTH --output
metrics.json``.  ``LOG_PATTERN`` may be a single path or a glob pattern. The
printed metrics are also written to ``--output`` if
specified.
"""
from __future__ import annotations

import json
from pathlib import Path
import glob
import yaml
from typing import List, Tuple, Dict, Any, Iterable, Set
import re

# map rule id to action string
RULE_ACTIONS = {
    "R1": "drop_column",
    "R2": "drop_column",
    "R3": "impute_missing",
    "R4": "log_transform",
    "R5": "remove_outliers",
    "R6": "drop_column",
    "R7": "encode_one_hot",
    "R8": "scale_standard",
    "R9": "impute_mode",
    "R10": "scale_robust",
    "R11": "yeo_johnson_transform",
    "R12": "impute_missing",
    "R13": "impute_mode",
    "R14": "add_indicator",
    "R15": "drop_column",
}

# Actions often considered "benign extras" in ground-truth comparisons.
# These are typically optional/value-adding transforms that may be omitted
# from core templates; filtering them avoids inflating over_fire on wide data.
BENIGN_DEFAULT_IGNORE: Set[str] = {
    "calibration_info",
    "scale_standard",
    "scale_robust",
    "yeo_johnson_transform",
    "remove_outliers",
    "add_indicator",
}

# Known column aliases across datasets (normalized keys)
ALIASES: Dict[str, str] = {
    # sms_spam_collection
    "v1": "category",
}

_NON_ALNUM = re.compile(r"[^0-9a-zA-Z]+")

def normalize_name(name: str | None) -> str:
    if name is None:
        return ""
    s = name.strip().lower()
    s = _NON_ALNUM.sub("_", s)
    s = re.sub(r"_+", "_", s).strip("_")
    # apply alias if known
    return ALIASES.get(s, s)

def canonical_action(action: str, *, loose: bool = False) -> str:
    if not loose:
        return action
    # Merge equivalent actions for evaluation purposes
    if action in ("scale_standard", "scale_robust"):
        return "scale__any"
    if action in ("log_transform", "yeo_johnson_transform"):
        return "skew_transform__any"
    if action in ("encode_one_hot", "encode_binary"):
        return "encode__any"
    return action

def load_log(log_path: str) -> List[Tuple[str, str]]:
    """Return list of (action, column) tuples from a log JSON."""
    with open(log_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    acts = []
    for step in data.get("steps", []):
        action = step.get("action", {})
        acts.append((action.get("action"), action.get("column")))
    return acts


def load_logs(pattern: str) -> List[Tuple[str, str]]:
    """Return all (action, column) tuples from log files matching a pattern."""
    paths = sorted(glob.glob(pattern))
    if not paths:
        raise FileNotFoundError(f"No logs match pattern {pattern!r}")
    actions: List[Tuple[str, str]] = []
    for path in paths:
        actions.extend(load_log(path))
    return actions

def load_truth(truth_path: str) -> List[Tuple[str, str]]:
    """Return list of (rule_id_or_action, column) tuples from YAML truth file.

    Backwards compatibility:
      - Old format: list of objects with keys rule_id, column
      - New format: list of strings "action::column"
    We return a uniform list where the first element is either a rule id (R1..)
    OR an action name (drop_column, encode_one_hot, etc.). compute_metrics will
    translate rule ids via RULE_ACTIONS and treat unknown keys as already-action names.
    """
    with open(truth_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    exps: List[Tuple[str, str]] = []
    for item in data.get("expected_actions", []):
        if isinstance(item, dict):
            rid = item.get("rule_id")
            col = item.get("column")
            if isinstance(rid, str) and isinstance(col, str):
                exps.append((rid, col))
        elif isinstance(item, str) and "::" in item:
            act, col = item.split("::", 1)
            if act and col:
                exps.append((act, col))
    return exps


def compute_metrics(
    fired: List[Tuple[str, str]],
    expected: List[Tuple[str, str]],
    *,
    loose_equivalences: bool = True,
) -> Dict[str, Any]:
    """Return metrics comparing fired actions with expected ones."""
    # Translate expected; if identifier not a known rule id, assume it's already an action
    expected_translated = set()
    expected_repr: Dict[Tuple[str, str], Tuple[str, str]] = {}
    for rid, col in expected:
        action = RULE_ACTIONS.get(rid) or rid
        norm_col = normalize_name(col)
        can = (canonical_action(action, loose=loose_equivalences), norm_col)
        expected_translated.add(can)
        # Keep original expected label for reporting (use translated action name, not rule id)
        expected_repr[can] = (action, norm_col)

    # Canonicalize fired but keep a representative original label per canonical key
    fired_translated = set()
    fired_repr: Dict[Tuple[str, str], Tuple[str, str]] = {}
    for a, c in fired:
        norm_col = normalize_name(c)
        can = (canonical_action(a, loose=loose_equivalences), norm_col)
        fired_translated.add(can)
        fired_repr.setdefault(can, (a, norm_col))  # preserve first occurrence's original label

    tp_can = sorted(expected_translated & fired_translated)
    fp_can = sorted(fired_translated - expected_translated)
    fn_can = sorted(expected_translated - fired_translated)

    # Map canonical back to original labels for readability/stability in reports
    tp = [fired_repr.get(k, expected_repr.get(k, k)) for k in tp_can]
    fp = [fired_repr.get(k, k) for k in fp_can]
    fn = [expected_repr.get(k, k) for k in fn_can]

    coverage = len(tp_can) / len(expected_translated) if expected_translated else 1.0
    over_fire = len(fp_can) / len(fired_translated) if fired_translated else 0.0

    return {
        "coverage": coverage,
        "over_fire": over_fire,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "fired_count": len(fired),
        "expected_count": len(expected),
    }

def compute_metrics_filtered(
    fired: List[Tuple[str, str]],
    expected: List[Tuple[str, str]],
    ignore_actions: Iterable[str] = BENIGN_DEFAULT_IGNORE,
) -> Dict[str, Any]:
    """Compute metrics while filtering out benign extras not listed in expected.

    We ONLY ignore a fired (action, column) if its action is in ignore_actions
    AND that exact pair is not present in expected; this preserves true positives
    for benign actions explicitly listed in the ground truth (e.g., required scaling
    on specific columns).
    """
    ignore: Set[str] = set(ignore_actions)
    # Build translated expected set as in compute_metrics
    expected_translated: Set[Tuple[str, str]] = set()
    for rid, col in expected:
        action = RULE_ACTIONS.get(rid) or rid
        expected_translated.add((canonical_action(action, loose=True), normalize_name(col)))
    fired_filtered: List[Tuple[str, str]] = []
    for a, c in fired:
        norm_col = normalize_name(c)
        can = (canonical_action(a, loose=True), norm_col)
        # Skip benign extra if not explicitly expected in canonical space
        if a in ignore and can not in expected_translated:
            continue
        # Keep original label for reporting; matching still happens on canonical inside compute_metrics
        fired_filtered.append((a, norm_col))
    return compute_metrics(fired_filtered, expected, loose_equivalences=True)

def main(log_path: str, truth_path: str, output: str | None = None) -> None:
    fired = load_logs(log_path)
    expected = load_truth(truth_path)
    metrics = compute_metrics(fired, expected)

    print(json.dumps(metrics, indent=2))

    if output:
        Path(output).parent.mkdir(parents=True, exist_ok=True)
        with open(output, "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Validate logged actions")
    parser.add_argument("log", help="Path or glob pattern for log JSON files")
    parser.add_argument("truth", help="Path to YAML with expected actions")
    parser.add_argument("--output", help="Where to store metrics JSON")
    args = parser.parse_args()

    main(args.log, args.truth, args.output)
