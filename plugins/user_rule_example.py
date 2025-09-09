"""Example user-defined rule plugin.

This example drops columns with >99.8% missing values (only as a demonstration).
It is NOT enabled by default. To enable, add to config/eda_rules.yaml:

user_rules:
  enabled: true
  plugins:
    - "plugins/user_rule_example.py"

You may copy this file and customize the logic. The engine will call `apply()`.
"""
from __future__ import annotations

from typing import Dict, Any, List


def apply(metadata: Dict[str, Any], config: Dict[str, Any], actions_so_far: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    cols = metadata.get("columns", {})
    out: List[Dict[str, Any]] = []
    # configurable threshold via environment-like knob inside config (optional)
    th = float((config.get("user_rules") or {}).get("example_missing_ratio", 0.998))
    for name, info in cols.items():
        miss = float(info.get("missing_pct", 0.0))
        # Only propose if the core rules did not already drop the column
        if any(a.get("action") == "drop_column" and a.get("column") == name for a in actions_so_far):
            continue
        if miss >= th:
            out.append({
                "action": "drop_column",
                "column": name,
                "rationale": f"user_rule: missing_pct>={th}",
            })
    return out

