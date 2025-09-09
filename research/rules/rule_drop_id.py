"""Rule R15: drop ID-like columns."""

from __future__ import annotations

from typing import Any, Dict

import pandas as pd

from .base_rule import BaseRule


class RuleDropID(BaseRule):
    """Drop columns with high uniqueness indicating identifier fields."""

    rule_id = "R15"

    def condition(self, stats: Dict[str, Any]) -> bool:
        dtype = stats.get("dtype", "")
        if not (dtype.startswith("int") or dtype.startswith("object")):
            return False
        name = stats.get("name", "").lower()
        if not any(k in name for k in ("id", "identifier", "number", "ticket", "no")):
            return False
        num_rows = stats.get("num_rows")
        n_unique = stats.get("n_unique")
        missing_pct = stats.get("missing_pct", 0.0)
        if num_rows is None or n_unique is None:
            return False
        non_null = int((1 - missing_pct) * num_rows)
        if non_null < 20:
            return False
        threshold = self.config.get("uniqueness_threshold", 0.95)
        ratio = n_unique / non_null
        return ratio >= threshold

    def action(self, df: pd.DataFrame, column: str, log: list[Dict[str, Any]]) -> pd.DataFrame:
        df = df.drop(columns=[column])
        log.append({"rule_id": self.rule_id, "action": "drop_id", "column": column})
        return df
