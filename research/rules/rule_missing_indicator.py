"""Rule R14: missing value indicator columns."""

from __future__ import annotations

from typing import Any, Dict

import pandas as pd

from .base_rule import BaseRule


class RuleMissingIndicator(BaseRule):
    """Add a boolean column marking original missing values."""

    rule_id = "R14"

    def condition(self, stats: Dict[str, Any]) -> bool:  # pragma: no cover - trivial
        return stats.get("missing_pct", 0.0) > 0

    def action(self, df: pd.DataFrame, column: str, log: list[Dict[str, Any]]) -> pd.DataFrame:
        source = column
        new_col = f"{column}_missing"
        mask = df[source].isna().astype("int8")
        df[new_col] = mask
        log.append({"rule_id": self.rule_id, "action": "add_indicator", "column": new_col})
        return df
