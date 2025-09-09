"""Rule R13: categorical missing value imputation."""

from __future__ import annotations

from typing import Any, Dict

import pandas as pd

from .base_rule import BaseRule


class RuleImputeCategorical(BaseRule):
    """Impute categorical columns with their most frequent category."""

    rule_id = "R13"

    def condition(self, stats: Dict[str, Any]) -> bool:  # pragma: no cover - trivial
        missing = stats.get("missing_pct", 0.0)
        dtype = str(stats.get("dtype", ""))
        semantic = stats.get("semantic_type", "")
        return missing > 0 and (
            dtype.startswith("object")
            or dtype.startswith("category")
            or dtype == "bool"
            or semantic == "categorical_code"
        )

    def action(self, df: pd.DataFrame, column: str, log: list[Dict[str, Any]]) -> pd.DataFrame:
        value = df[column].mode().iloc[0]
        df[column] = df[column].fillna(value)
        log.append({"rule_id": self.rule_id, "action": "impute_mode", "column": column})
        return df

