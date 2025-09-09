"""Rule R12: numeric missing value imputation."""

from __future__ import annotations

from typing import Any, Dict

import pandas as pd

from .base_rule import BaseRule


class RuleImputeNumeric(BaseRule):
    """Impute numeric columns using mean or median depending on skewness."""

    rule_id = "R12"

    def condition(self, stats: Dict[str, Any]) -> bool:  # pragma: no cover - trivial
        missing = stats.get("missing_pct", 0.0)
        dtype = str(stats.get("dtype", ""))
        return missing > 0 and (dtype.startswith("int") or dtype.startswith("float"))

    def action(self, df: pd.DataFrame, column: str, log: list[Dict[str, Any]]) -> pd.DataFrame:
        stats = self.config.get("stats", {}).get(column, {})
        skew_th = self.config.get("skew_threshold", 1.0)
        skew_val = stats.get("skew")
        strategy = "mean" if skew_val is not None and abs(skew_val) <= skew_th else "median"
        value = df[column].mean() if strategy == "mean" else df[column].median()
        df[column] = df[column].fillna(value)
        log.append({"rule_id": self.rule_id, "action": f"impute_{strategy}", "column": column})
        return df

