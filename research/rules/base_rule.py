"""Common base class for EDA rules."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict

import pandas as pd


class BaseRule(ABC):
    """Minimal interface that all rule implementations follow."""

    rule_id: str = ""

    def __init__(self, config: Dict[str, Any] | None = None) -> None:
        self.config = config or {}

    @abstractmethod
    def condition(self, stats: Dict[str, Any]) -> bool:
        """Return ``True`` if the rule should fire for the column described by ``stats``."""

    @abstractmethod
    def action(self, df: pd.DataFrame, column: str, log: list[Dict[str, Any]]) -> pd.DataFrame:
        """Execute the rule on ``df`` and append a log entry.

        Parameters
        ----------
        df:
            The data frame to modify.
        column:
            Name of the target column.
        log:
            List where a structured description of the performed action will be appended.
        """

