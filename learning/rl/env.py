from __future__ import annotations

"""Gym-style environment for learning AutoEDA policies.

The environment iterates over columns of a dataset. At each step the
agent receives a feature vector describing the current column and must
choose one of the available preprocessing actions. Rewards are computed
according to a selected strategy such as coverage/over-fire or downstream
model accuracy.
"""

from dataclasses import dataclass
from typing import Dict, Optional, Tuple, Any, List, cast

import numpy as np
import pandas as pd
import yaml

from metadata.metadata_extractor import MetadataExtractor
from worker.action_executor import ActionExecutor

# Supported primitive actions + STOP sentinel.  The ordering of this list
# defines the action index used by the learning algorithms.  New primitives
# introduced in the rule engine are mirrored here so that the RL agent can
# learn to emit them.
ACTIONS: List[str] = [
    "drop_column",
    "impute_missing",
    "impute_mode",
    "log_transform",
    "yeo_johnson_transform",
    "remove_outliers",
    "encode_one_hot",
    "scale_standard",
    "scale_robust",
    "add_indicator",
    "STOP",
]


# Mapping from rule identifiers to primitive names used when translating
# coverage expectations from ground-truth YAML files.  Having a copy of this
# mapping in the environment avoids having to import the training helper when
# running policies separately.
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
}


def load_expected(truth_path: str) -> Dict[str, str]:
    """Parse a ground-truth YAML file into ``column -> action`` mapping."""

    with open(truth_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    exp: Dict[str, str] = {}
    for item in data.get("expected_actions", []):
        rule = item.get("rule_id")
        col = item.get("column")
        if rule and col:
            action = RULE_ACTIONS.get(rule)
            if action:
                exp[col] = action
    return exp


@dataclass
class StepInfo:
    """Additional information returned by :meth:`AutoEDAEnv.step`."""

    action: str
    column: Optional[str]
    metadata_before: Dict[str, Any]
    metadata_after: Dict[str, Any]


class AutoEDAEnv:
    """AutoEDA environment following the Gym interface."""

    def __init__(
        self,
        df: pd.DataFrame,
        expected_actions: Optional[Dict[str, str]] = None,
        reward_type: str = "coverage",
        alpha: float = 0.5,
        target: Optional[str] = None,
    ) -> None:
        self.original_df = df
        self.expected = expected_actions or {}
        self.reward_type = reward_type
        self.alpha = alpha
        self.target = target
        self.executor = ActionExecutor()
        with open("config/eda_rules.yaml", "r", encoding="utf-8") as f:
            self.cfg = yaml.safe_load(f)
        self.state_dim = 7
        self.reset()

    # Thin feature adapter: expose v2 feature dict for a column and a batch for all columns
    def column_feature_row(self, col: str) -> Dict[str, Any]:
        """Return v2 feature row for a given column name from current dataset state."""
        try:
            from learning.state_features import column_features_v2
        except Exception:
            # Soft failure to avoid breaking env usage
            return {}
        return column_features_v2(self.df, col)

    def state_feature_rows(self) -> List[Dict[str, Any]]:
        """Return v2 feature rows for all columns in current dataset state."""
        try:
            from learning.state_features import column_features_v2, derive_dataset_features
        except Exception:
            return []
        rows = [column_features_v2(self.df, c) for c in list(self.df.columns)]
        return derive_dataset_features(rows)

    # ------------------------------------------------------------------
    def _feature_vec(self, metadata: Dict[str, Any], col: str) -> np.ndarray:
        col_meta = metadata["columns"][col]
        missing_pct = col_meta.get("missing_pct", 0.0)
        n_unique = col_meta.get("n_unique", 0)
        skew = col_meta.get("skew", 0.0)
        matrix = metadata.get("correlation_matrix", {})
        max_corr = 0.0
        for other, val in matrix.get(col, {}).items():
            if other == col or val is None:
                continue
            try:
                max_corr = max(max_corr, abs(float(val)))
            except Exception:
                continue
        feats = np.array(
            [
                missing_pct,
                n_unique,
                skew,
                max_corr,
                float(missing_pct > self.cfg.get("missing_threshold", 0)),
                float(n_unique == 1),
                float(abs(skew) > self.cfg.get("skew_threshold", 0)),
            ],
            dtype=np.float32,
        )
        return feats

    # ------------------------------------------------------------------
    def reset(self) -> np.ndarray:
        """Reset dataset and return the initial state vector."""
        self.df = self.original_df.copy()
        self.columns = list(self.df.columns)
        if self.target and self.target in self.columns:
            self.columns.remove(self.target)
        self.idx = 0
        if not self.columns:
            self.metadata = MetadataExtractor(self.df).extract()
            return np.zeros(self.state_dim, dtype=np.float32)
        self.metadata = MetadataExtractor(self.df).extract()
        return self._feature_vec(self.metadata, self.columns[self.idx])

    # ------------------------------------------------------------------
    def step(self, action_idx: int) -> Tuple[np.ndarray, float, bool, StepInfo]:
        """Apply an action and return (state, reward, done, info)."""
        action = ACTIONS[action_idx]
        col = self.columns[self.idx] if self.idx < len(self.columns) else None
        meta_before = self.metadata
        done = False
        reward = 0.0

        if action != "STOP" and col is not None:
            method = getattr(self.executor, action, None)
            if callable(method):
                try:
                    self.df = cast(pd.DataFrame, method(self.df, col))
                except Exception:
                    pass
            # Unknown actions are ignored gracefully but still advance to the
            # next column so that the episode can continue.
            if self.reward_type == "coverage":
                expected = self.expected.get(col)
                reward = 1.0 if expected == action else -self.alpha
            self.idx += 1
        else:
            done = True

        if self.idx >= len(self.columns):
            done = True

        self.metadata = MetadataExtractor(self.df).extract()
        if not done and self.idx < len(self.columns):
            next_state = self._feature_vec(self.metadata, self.columns[self.idx])
        else:
            next_state = np.zeros(self.state_dim, dtype=np.float32)

        if done and self.reward_type == "downstream" and self.target:
            from sklearn.ensemble import RandomForestClassifier
            from sklearn.model_selection import cross_val_score

            if self.target in self.df.columns:
                X = (
                    self.df.drop(columns=[self.target])
                    .select_dtypes(include=[np.number])
                    .fillna(0)
                )
                y = self.df[self.target]
                if not X.empty:
                    model = RandomForestClassifier(n_estimators=10, random_state=0)
                    reward = float(cross_val_score(model, X, y, cv=3).mean())

        info = StepInfo(action=action, column=col, metadata_before=meta_before, metadata_after=self.metadata)
        return next_state, reward, done, info
