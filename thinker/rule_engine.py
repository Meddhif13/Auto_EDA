# thinker/rule_engine.py

"""Rule-based planner selecting EDA actions.

The engine inspects column-level metadata produced by
``metadata.metadata_extractor.MetadataExtractor`` and emits a sequence of
atomic preprocessing actions.  The implementation is intentionally
light-weight; rules are defined via simple heuristics whose thresholds are
loaded from ``config/eda_rules.yaml``.  This module now understands
``semantic_type`` annotations and includes additional rules for robust
scaling and Yeo–Johnson transforms.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import yaml
from metadata.calibrator import ThresholdCalibrator
from thinker.plugin_loader import load_plugins, apply_plugins  # user-rule plugins


class ThinkerRuleEngine:
    """Heuristic rule engine for AutoEDA."""

    def __init__(self, config_path: str = "config/eda_rules.yaml") -> None:
        self.config_path = Path(config_path)
        self._load()

    def _load(self) -> None:
        with self.config_path.open("r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        self.version = str(cfg.get("version", "0.0.0"))
        self.rules = cfg

    # ------------------------------------------------------------------
    def decide(self, metadata: dict) -> List[Dict[str, Any]]:
        """Return a list of action dictionaries based on ``metadata``.

        Adds:
        - Threshold calibration (context-aware nudges) recorded in an
          initial synthetic action with type "calibration_info".
        - R14 missing indicator emission for columns that are imputed.
        - Rationale strings explaining each fired action's trigger.
        """

        stats = metadata.get("columns", {})
        corr = metadata.get("correlation_matrix", {})

        calibrator = ThresholdCalibrator(self.rules)
        cfg = calibrator.calibrate(metadata)

        miss_th = cfg["missing_threshold"]
        skew_th = cfg["skew_threshold"]
        iqr_mult = cfg["iqr_multiplier"]
        corr_th = cfg["correlation_threshold"]
        cat_card_th = cfg.get("max_categorical_cardinality", 10)
        scale_numeric = cfg.get("scale_numeric", False)
        robust_out_th = cfg.get("robust_scale_outlier_threshold", 3.0)
        kurt_th = cfg.get("kurtosis_threshold", 3.0)

        actions: List[Dict[str, Any]] = []
        if calibrator.adjustments:
            actions.append({"action": "calibration_info", "params": calibrator.adjustments})

        dropped: set[str] = set()
        imputed_cols: set[str] = set()

        # R15 identifier-like columns
        r15_cfg = self.rules.get("R15", {})
        if r15_cfg.get("enabled", True):
            uniq_th = r15_cfg.get("uniqueness_threshold", 0.95)
            num_rows = metadata.get("num_rows", 0) or 0
            for col, s in stats.items():
                if col in dropped:
                    continue
                n_unique = s.get("n_unique")
                miss_pct = s.get("missing_pct", 0.0)
                dtype = s.get("dtype", "")
                if not n_unique or not num_rows or miss_pct >= 1.0:
                    continue
                non_null = int(round(num_rows * (1 - miss_pct)))
                if not non_null:
                    continue
                ratio = n_unique / non_null
                name_lower = col.lower()
                name_hint = any(k in name_lower for k in ("id", "identifier", "ticket", "number", "no"))
                if (dtype.startswith("int") or dtype.startswith("object")) and ratio >= uniq_th and name_hint:
                    actions.append({
                        "action": "drop_column",
                        "column": col,
                        "rationale": f"R15 uniqueness ratio={ratio:.2f}>={uniq_th}; name hint; n_unique={n_unique}/non_null={non_null}",
                    })
                    dropped.add(col)

        # Drop rules
        for col, s in stats.items():
            if col in dropped:
                continue
            missing = s.get("missing_pct", 0.0)
            if missing > miss_th or s.get("n_unique") == 1:
                rationale = []
                if missing > miss_th:
                    rationale.append(f"missing_pct={missing:.2f}>{miss_th:.2f}")
                if s.get("n_unique") == 1:
                    rationale.append("single unique value")
                actions.append({"action": "drop_column", "column": col, "rationale": "; ".join(rationale)})
                dropped.add(col)

        # Imputation
        for col, s in stats.items():
            if col in dropped:
                continue
            missing = s.get("missing_pct", 0.0)
            if 0 < missing <= miss_th:
                semantic = s.get("semantic_type", "")
                dtype = s.get("dtype", "")
                if semantic == "categorical_code":
                    actions.append({"action": "impute_mode", "column": col, "rationale": f"missing_pct={missing:.2f} within threshold; semantic=categorical_code"})
                    imputed_cols.add(col)
                else:
                    strategy = "median" if dtype.startswith("int") or dtype.startswith("float") else "mode"
                    actions.append({"action": "impute_missing", "column": col, "params": {"strategy": strategy}, "rationale": f"missing_pct={missing:.2f} within threshold; strategy={strategy}"})
                    imputed_cols.add(col)

        # Transforms / Outliers
        for col, s in stats.items():
            if col in dropped:
                continue
            semantic = s.get("semantic_type", "")
            if semantic in ("categorical_code", "bool"):
                continue
            skew_val = s.get("skew")
            kurt_val = s.get("kurtosis")
            n_unique = s.get("n_unique", 0)
            if (
                skew_val is not None
                and kurt_val is not None
                and abs(skew_val) > skew_th
                and kurt_val > kurt_th
                and s.get("min", 0) >= 0
                and n_unique > cfg.get("max_ordinal_unique", 10)
            ):
                actions.append({"action": "yeo_johnson_transform", "column": col, "rationale": f"|skew|={abs(skew_val):.2f}>{skew_th}; kurtosis={kurt_val:.2f}>{kurt_th}; min>=0"})
            elif skew_val is not None and abs(skew_val) > skew_th:
                actions.append({"action": "log_transform", "column": col, "params": {"fn": "log1p"}, "rationale": f"|skew|={abs(skew_val):.2f}>{skew_th}"})

            if s.get("q1") is not None and s.get("q3") is not None:
                actions.append({
                    "action": "remove_outliers",
                    "column": col,
                    "params": {"method": "iqr_clip", "multiplier": iqr_mult},
                })

        # Encoding
        for col, s in stats.items():
            if col in dropped:
                continue
            semantic = s.get("semantic_type", "")
            dtype = s.get("dtype", "")
            if (
                semantic == "categorical_code"
                or dtype.startswith("object")
                or dtype.startswith("category")
                or dtype == "bool"
            ):
                n_unique = s.get("n_unique")
                if n_unique is not None and 1 < n_unique <= cat_card_th:
                    actions.append({"action": "encode_one_hot", "column": col, "rationale": f"1 < n_unique={n_unique} <= {cat_card_th}"})

        # Scaling
        for col, s in stats.items():
            if col in dropped:
                continue
            semantic = s.get("semantic_type", "")
            dtype = s.get("dtype", "")
            if semantic != "categorical_code" and scale_numeric and (dtype.startswith("int") or dtype.startswith("float")):
                has_outliers = False
                if s.get("q1") is not None and s.get("q3") is not None:
                    iqr = s["q3"] - s["q1"]
                    low = s["q1"] - robust_out_th * iqr
                    high = s["q3"] + robust_out_th * iqr
                    mn = s.get("min")
                    mx = s.get("max")
                    if mn is not None and mx is not None:
                        has_outliers = mn < low or mx > high
                if has_outliers and s.get("n_unique", 0) > cat_card_th:
                    actions.append({"action": "scale_robust", "column": col, "rationale": f"outliers beyond robust threshold ({robust_out_th})"})
                else:
                    actions.append({"action": "scale_standard", "column": col, "rationale": "no strong outliers or low uniqueness"})

        # Correlation
        seen: set[str] = set()
        for c1, row in corr.items():
            # skip synthetic or non-dict entries
            if not isinstance(row, dict):
                continue
            if c1.startswith("__"):
                continue
            for c2, val in row.items():
                if not isinstance(c2, str):
                    continue
                if c2.startswith("__"):
                    continue
                try:
                    fval = float(val)
                except Exception:
                    continue
                if c1 >= c2:
                    continue
                if fval > corr_th:
                    if c2 not in dropped and c2 not in seen and c1 not in dropped:
                        actions.append({"action": "drop_column", "column": c2, "rationale": f"corr({c1},{c2})={fval:.2f}>{corr_th}"})
                        seen.add(c2)

        # Missing indicators after imputations
        for col in sorted(imputed_cols):
            actions.append({"action": "add_indicator", "column": f"{col}_missing", "params": {"source": col}, "rationale": "R14: indicator for imputed column"})

        # Optional user-defined rules (plugins)
        try:
            ur_cfg = (self.rules.get("user_rules") or {})
            if bool(ur_cfg.get("enabled", False)):
                specs = ur_cfg.get("plugins") or []
                strict = bool(ur_cfg.get("strict", False))
                plugins = load_plugins(specs, strict=strict)
                if plugins:
                    user_actions = apply_plugins(plugins, metadata, cfg, actions, strict=strict)
                    # Append user actions at the end to preserve core rule order.
                    actions.extend(user_actions)
        except Exception:
            # Fully optional; never break core rules on plugin errors
            pass

        return actions

