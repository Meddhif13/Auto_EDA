"""Utilities to generate a Markdown catalogue of EDA rules.

This script reads the rule thresholds from ``config/eda_rules.yaml`` and
produces a Markdown table describing the rule identifiers, trigger
conditions and corresponding actions.  A timestamp is embedded at the top of
the generated document to make it clear when the catalogue was last
refreshed.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Tuple

import yaml

RULES_INFO: Iterable[Tuple[str, str, str, str]] = (
    (
        "R1",
        "missing_pct > {missing_threshold}",
        "drop_column",
        "Drop columns with too many missing values.",
    ),
    (
        "R2",
        "n_unique == 1",
        "drop_column",
        "Drop columns with a single unique value.",
    ),
    (
        "R3",
        "0 < missing_pct <= {missing_threshold}",
        "impute_missing",
        "Impute missing values with median/mode based on column type.",
    ),
    (
        "R4",
        "|skew| > {skew_threshold}",
        "log_transform",
        "Apply log1p transform to reduce skew.",
    ),
    (
        "R5",
        "q1 and q3 available",
        "remove_outliers",
        "Remove outliers outside IQR * {iqr_multiplier} range.",
    ),
    (
        "R6",
        "correlation > {correlation_threshold}",
        "drop_column",
        "Drop one of a pair of highly correlated features.",
    ),
    (
        "R7",
        "n_unique <= {max_categorical_cardinality}",
        "encode_one_hot",
        "One-hot encode categorical features with manageable cardinality.",
    ),
    (
        "R8",
        "scale_numeric == True",
        "scale_standard",
        "Standard scale numeric features when enabled.",
    ),
    (
        "R9",
        "semantic_type == 'categorical_code' and 0 < missing_pct <= {missing_threshold}",
        "impute_mode",
        "Impute categorical codes using mode (mixed-type imputation).",
    ),
    (
        "R10",
        "outliers beyond IQR*{robust_scale_outlier_threshold}",
        "scale_robust",
        "Use robust scaling when strong outliers are present.",
    ),
    (
        "R11",
        "|skew| > {skew_threshold} and kurtosis > {kurtosis_threshold}",
        "yeo_johnson_transform",
        "Apply Yeo-Johnson transform to highly skewed/kurtotic features.",
    ),
    (
        "R12",
        "numeric & 0 < missing_pct <= {missing_threshold}",
        "impute_missing",
        "Use mean if |skew| <= {R12[skew_threshold]}, else median.",
    ),
    (
        "R13",
        "categorical missing",
        "impute_mode",
        "Impute categorical features with most frequent value.",
    ),
    (
        "R14",
        "any missing",
        "add_indicator",
        "Add <col>_missing flag preserving original missingness.",
    ),
    (
        "R15",
        "unique_ratio >= {R15[uniqueness_threshold]}",
        "drop_column",
        "Drop ID-like columns with high uniqueness ratio.",
    ),
)


def generate_catalog(
    config_path: str = "config/eda_rules.yaml",
    output_path: str = "research/rules_catalog.md",
    timestamp: datetime | None = None,
) -> None:
    """Create a Markdown catalogue describing the rule heuristics.

    Parameters
    ----------
    config_path:
        Path to the YAML configuration file containing rule thresholds.
    output_path:
        Destination path for the generated Markdown file.
    timestamp:
        Optional timestamp used in the header.  If ``None`` (default) the
        current UTC time is used.  Supplying a fixed timestamp is useful for
        deterministic unit tests.
    """

    if timestamp is None:
        timestamp = datetime.now(timezone.utc)

    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    lines = [
        "# EDA Rules Catalog",
        f"_Generated on {timestamp:%Y-%m-%d %H:%M UTC}_",
        "",
        "| Rule ID | Trigger | Action | Rationale |",
        "| --- | --- | --- | --- |",
    ]
    for rid, trigger_tpl, action, rationale in RULES_INFO:
        trigger = trigger_tpl.format(**cfg)
        rationale_filled = rationale.format(**cfg)
        lines.append(f"| {rid} | {trigger} | `{action}` | {rationale_filled} |")

    Path(output_path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    generate_catalog()


if __name__ == "__main__":
    main()
