# Overview
Session: `eda_v1_2_1_20250817_171852`  
Ruleset: `1.2.1`  
Config Hash: `1b8a9980dd5a` (eda_rules.yaml)  
Total actions: 2

## Calibration
No calibration info.

## Action Timeline
| Step | Action | Column | Source | Conf | Original | Rationale |
|------|--------|--------|--------|------|----------|-----------|
| 1 | drop_column | a | rule |  |  |  |
| 2 | drop_column | b | rule |  |  |  |

## Source Breakdown
| Source | Count | % |
|--------|-------|---|
| rule | 2 | 100.0% |

## Threshold Snapshot
| Threshold | Base | Calibrated |
|-----------|------|------------|
| correlation_threshold | 0.95 |  |
| iqr_multiplier | 1.5 |  |
| kurtosis_threshold | 3.0 |  |
| missing_threshold | 0.3 |  |
| robust_scale_outlier_threshold | 3.0 |  |
| skew_threshold | 1.0 |  |

## Action Distribution
| Action | Count |
|--------|-------|
| drop_column | 2 |

## Override Statistics
Overrides: 0 / 2 (0.0%)  
Same-action confidences: 0

## Per-Column Metric Deltas
### a
| Metric | Old | New | Δ |
|--------|-----|-----|---|
| missing_pct | 0.3333333333333333 | None |  |
| skew | nan | None |  |
| n_unique | 2 | None |  |
