# EDA Rules Catalog
_Generated on 2025-08-04 19:05 UTC_

| Rule ID | Trigger | Action | Rationale |
| --- | --- | --- | --- |
| R1 | missing_pct > 0.3 | `drop_column` | Drop columns with too many missing values. |
| R2 | n_unique == 1 | `drop_column` | Drop columns with a single unique value. |
| R3 | 0 < missing_pct <= 0.3 | `impute_missing` | Impute missing values with median/mode based on column type. |
| R4 | |skew| > 1.0 | `log_transform` | Apply log1p transform to reduce skew. |
| R5 | q1 and q3 available | `remove_outliers` | Remove outliers outside IQR * 1.5 range. |
| R6 | correlation > 0.95 | `drop_column` | Drop one of a pair of highly correlated features. |
| R7 | n_unique <= 10 | `encode_one_hot` | One-hot encode categorical features with manageable cardinality. |
| R8 | scale_numeric == True | `scale_standard` | Standard scale numeric features when enabled. |
| R9 | semantic_type == 'categorical_code' and 0 < missing_pct <= 0.3 | `impute_mode` | Impute categorical codes using mode (mixed-type imputation). |
| R10 | outliers beyond IQR*3.0 | `scale_robust` | Use robust scaling when strong outliers are present. |
| R11 | |skew| > 1.0 and kurtosis > 3.0 | `yeo_johnson_transform` | Apply Yeo-Johnson transform to highly skewed/kurtotic features. |
| R12 | numeric & 0 < missing_pct <= 0.3 | `impute_missing` | Use mean if |skew| <= 1.0, else median. |
| R13 | categorical missing | `impute_mode` | Impute categorical features with most frequent value. |
| R14 | any missing | `add_indicator` | Add <col>_missing flag preserving original missingness. |
| R15 | unique_ratio >= 0.95 | `drop_column` | Drop ID-like columns with high uniqueness ratio. |
