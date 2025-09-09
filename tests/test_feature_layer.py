import json
from pathlib import Path

from learning.dataset import build_dataset


def test_build_dataset_feature_layer(tmp_path):
    # Minimal synthetic log structure emulating existing logs
    log = {
        "steps": [
            {
                "action": {"action": "impute_missing", "column": "col_age"},
                "metadata_before": {
                    "num_rows": 100,
                    "num_columns": 5,
                    "columns": {
                        "col_age": {"missing_pct": 0.2, "n_unique": 50, "skew": 0.5, "dtype": "float64"}
                    },
                    "correlation_matrix": {"col_age": {}}
                }
            },
            {
                "action": {"action": "scale_standard", "column": "col_fare"},
                "metadata_before": {
                    "num_rows": 100,
                    "num_columns": 5,
                    "columns": {
                        "col_fare": {"missing_pct": 0.0, "n_unique": 80, "skew": 1.2, "dtype": "float64"}
                    },
                    "correlation_matrix": {"col_fare": {}}
                }
            }
        ]
    }

    log_path = tmp_path / "synthetic_log.json"
    log_path.write_text(json.dumps(log), encoding="utf-8")

    df = build_dataset([str(log_path)])
    # Expect new feature columns present
    assert "missing_pct" in df.columns
    assert "num_rows_log10" in df.columns or "column_col_age" in df.columns  # either path (new or legacy)
    assert len(df) == 2
    assert all(df["label"].str.contains("::"))
