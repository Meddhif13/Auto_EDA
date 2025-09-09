import json
from pathlib import Path

import pandas as pd

from learning.dataset import build_dataset, save_splits


def _make_log(path: Path) -> None:
    step = {
        "metadata_before": {
            "columns": {
                "a": {
                    "dtype": "float64",
                    "missing_pct": 0.0,
                    "n_unique": 3,
                    "skew": 0.0,
                },
                "b": {
                    "dtype": "float64",
                    "missing_pct": 0.5,
                    "n_unique": 1,
                    "skew": 0.0,
                },
            },
            "correlation_matrix": {},
        },
        "action": {"action": "drop_column", "column": "b"},
    }
    log = {"steps": [step, step, step, step]}
    path.write_text(json.dumps(log), encoding="utf-8")


def test_build_and_save_dataset(tmp_path: Path) -> None:
    log_path = tmp_path / "log.json"
    _make_log(log_path)
    df = build_dataset([str(log_path)])
    assert "label" in df.columns
    assert "drop_column::b" in df["label"].values

    out_dir = tmp_path / "data"
    save_splits(df, str(out_dir))
    train = pd.read_csv(out_dir / "train.csv")
    assert "label" in train.columns
    assert "action" not in train.columns


def test_unique_ratio_flag(tmp_path: Path) -> None:
    step = {
        "metadata_before": {
            "num_rows": 100,
            "columns": {
                "id": {"dtype": "int64", "missing_pct": 0.0, "n_unique": 100, "skew": 0.0},
            },
            "correlation_matrix": {},
        },
        "action": {"action": "drop_column", "column": "id"},
    }
    log = {"steps": [step]}
    log_path = tmp_path / "log.json"
    log_path.write_text(json.dumps(log), encoding="utf-8")
    df = build_dataset([str(log_path)])
    assert "unique_ratio_ge_thresh" in df.columns
    assert df["unique_ratio_ge_thresh"].iloc[0] == 1.0
