import json
from pathlib import Path

import joblib
import pandas as pd

from learning.dataset import build_dataset, save_splits
from learning import model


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


def test_train_and_predict(tmp_path: Path) -> None:
    log_path = tmp_path / "log.json"
    _make_log(log_path)
    df = build_dataset([str(log_path)])
    out_dir = tmp_path / "data"
    save_splits(df, str(out_dir))

    model_path = tmp_path / "m.pkl"
    metrics_path = tmp_path / "metrics.json"
    acc = model.train(
        str(out_dir / "train.csv"),
        str(out_dir / "val.csv"),
        str(model_path),
        str(metrics_path),
    )
    assert model_path.exists()
    assert metrics_path.exists()
    assert acc >= 0.0

    payload = joblib.load(model_path)
    clf = payload["model"]
    train_df = pd.read_csv(out_dir / "train.csv")
    preds = clf.predict(train_df.drop(columns=["label"]))
    assert len(preds) == len(train_df)
