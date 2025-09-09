import json
import numpy as np
import pandas as pd
import joblib
import yaml

from metadata.metadata_extractor import MetadataExtractor
from research.run_pipeline_bc import run, _row_from_metadata
from worker.action_executor import ActionExecutor


class DummyModel:
    classes_ = np.array(["yeo_johnson_transform::a"])

    def predict_proba(self, X):  # pragma: no cover - trivial
        return np.array([[1.0]])


class RobustModel:
    classes_ = np.array(["scale_robust::a"])

    def predict_proba(self, X):  # pragma: no cover - trivial
        return np.array([[1.0]])


def test_pipeline_bc_yeo_johnson(tmp_path):
    df = pd.DataFrame({"a": [1.0, 1.0, 1.0, 1000.0]})
    csv_path = tmp_path / "data.csv"
    df.to_csv(csv_path, index=False)

    with open("config/eda_rules.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    meta = MetadataExtractor(df).extract()
    row = _row_from_metadata(meta, "a", cfg)
    feats = pd.get_dummies(pd.DataFrame([row]), columns=["column", "dtype"], drop_first=False)
    feat_cols = list(feats.columns)

    payload = {"model": DummyModel(), "columns": feat_cols}
    model_path = tmp_path / "model.joblib"
    joblib.dump(payload, model_path)

    log_path = run(str(csv_path), str(model_path), max_steps=1)
    with open(log_path, "r", encoding="utf-8") as f:
        log = json.load(f)
    action = log["steps"][0]["action"]["action"]
    assert action == "yeo_johnson_transform"


def test_pipeline_bc_robust_scale(tmp_path):
    df = pd.DataFrame({"a": [1.0, 100.0, 2.0]})
    csv_path = tmp_path / "data.csv"
    df.to_csv(csv_path, index=False)

    with open("config/eda_rules.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    meta = MetadataExtractor(df).extract()
    row = _row_from_metadata(meta, "a", cfg)
    feats = pd.get_dummies(pd.DataFrame([row]), columns=["column", "dtype"], drop_first=False)
    feat_cols = list(feats.columns)

    payload = {"model": RobustModel(), "columns": feat_cols}
    model_path = tmp_path / "model.joblib"
    joblib.dump(payload, model_path)

    log_path = run(str(csv_path), str(model_path), max_steps=1)
    with open(log_path, "r", encoding="utf-8") as f:
        log = json.load(f)
    action = log["steps"][0]["action"]["action"]
    assert action == "scale_robust"
    after = log["steps"][0]["metadata_after"]["columns"]["a"]
    expected_df = ActionExecutor().scale_robust(df, "a")
    assert abs(after["median"] - expected_df["a"].median()) < 1e-6
