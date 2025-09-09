import json
import numpy as np
import pandas as pd
import pytest

from learning.rl.env import ACTIONS
from research import run_pipeline_rl
from worker.action_executor import ActionExecutor


def test_pipeline_rl_yeo_johnson(tmp_path, monkeypatch):
    if run_pipeline_rl.torch is None:
        pytest.skip("torch not installed")

    df = pd.DataFrame({"a": [1.0, 1.0, 1.0, 1000.0]})
    csv_path = tmp_path / "data.csv"
    df.to_csv(csv_path, index=False)

    class DummyModel:
        def eval(self):
            return self

        def __call__(self, x):
            q = run_pipeline_rl.torch.zeros(len(ACTIONS))
            q[ACTIONS.index("yeo_johnson_transform")] = 1.0
            return q

    def fake_load_model(path, input_dim, output_dim):
        return DummyModel()

    monkeypatch.setattr(run_pipeline_rl, "load_model", fake_load_model)

    model_path = tmp_path / "model.pt"
    model_path.write_bytes(b"dummy")

    log_path = run_pipeline_rl.run(str(csv_path), str(model_path), max_steps=1)
    with open(log_path, "r", encoding="utf-8") as f:
        log = json.load(f)
    action = log["steps"][0]["action"]["action"]
    assert action == "yeo_johnson_transform"


def test_pipeline_rl_scale_robust(tmp_path, monkeypatch):
    if run_pipeline_rl.torch is None:
        pytest.skip("torch not installed")

    df = pd.DataFrame({"a": [1.0, 100.0, 2.0]})
    csv_path = tmp_path / "data.csv"
    df.to_csv(csv_path, index=False)

    class DummyModel:
        def eval(self):
            return self

        def __call__(self, x):
            q = run_pipeline_rl.torch.zeros(len(ACTIONS))
            q[ACTIONS.index("scale_robust")] = 1.0
            return q

    def fake_load_model(path, input_dim, output_dim):
        return DummyModel()

    monkeypatch.setattr(run_pipeline_rl, "load_model", fake_load_model)

    model_path = tmp_path / "model.pt"
    model_path.write_bytes(b"dummy")

    log_path = run_pipeline_rl.run(str(csv_path), str(model_path), max_steps=1)
    with open(log_path, "r", encoding="utf-8") as f:
        log = json.load(f)
    action = log["steps"][0]["action"]["action"]
    assert action == "scale_robust"
    after = log["steps"][0]["metadata_after"]["columns"]["a"]
    expected_df = ActionExecutor().scale_robust(df, "a")
    assert abs(after["median"] - expected_df["a"].median()) < 1e-6
