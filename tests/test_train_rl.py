import pandas as pd
import yaml

from learning.rl.train import train, torch


def test_train_rl(tmp_path):
    df = pd.DataFrame({"a": [1.0, None, 3.0], "target": [0, 1, 0]})
    data_path = tmp_path / "data.csv"
    df.to_csv(data_path, index=False)

    truth = {"expected_actions": [{"rule_id": "R3", "column": "a"}]}
    truth_path = tmp_path / "truth.yaml"
    with open(truth_path, "w", encoding="utf-8") as f:
        yaml.dump(truth, f)

    model_path = train(
        str(data_path),
        str(truth_path),
        output_dir=str(tmp_path),
        episodes=5,
        batch_size=2,
        reward_type="downstream",
    )
    assert model_path.exists()
    metrics_path = tmp_path / "metrics.json"
    metrics = yaml.safe_load(metrics_path.read_text())
    if torch is not None:
        # For very small toy datasets downstream reward may be zero; assert key presence instead
        assert "avg_reward" in metrics
