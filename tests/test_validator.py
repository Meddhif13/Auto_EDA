import json
import yaml
from research.validate_actions import load_log, load_logs, load_truth


def test_load_log_and_truth(tmp_path):
    log_data = {
        "steps": [
            {"action": {"action": "drop_column", "column": "a"}}
        ]
    }
    log_path = tmp_path / "log.json"
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(log_data, f)

    truth_data = {
        "dataset_name": "demo",
        "expected_actions": [
            {"rule_id": "R1", "column": "a"}
        ]
    }
    truth_path = tmp_path / "truth.yaml"
    with open(truth_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(truth_data, f)

    assert load_log(str(log_path)) == [("drop_column", "a")]
    assert load_truth(str(truth_path)) == [("R1", "a")]


from research.validate_actions import compute_metrics


def test_compute_metrics():
    fired = [("drop_column", "a"), ("log_transform", "b")]
    expected = [("R1", "a"), ("R4", "b"), ("R2", "c")]
    metrics = compute_metrics(fired, expected)
    assert metrics["tp"] == [("drop_column", "a"), ("log_transform", "b")]
    assert metrics["fp"] == []
    assert metrics["fn"] == [("drop_column", "c")]
    assert abs(metrics["coverage"] - 2/3) < 1e-6
    assert metrics["over_fire"] == 0.0


def test_load_logs_glob(tmp_path):
    for i in range(2):
        log_data = {"steps": [{"action": {"action": "drop_column", "column": f"c{i}"}}]}
        p = tmp_path / f"log_{i}.json"
        with open(p, "w", encoding="utf-8") as f:
            json.dump(log_data, f)

    pattern = str(tmp_path / "log_*.json")
    loaded = load_logs(pattern)
    assert len(loaded) == 2

