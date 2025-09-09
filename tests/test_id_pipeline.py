import os

from research.run_pipeline import run
from research.validate_actions import load_log, load_truth, compute_metrics


def test_demo_id_pipeline():
    log_path = run('stress_data/demo_id.csv')
    metrics = compute_metrics(load_log(log_path), load_truth('ground_truth_templates/example_id.yaml'))
    os.remove(log_path)
    assert metrics['coverage'] == 1.0
