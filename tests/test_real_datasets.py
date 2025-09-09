import os, pytest
from research.run_pipeline import run
from research.validate_actions import load_log, load_truth, compute_metrics


def _run_and_validate(csv_path: str, truth_path: str):
    log_path = run(csv_path)
    metrics = compute_metrics(load_log(log_path), load_truth(truth_path))
    os.remove(log_path)
    return metrics


def test_titanic_real():
    metrics = _run_and_validate('stress_data/real/titanic.csv',
                                'ground_truth_templates/real/titanic.yaml')
    assert metrics['coverage'] >= 0.5


def test_ames_real():
    # Gracefully skip if Ames dataset not present in repository snapshot
    if not os.path.exists('stress_data/real/ames.csv') or not os.path.exists('ground_truth_templates/real/ames.yaml'):
        pytest.skip("Ames dataset or truth YAML not present")
    metrics = _run_and_validate('stress_data/real/ames.csv',
                                'ground_truth_templates/real/ames.yaml')
    assert metrics['coverage'] >= 0.05


def test_telco_real():
    metrics = _run_and_validate('stress_data/real/telco.csv',
                                'ground_truth_templates/real/telco.yaml')
    assert metrics['coverage'] >= 0.5
