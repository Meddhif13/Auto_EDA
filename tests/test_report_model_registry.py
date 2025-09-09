import json, tempfile, os
from pathlib import Path
from reports import generate_report as gr


def test_report_includes_model_registry_section(tmp_path):
    # Minimal log
    log_path = tmp_path / 'log.json'
    log_path.write_text(json.dumps({
        "session_id": "sess_test",
        "rule_version": "1.6.0",
        "steps": [
            {"step": 0, "action": {"action": "calibration_info"}},
            {"step": 1, "action": {"action": "impute_missing", "column": "A", "source": "rule", "rationale": "test"}}
        ]
    }), encoding='utf-8')

    # Registry with one entry
    registry_path = tmp_path / 'model_registry.json'
    registry_path.write_text(json.dumps([{
        "model_id": "mdl_dummy_12345678",
        "entry_hash": "abc123",
        "prev_entry_hash": None,
        "val_accuracy": 0.9,
        "feature_schema_hash": "f"*64,
        "config_hash": "c"*64,
        "corpus_hash": "d"*64,
        "threshold_map_hash": "e"*64
    }]), encoding='utf-8')

    result = gr.generate(str(log_path), model_registry=str(registry_path), model_id="mdl_dummy_12345678")
    md = result['markdown']
    assert '## Model Registry' in md
    assert 'mdl_dummy_12345678' in md
    assert result['model_registry_entry'] is not None