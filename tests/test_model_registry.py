import json, tempfile, os, sys
from pathlib import Path
import pytest


def _setup_files(tmp: Path):
    # Minimal config YAML
    (tmp / "config").mkdir()
    cfg = tmp / "config" / "eda_rules.yaml"
    cfg.write_text("version: '1.6.0'\n", encoding="utf-8")
    # Metrics 1
    (tmp / "learning" / "models").mkdir(parents=True)
    metrics1 = tmp / "learning" / "models" / "m1.metrics.json"
    metrics1.write_text(json.dumps({
        "val_accuracy": 0.9,
        "feature_schema_hash": "hashA"
    }), encoding="utf-8")
    # Model artifact 1
    model1 = tmp / "learning" / "models" / "m1.pkl"
    model1.write_bytes(b"dummy-model-1")
    # Metrics 2
    metrics2 = tmp / "learning" / "models" / "m2.metrics.json"
    metrics2.write_text(json.dumps({
        "val_accuracy": 0.91,
        "feature_schema_hash": "hashA"
    }), encoding="utf-8")
    # Model artifact 2
    model2 = tmp / "learning" / "models" / "m2.pkl"
    model2.write_bytes(b"dummy-model-2")
    return cfg, model1, metrics1, model2, metrics2


def test_model_registry_chain_and_tamper(monkeypatch):
    # Import the module after creating temp environment
    from scripts import register_model
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        (td_path / "metadata").mkdir()
        registry_path = td_path / "metadata" / "model_registry.json"
        registry_path.write_text("[]", encoding="utf-8")
        # Redirect registry path inside module
        monkeypatch.setattr(register_model, "REGISTRY_PATH", registry_path)
        cfg, model1, metrics1, model2, metrics2 = _setup_files(td_path)

        # First registration
        entry1 = register_model.register(str(model1), str(metrics1), str(cfg))
        data = json.loads(registry_path.read_text(encoding="utf-8"))
        assert len(data) == 1
        assert data[0]["prev_entry_hash"] is None
        assert data[0]["entry_hash"] == entry1["entry_hash"]

        # Second registration
        entry2 = register_model.register(str(model2), str(metrics2), str(cfg))
        data2 = json.loads(registry_path.read_text(encoding="utf-8"))
        assert len(data2) == 2
        assert data2[1]["prev_entry_hash"] == entry1["entry_hash"]
        assert data2[1]["entry_hash"] == entry2["entry_hash"]

        # Tamper: modify first entry hash so chain breaks, then try a third registration
        tampered = data2
        tampered[0]["entry_hash"] = "deadbeef" * 8  # 64 hex chars but different
        registry_path.write_text(json.dumps(tampered, indent=2), encoding="utf-8")
        model3 = td_path / "learning" / "models" / "m3.pkl"
        metrics3 = td_path / "learning" / "models" / "m3.metrics.json"
        model3.write_bytes(b"dummy-model-3")
        metrics3.write_text(json.dumps({
            "val_accuracy": 0.92,
            "feature_schema_hash": "hashA"
        }), encoding="utf-8")
        with pytest.raises(SystemExit) as exc:
            register_model.register(str(model3), str(metrics3), str(cfg))
        assert "Broken chain" in str(exc.value)
