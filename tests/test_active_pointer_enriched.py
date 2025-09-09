import json, tempfile, sys
from pathlib import Path


def _prep(tmp: Path):
    (tmp / 'config').mkdir()
    cfg = tmp / 'config' / 'eda_rules.yaml'
    cfg.write_text("version: '1.6.0'\n", encoding='utf-8')
    (tmp / 'learning' / 'models').mkdir(parents=True)
    model = tmp / 'learning' / 'models' / 'm.pkl'
    model.write_bytes(b'dummy')
    metrics = tmp / 'learning' / 'models' / 'm.metrics.json'
    metrics.write_text(json.dumps({
        'val_accuracy': 0.95,
        'feature_schema_hash': 'abc'
    }), encoding='utf-8')
    # Minimal sidecar
    sidecar = tmp / 'learning' / 'models' / 'm.sidecar.json'
    sidecar.write_text(json.dumps({
        'model_path': str(model),
        'metrics_path': str(metrics),
        'feature_schema_hash': 'abc',
        'metrics': {'val_accuracy': 0.95},
        'sidecar_hash': 'deadbeef'
    }), encoding='utf-8')
    return cfg, model, metrics, sidecar


def test_active_pointer_enriched(monkeypatch):
    from scripts import register_model
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        (td_path / 'metadata').mkdir()
        monkeypatch.setattr(register_model, 'REGISTRY_PATH', td_path / 'metadata' / 'model_registry.json')
        monkeypatch.setattr(register_model, 'ACTIVE_POINTER_PATH', td_path / 'metadata' / 'active_model.json')
        (td_path / 'metadata' / 'model_registry.json').write_text('[]', encoding='utf-8')
        cfg, model, metrics, sidecar = _prep(td_path)
        entry = register_model.register(str(model), str(metrics), str(cfg), sidecar_path=str(sidecar), activate=True)
        # Load pointer
        pointer_path = td_path / 'metadata' / 'active_model.json'
        assert pointer_path.exists()
        pointer = json.loads(pointer_path.read_text(encoding='utf-8'))
        assert pointer['active_model_id'] == entry['model_id']
        assert pointer['model_path'] == entry['model_path']
        assert pointer['metrics_path'] == entry['metrics_path']
        assert pointer['sidecar_path'] == entry['sidecar_path']
        assert pointer['sidecar_hash'] == entry['sidecar_hash']
        assert 'updated_utc' in pointer