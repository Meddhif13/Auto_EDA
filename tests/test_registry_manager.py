import json, tempfile, sys, subprocess, os
from pathlib import Path


def test_registry_activate_and_rollback(tmp_path, monkeypatch):
    # Prepare environment
    (tmp_path / 'metadata').mkdir()
    (tmp_path / 'learning' / 'models').mkdir(parents=True)
    cfg = tmp_path / 'config.yaml'
    cfg.write_text("version: '1.0.0'\n", encoding='utf-8')
    # Create fake models + metrics
    for i, acc in enumerate([0.80, 0.83, 0.85]):
        mp = tmp_path / 'learning' / 'models' / f'm{i}.pkl'
        mp.write_bytes(f'model-{i}'.encode())
        metrics = tmp_path / 'learning' / 'models' / f'm{i}.metrics.json'
        metrics.write_text(json.dumps({"val_accuracy": acc, "feature_schema_hash": "h"*64}), encoding='utf-8')
    # Copy register script into temp dir for isolation
    reg_src = Path('scripts/register_model.py').read_text(encoding='utf-8')
    mgr_src = Path('scripts/registry_manager.py').read_text(encoding='utf-8')
    (tmp_path / 'scripts').mkdir()
    (tmp_path / 'scripts' / 'register_model.py').write_text(reg_src, encoding='utf-8')
    (tmp_path / 'scripts' / 'registry_manager.py').write_text(mgr_src, encoding='utf-8')

    prev = Path.cwd()
    # Register three models
    env = dict(**os.environ, PYTHONPATH=str(prev))
    for i in range(3):
        cmd = [sys.executable, 'scripts/register_model.py', '--model-path', f'learning/models/m{i}.pkl', '--metrics-path', f'learning/models/m{i}.metrics.json', '--config', str(cfg)]
        if i == 2:
            cmd.append('--activate')
        else:
            cmd += ['--notes', 'note']
        subprocess.run(cmd, cwd=tmp_path, check=True, env=env)
    # List
    ls = subprocess.run([sys.executable, 'scripts/registry_manager.py', 'list'], cwd=tmp_path, capture_output=True, text=True, env=env)
    assert '* m2' in ls.stdout or '* mdl_' in ls.stdout  # active should be last registered with --activate
    # Rollback
    rb = subprocess.run([sys.executable, 'scripts/registry_manager.py', 'rollback'], cwd=tmp_path, capture_output=True, text=True, env=env)
    assert rb.returncode == 0
    active_ptr = json.loads((tmp_path / 'metadata' / 'active_model.json').read_text(encoding='utf-8'))
    assert active_ptr['active_model_id'] is not None
