import json, subprocess, sys, os, tempfile, shutil, base64, hashlib
from pathlib import Path

PY = sys.executable


def _write_minimal_dataset(tmp: Path):
    import pandas as pd
    df = pd.DataFrame({
        'a': [1,2,3,4,5,6],
        'b': [0,1,0,1,0,1],
        'label': [0,1,0,1,0,1]
    })
    train = tmp / 'learning' / 'data'
    train.mkdir(parents=True, exist_ok=True)
    # simple split 4 train 2 val
    df.iloc[:4].to_csv(train / 'train.csv', index=False)
    df.iloc[4:].to_csv(train / 'val.csv', index=False)
    return train / 'train.csv', train / 'val.csv'


def test_sidecar_signature_and_tamper(monkeypatch, tmp_path):
    # Copy generate_signing_key script & invoke to create keys
    proj_root = Path('.')
    priv = proj_root / 'metadata' / 'sidecar_signing_private_key.pem'
    pub = proj_root / 'metadata' / 'sidecar_signing_public_key.pem'
    # ensure clean
    if priv.exists(): priv.unlink()
    if pub.exists(): pub.unlink()
    subprocess.check_call([PY, 'scripts/generate_signing_key.py'])
    assert pub.exists()

    train_csv, val_csv = _write_minimal_dataset(tmp_path)
    model_out = tmp_path / 'learning' / 'models' / 'm.pkl'
    metrics_out = tmp_path / 'learning' / 'models' / 'm.metrics.json'
    sidecar = tmp_path / 'learning' / 'models' / 'm.sidecar.json'

    # run training producing sidecar (signature auto if keys present)
    subprocess.check_call([PY, 'learning/model.py', '--train', str(train_csv), '--val', str(val_csv), '--model-out', str(model_out), '--metrics-out', str(metrics_out), '--sidecar-out', str(sidecar)])
    sc = json.loads(sidecar.read_text(encoding='utf-8'))
    assert 'signature' in sc and isinstance(sc['signature'], str)

    # validate passes
    subprocess.check_call([PY, 'scripts/validate_sidecar.py', '--sidecar', str(sidecar)])

    # Tamper: modify val_accuracy -> signature should fail validator (non-zero)
    sc_tampered = dict(sc)
    sc_tampered['metrics']['val_accuracy'] = 999.0
    sidecar.write_text(json.dumps(sc_tampered, sort_keys=True, indent=2), encoding='utf-8')
    proc = subprocess.run([PY, 'scripts/validate_sidecar.py', '--sidecar', str(sidecar)], capture_output=True, text=True)
    assert proc.returncode != 0
    assert 'VALIDATION_ERROR' in proc.stderr


def test_drift_monitor_smoke(tmp_path):
    import pandas as pd
    df = pd.DataFrame({
        'x': [1,2,3,4,5,6,7,8],
        'y': ['a','b','a','b','a','b','a','b'],
        'label': [0,1,0,1,0,1,0,1]
    })
    csv = tmp_path / 'sample.csv'
    df.to_csv(csv, index=False)
    out_dir = tmp_path / 'reports' / 'drift'
    proc = subprocess.run([PY, 'scripts/drift_monitor.py', '--csv', str(csv), '--out-dir', str(out_dir)], capture_output=True, text=True)
    assert proc.returncode == 0
    payload = json.loads(proc.stdout)
    report_path = Path(payload['report'])
    assert report_path.exists()
    content = json.loads(report_path.read_text(encoding='utf-8'))
    assert 'distribution_hash' in content and len(content['distribution_hash']) == 64
    # Basic stability: recompute summary hash directly
    import json as _j, hashlib as _h
    summary_hash = _h.sha256(_j.dumps(content['summary'], sort_keys=True, separators=(',', ':')).encode('utf-8')).hexdigest()
    assert summary_hash == content['distribution_hash']


# Append new test at bottom for drift comparison & alert

def test_drift_monitor_comparison_alert(tmp_path):
    import pandas as pd
    # Baseline dataset
    df1 = pd.DataFrame({'x':[1,2,3,4],'y':['a','a','b','b'],'label':[0,1,0,1]})
    csv1 = tmp_path / 'd1.csv'
    df1.to_csv(csv1, index=False)
    out_dir = tmp_path / 'reports' / 'drift'
    # First run (no comparison)
    p1 = subprocess.run([PY, 'scripts/drift_monitor.py', '--csv', str(csv1), '--out-dir', str(out_dir)], capture_output=True, text=True)
    assert p1.returncode == 0
    # Modified dataset with mean shift on x
    df2 = pd.DataFrame({'x':[101,102,103,104],'y':['a','a','b','b'],'label':[0,1,0,1]})
    csv2 = tmp_path / 'd2.csv'
    df2.to_csv(csv2, index=False)
    # Run with comparison + low threshold to trigger alert
    p2 = subprocess.run([PY, 'scripts/drift_monitor.py', '--csv', str(csv2), '--out-dir', str(out_dir), '--compare-latest', '--mean-shift-threshold', '1.0', '--fail-on-alert'], capture_output=True, text=True)
    assert p2.returncode == 5  # alert exit code
    payload = json.loads(p2.stdout)
    assert payload['alerts'] >= 1
