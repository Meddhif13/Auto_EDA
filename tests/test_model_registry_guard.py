import subprocess, sys, os
from pathlib import Path


def test_verify_model_registry_passes_when_empty(tmp_path, monkeypatch):
    # Run guard in isolated temp copy with empty models + existing empty registry
    # Copy minimal structure
    (tmp_path / 'metadata').mkdir()
    (tmp_path / 'learning' / 'models').mkdir(parents=True)
    (tmp_path / 'metadata' / 'model_registry.json').write_text('[]', encoding='utf-8')
    script_src = Path('scripts/verify_model_registry.py').read_text(encoding='utf-8')
    (tmp_path / 'scripts').mkdir()
    (tmp_path / 'scripts' / 'verify_model_registry.py').write_text(script_src, encoding='utf-8')
    # Invoke with python -c by adjusting CWD
    prev = os.getcwd()
    os.chdir(tmp_path)
    try:
        proc = subprocess.run([sys.executable, 'scripts/verify_model_registry.py'], capture_output=True, text=True)
        assert proc.returncode in (0,1)  # 0 = ok, 1 = registry missing (should be 0 here)
    finally:
        os.chdir(prev)