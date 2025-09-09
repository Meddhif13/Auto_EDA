import json
import yaml
from pathlib import Path


def _load_yaml_tokens(path: Path):
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    toks = [t for t in data.get("expected_actions", []) if isinstance(t, str)]
    return set(toks), len(toks)


def _load_session_tokens(path: Path):
    data = json.loads(path.read_text(encoding="utf-8"))
    toks = data.get("actions", [])
    return set(toks), len(toks)


def test_expert_sessions_align_with_yaml():
    root = Path(__file__).resolve().parents[1]
    pairs = [
        (root / "ground_truth_templates/real/titanic.yaml", root / "corpora/expert/sessions/titanic_v1.actions.json"),
        (root / "ground_truth_templates/real/telco.yaml", root / "corpora/expert/sessions/telco_v1.actions.json"),
    ]
    for yaml_path, sess_path in pairs:
        assert yaml_path.exists(), f"Missing YAML {yaml_path}"
        assert sess_path.exists(), f"Missing session {sess_path}"
        yaml_set, yaml_count = _load_yaml_tokens(yaml_path)
        sess_set, sess_count = _load_session_tokens(sess_path)
        assert yaml_set == sess_set, f"Token mismatch for {sess_path.name}: diff={yaml_set ^ sess_set}"
        assert yaml_count == sess_count, "Counts differ despite set equality"
