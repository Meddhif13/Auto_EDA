import json
from pathlib import Path

import yaml

from research.update_rules_from_feedback import update_rules_from_feedback


def test_update_rules_from_feedback(tmp_path):
    cfg = {"version": "1.0", "missing_threshold": 0.3}
    cfg_path = tmp_path / "eda.yaml"
    with cfg_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f)

    # create log and feedback
    log_dir = tmp_path / "logs"
    fb_dir = tmp_path / "feedback"
    log_dir.mkdir()
    fb_dir.mkdir()
    session_id = "s1"
    log = {
        "session_id": session_id,
        "steps": [
            {"step": 0, "action": {"action": "drop_column", "column": "a"}},
        ],
    }
    (log_dir / f"{session_id}.json").write_text(json.dumps(log), encoding="utf-8")
    fb = {"session_id": session_id, "feedback": [{"step": 0, "approved": False}]}
    (fb_dir / f"{session_id}.feedback.json").write_text(json.dumps(fb), encoding="utf-8")

    update_rules_from_feedback(str(cfg_path), str(fb_dir), str(log_dir))
    with cfg_path.open("r", encoding="utf-8") as f:
        new_cfg = yaml.safe_load(f)
    assert new_cfg["missing_threshold"] > 0.3

