import json
from pathlib import Path

import yaml

from research.update_rules_from_feedback import update_rules_from_feedback


CFG_PATH = Path("config/eda_rules.yaml")


def write_feedback(session: str, feedback_items, fb_dir: Path):
    fb_dir.mkdir(exist_ok=True, parents=True)
    path = fb_dir / f"{session}.feedback.json"
    path.write_text(json.dumps({"session_id": session, "feedback": feedback_items}), encoding="utf-8")
    return path


def write_log(session: str, actions, log_dir: Path):
    log_dir.mkdir(exist_ok=True, parents=True)
    steps = []
    for i, act in enumerate(actions, start=1):
        steps.append({"step": i, "action": act})
    path = log_dir / f"{session}.json"
    path.write_text(json.dumps({"session_id": session, "steps": steps}), encoding="utf-8")
    return path


def test_dry_run_no_write(tmp_path, monkeypatch):
    # Copy config to temp to isolate
    cfg_copy = tmp_path / "eda_rules.yaml"
    cfg_copy.write_text(CFG_PATH.read_text(encoding="utf-8"), encoding="utf-8")

    # Synthetic log + feedback
    fb_dir = tmp_path / "feedback"
    log_dir = tmp_path / "logs"
    write_log("sessA", [
        {"action": "drop_column", "column": "col1"},
        {"action": "drop_column", "column": "col2"},
    ], log_dir)
    # 2 approvals total -> below min_feedback (5) so skip
    write_feedback("sessA", [
        {"step": 1, "approved": True},
        {"step": 2, "approved": False},
    ], fb_dir)

    # Run dry-run pointing to temp config
    res = update_rules_from_feedback(str(cfg_copy), str(fb_dir), str(log_dir), dry_run=True)
    assert "missing_threshold" in res
    assert res["missing_threshold"].get("skipped") == 1
    # Ensure config unchanged
    after = yaml.safe_load(cfg_copy.read_text(encoding="utf-8"))
    assert after["missing_threshold"] == yaml.safe_load(CFG_PATH.read_text(encoding="utf-8"))["missing_threshold"]


def test_adaptive_update_with_bounds(tmp_path):
    cfg_copy = tmp_path / "eda_rules.yaml"
    cfg_data = yaml.safe_load(CFG_PATH.read_text(encoding="utf-8"))
    # Set tight bounds to force clamp
    cfg_data["adaptive_thresholds"]["missing_threshold"]["max"] = cfg_data["missing_threshold"] * 1.05
    cfg_copy.write_text(yaml.safe_dump(cfg_data), encoding="utf-8")

    # Create >= min_feedback approvals skewed low (<0.5) to trigger increase
    actions = []
    feedback = []
    for i in range(1, 7):  # 6 steps
        actions.append({"action": "drop_column", "column": f"c{i}"})
        # Mark half approved to keep ratio below 0.5 intentionally
        feedback.append({"step": i, "approved": (i % 3 == 0)})
    fb_dir = tmp_path / "feedback"
    log_dir = tmp_path / "logs"
    write_log("sessB", actions, log_dir)
    write_feedback("sessB", feedback, fb_dir)

    res = update_rules_from_feedback(str(cfg_copy), str(fb_dir), str(log_dir), dry_run=False)
    assert "missing_threshold" in res
    meta = res["missing_threshold"]
    assert meta["total"] == 6
    assert meta["ratio"] < 0.5
    # Updated value should not exceed configured max bound
    new_cfg = yaml.safe_load(cfg_copy.read_text(encoding="utf-8"))
    assert new_cfg["missing_threshold"] <= cfg_data["adaptive_thresholds"]["missing_threshold"]["max"] + 1e-9


def test_relative_change_capped(tmp_path):
    cfg_copy = tmp_path / "eda_rules.yaml"
    cfg_data = yaml.safe_load(CFG_PATH.read_text(encoding="utf-8"))
    # Make alpha big to test delta cap logic
    cfg_data["adaptive_thresholds"]["skew_threshold"]["alpha"] = 0.9
    cfg_data["adaptive_thresholds"]["skew_threshold"]["delta_cap"] = 0.05
    cfg_copy.write_text(yaml.safe_dump(cfg_data), encoding="utf-8")

    actions = []
    feedback = []
    for i in range(1, 8):
        actions.append({"action": "log_transform", "column": f"c{i}"})
        feedback.append({"step": i, "approved": True})  # High approval -> decrease threshold
    fb_dir = tmp_path / "feedback"
    log_dir = tmp_path / "logs"
    write_log("sessC", actions, log_dir)
    write_feedback("sessC", feedback, fb_dir)

    res = update_rules_from_feedback(str(cfg_copy), str(fb_dir), str(log_dir))
    info = res["skew_threshold"]
    # Relative change must be within +/- delta_cap
    assert abs(info["relative_change"]) <= 0.051
