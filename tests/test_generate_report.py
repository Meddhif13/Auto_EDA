from reports.generate_report import generate, MANDATORY_SECTIONS
import json, yaml


def test_generate_report_sections(tmp_path):
    # Create minimal fake log
    log = {
        "session_id": "eda_test_123",
    "rule_version": "1.6.0",
        "steps": [
            {"step": 1, "action": {"action": "calibration_info", "params": {"changes": {"missing_threshold": [0.3,0.3]}}}},
            {"step": 2, "action": {"action": "drop_column", "column": "a", "source": "rule", "rationale": "test"}},
            {"step": 3, "action": {"action": "drop_column", "column": "b", "source": "bc", "confidence": 0.91, "original_action": "impute_missing", "rationale": "override"}},
        ]
    }
    log_path = tmp_path / "log.json"
    log_path.write_text(json.dumps(log), encoding="utf-8")
    # Create feedback file
    fb_dir = tmp_path / "feedback"
    fb_dir.mkdir()
    fb = {"feedback": [{"step": 2, "approved": True}, {"step": 3, "approved": False}]}
    (fb_dir / f"{log['session_id']}.feedback.json").write_text(json.dumps(fb), encoding="utf-8")
    # Create simple truth YAML expecting one drop_column on column a
    truth = {"expected_actions": [{"rule_id": "R1", "column": "a"}]}
    truth_path = tmp_path / "truth.yaml"
    truth_path.write_text(yaml.dump(truth), encoding="utf-8")
    # Provide a simple config to trigger threshold snapshot section
    cfg_path = tmp_path / "eda_rules.yaml"
    cfg_path.write_text("missing_threshold: 0.3\n", encoding="utf-8")
    result = generate(str(log_path), str(truth_path), feedback_dir=str(fb_dir), config_path=str(cfg_path))
    md = result["markdown"]
    for header in MANDATORY_SECTIONS:
        assert header in md, f"Missing header {header}"
    # Basic content checks
    assert "drop_column" in md
    assert "override" in md
    # Delta section present
    assert "## Per-Column Metric Deltas" in md
    # Validation section present
    if result.get("validation") and 'error' not in result['validation']:
        assert "## Ground Truth Validation" in md
    # Feedback summary present
    assert "## Feedback Summary" in md
    # Threshold Snapshot section present (may be empty if no config hash changes)
    assert "## Threshold Snapshot" in md
    # Override statistics section present
    assert "## Override Statistics" in md
    # Deterministic ordering: Source Breakdown sources sorted lexicographically
    src_section = md.split("## Source Breakdown")[1].split("## Threshold Snapshot")[0]
    lines = [l for l in src_section.splitlines() if l.startswith("| ") and not l.startswith("| Source")]
    # exclude header separator lines
    data_lines = [l for l in lines if not l.startswith("|--------")]
    extracted = [l.split("|")[1].strip() for l in data_lines]
    assert extracted == sorted(extracted)


def test_config_hash_embedding(tmp_path):
    log = {"session_id": "sess_hash_1", "rule_version": "1.6.0", "steps": []}
    log_path = tmp_path / "log.json"
    log_path.write_text(json.dumps(log), encoding="utf-8")
    # Create minimal config file
    cfg = "version: '1.6.0'\nmissing_threshold: 0.3\n"
    cfg_path = tmp_path / "eda_rules.yaml"
    cfg_path.write_text(cfg, encoding="utf-8")
    result = generate(str(log_path), None, feedback_dir=str(tmp_path / "fb"), config_path=str(cfg_path))
    md = result["markdown"]
    chash = result["config"]["hash"]
    assert chash and len(chash) == 64
    assert chash[:12] in md
    assert "Config Hash:" in md


def test_dataset_profiles_and_action_distribution_order(tmp_path):
    # Create simple before and after CSVs
    before_csv = tmp_path / "before.csv"
    after_csv = tmp_path / "after.csv"
    before_csv.write_text("a,b,c\n1,2,\n3,4,5\n", encoding="utf-8")  # includes a missing value
    after_csv.write_text("a,b,c\n1,2,0\n3,4,5\n", encoding="utf-8")
    log = {
        "session_id": "sess_profiles",
    "rule_version": "1.6.0",
        "steps": [
            {"step": 1, "action": {"action": "drop_column", "column": "a", "source": "rule"}},
            {"step": 2, "action": {"action": "drop_column", "column": "b", "source": "bc", "confidence": 0.9, "original_action": "impute_missing"}},
            {"step": 3, "action": {"action": "impute_missing", "column": "c", "source": "rule", "confidence": 0.8}},
        ],
    }
    log_path = tmp_path / "log.json"
    log_path.write_text(json.dumps(log), encoding="utf-8")
    # Minimal config for threshold snapshot
    cfg_path = tmp_path / "eda_rules.yaml"
    cfg_path.write_text("missing_threshold: 0.3\n", encoding="utf-8")
    result = generate(str(log_path), None, feedback_dir=str(tmp_path / "fb"), config_path=str(cfg_path), dataset_before=str(before_csv), dataset_after=str(after_csv))
    md = result["markdown"]
    assert "## Dataset Profiles" in md
    assert "### Before" in md and "### After" in md
    # Action Distribution ordering check
    dist_section = md.split("## Action Distribution")[1].split("## ")[0]
    lines = [l for l in dist_section.splitlines() if l.startswith("| ") and not l.startswith("| Action") and not l.startswith("|--------")]
    # Extract (action, count)
    parsed = []
    for l in lines:
        parts = [p.strip() for p in l.split("|") if p.strip()]
        if len(parts) >= 2:
            try:
                parsed.append((parts[0], int(parts[1])))
            except ValueError:
                continue
    # Ensure non-increasing counts and alphabetical tie-break
    for i in range(1, len(parsed)):
        prev, curr = parsed[i-1], parsed[i]
        assert prev[1] >= curr[1]
        if prev[1] == curr[1]:
            assert prev[0] <= curr[0]
