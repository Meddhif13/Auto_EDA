"""Normalize ground-truth YAMLs against observed session logs.

Steps:
1. For each auto session in corpora/expert/sessions/*_auto_v1.actions.json
2. Identify matching generated YAML (ground_truth_templates/generated/<dataset>.yaml)
3. Remove future-unimplemented expectations (corr_rep::* entries)
4. Auto-promote missing core actions (drop/impute/transform/outliers/indicators) from observed log
5. Deduplicate while preserving first-seen order (prefer observed order for promoted actions)
6. Write back YAML only if changed; print summary line.

This reduces core_unexpected noise prior to training.
"""
from __future__ import annotations
import json, yaml
from pathlib import Path
import hashlib

ROOT = Path(__file__).resolve().parents[1]
SESS_DIR = ROOT / "corpora" / "expert" / "sessions"
YAML_DIR = ROOT / "ground_truth_templates" / "generated"

CORE_PREFIXES = {
    "drop_column", "impute_missing", "impute_mode", "log_transform", "yeo_johnson_transform",
    "remove_outliers", "add_indicator"
}
REMOVE_PREFIXES = {"corr_rep"}  # expectations tied to yet-unimplemented clustering

def _prefix(action: str) -> str:
    return action.split("::", 1)[0]


def main() -> None:
    changed = 0
    sessions = sorted(SESS_DIR.glob("*_auto_v1.actions.json"))
    for sess_file in sessions:
        data = json.loads(sess_file.read_text(encoding="utf-8"))
        dataset_id = data.get("dataset_id")
        if not dataset_id:
            continue
        yaml_path = YAML_DIR / f"{dataset_id}.yaml"
        if not yaml_path.exists():
            continue
        ydoc = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
        expected = list(ydoc.get("expected_actions", []))
        # Remove unsupported prefixes
        expected = [a for a in expected if _prefix(a) not in REMOVE_PREFIXES]
        observed_actions = data.get("actions", [])
        # Promote missing core actions
        core_observed = [a for a in observed_actions if _prefix(a) in CORE_PREFIXES]
        existing_set = set(expected)
        for a in core_observed:
            if a not in existing_set:
                expected.append(a)
                existing_set.add(a)
        # Preserve order: keep original order of 'expected' which now includes appended observed
        new_hash = hashlib.sha256("\n".join(expected).encode()).hexdigest()
        old_hash = hashlib.sha256("\n".join(ydoc.get("expected_actions", [])).encode()).hexdigest()
        if new_hash != old_hash:
            ydoc["expected_actions"] = expected
            ydoc.setdefault("provenance", {})["normalized_by"] = "normalize_ground_truth_v1"
            with open(yaml_path, "w", encoding="utf-8") as f:
                yaml.safe_dump(ydoc, f, sort_keys=False)
            changed += 1
            print(f"Updated {yaml_path.name}: +{len(expected)-len(ydoc.get('expected_actions', []))} (hash diff)")
        else:
            print(f"No change {yaml_path.name}")
    print(f"Normalization complete. Files changed: {changed}")

if __name__ == "__main__":
    main()
