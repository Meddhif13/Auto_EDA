"""Build corpus sessions from generated datasets + ground truth YAML.

Process:
1. For each generated dataset CSV in stress_data/generated/*.csv
2. Load matching ground_truth_templates/generated/<dataset>.yaml if present.
3. Run rule engine to generate ordered actions (simple non-hybrid run for now).
4. Compare to YAML expected list (set + order) -> status metrics.
5. Write session actions JSON under corpora/expert/sessions/<dataset>_auto_v1.actions.json
6. Append (or update) corpora/expert/manifest.json with new session (tags include synthetic, auto_generated).

Idempotent: if session file exists with identical action hash, skip unless --force.
"""
from __future__ import annotations
import json, hashlib, datetime as dt, sys
from pathlib import Path
from typing import List
import yaml
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
GEN_DIR = ROOT / "stress_data" / "generated"
GT_DIR = ROOT / "ground_truth_templates" / "generated"
SESS_DIR = ROOT / "corpora" / "expert" / "sessions"
MANIFEST = ROOT / "corpora" / "expert" / "manifest.json"

# Minimal imports for rule run
from metadata.metadata_extractor import MetadataExtractor  # type: ignore
from thinker.rule_engine import ThinkerRuleEngine  # type: ignore
from worker.action_executor import ActionExecutor  # type: ignore
from logs.logger import EDALogger  # type: ignore

# Action category classification (simple prefix heuristics)
CORE_PREFIXES = {
    "drop_column", "impute_missing", "impute_mode", "log_transform", "yeo_johnson_transform",
    "remove_outliers", "add_indicator"
}
BENIGN_PREFIXES = {"scale_standard", "scale_robust", "encode_one_hot", "encode_binary"}


def sha256_actions(actions: List[str]) -> str:
    return hashlib.sha256("\n".join(actions).encode()).hexdigest()


def run_rule_session(csv_path: Path) -> List[str]:
    df = pd.read_csv(csv_path)
    engine = ThinkerRuleEngine()
    meta = MetadataExtractor(df).extract()
    actions = engine.decide(meta)
    ordered: List[str] = []
    for a in actions:
        act = a.get("action") or a.get("id") or a.get("rule_id")
        col = a.get("column")
        if act and col:
            ordered.append(f"{act}::{col}")
    return ordered


def load_manifest() -> dict:
    if MANIFEST.exists():
        return json.loads(MANIFEST.read_text(encoding="utf-8"))
    return {"version": 1, "generated": None, "commit_sha": "UNKNOWN", "sessions": [], "notes": "Auto-created"}


def save_manifest(m: dict) -> None:
    m["generated"] = dt.datetime.utcnow().replace(microsecond=0).isoformat() + "Z"
    MANIFEST.write_text(json.dumps(m, indent=2, sort_keys=True), encoding="utf-8")


def classify_mismatch(expected: List[str], observed: List[str]) -> dict:
    exp_set = set(expected)
    obs_set = set(observed)
    missing = [a for a in expected if a not in obs_set]
    unexpected = [a for a in observed if a not in exp_set]

    def prefix(a: str) -> str:
        return a.split("::")[0]

    missing_core = [a for a in missing if prefix(a) in CORE_PREFIXES]
    unexpected_core = [a for a in unexpected if prefix(a) in CORE_PREFIXES]
    unexpected_benign = [a for a in unexpected if prefix(a) in BENIGN_PREFIXES]

    if not missing and not unexpected:
        classification = "exact"
    elif not missing_core and not unexpected_core and (unexpected_benign or missing):
        # Allow missing ONLY if missing are non-core & benign (rare) – else treat as core_missing
        non_core_missing = [m for m in missing if prefix(m) not in CORE_PREFIXES]
        if missing_core:
            classification = "core_missing"
        elif unexpected_core:
            classification = "core_unexpected"
        elif non_core_missing:
            classification = "benign_partial"
        else:
            classification = "benign_extra"
    elif missing_core and not unexpected_core:
        classification = "core_missing"
    elif unexpected_core:
        classification = "core_unexpected"
    else:
        classification = "mixed"

    return {
        "missing": missing,
        "unexpected": unexpected,
        "missing_core": missing_core,
        "unexpected_core": unexpected_core,
        "unexpected_benign": unexpected_benign,
        "classification": classification,
    }


def main() -> None:
    import argparse
    p = argparse.ArgumentParser(description="Build corpus sessions from generated datasets")
    p.add_argument("--force", action="store_true")
    args = p.parse_args()

    SESS_DIR.mkdir(parents=True, exist_ok=True)
    manifest = load_manifest()
    existing_ids = {s["session_id"] for s in manifest.get("sessions", [])}

    csv_files = sorted(GEN_DIR.glob("*.csv"))
    if not csv_files:
        print("No generated datasets found.")
        return

    for csv in csv_files:
        dataset_id = csv.stem
        session_id = f"{dataset_id}_auto_v1"
        gt_yaml = GT_DIR / f"{dataset_id}.yaml"
        expected_actions: List[str] = []
        if gt_yaml.exists():
            data = yaml.safe_load(gt_yaml.read_text(encoding="utf-8"))
            expected_actions = data.get("expected_actions", [])
        actions = run_rule_session(csv)
        action_hash = sha256_actions(actions)
        status = classify_mismatch(expected_actions, actions)
        status.update({
            "len_expected": len(expected_actions),
            "len_observed": len(actions),
            "order_match": expected_actions == actions,
        })
        session_file = SESS_DIR / f"{session_id}.actions.json"
        if session_file.exists() and not args.force:
            existing = json.loads(session_file.read_text(encoding="utf-8"))
            if existing.get("actions_hash") == action_hash:
                print(f"Skip {session_id} (unchanged hash)")
                continue
        payload = {
            "session_id": session_id,
            "dataset_id": dataset_id,
            "version": "auto_v1",
            "created": dt.datetime.utcnow().replace(microsecond=0).isoformat() + "Z",
            "actions": actions,
            "actions_hash": action_hash,
            "action_count": len(actions),
            "ground_truth_yaml": str(gt_yaml.relative_to(ROOT)) if gt_yaml.exists() else None,
            "ground_truth_actions": len(expected_actions),
            "validation": status,
            "tags": ["synthetic", "auto_generated"],
            "provenance": "rule_engine_auto_capture_v1"
        }
        session_file.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        print(f"Wrote session {session_id} ({len(actions)} actions) hash={action_hash[:12]} class={status['classification']} miss_core={len(status['missing_core'])} unexp_core={len(status['unexpected_core'])}")
        if session_id in existing_ids:
            manifest["sessions"] = [s for s in manifest["sessions"] if s["session_id"] != session_id]
        manifest["sessions"].append({
            "session_id": session_id,
            "dataset_id": dataset_id,
            "actions_file": str(session_file.relative_to(ROOT)),
            "actions_hash": action_hash,
            "action_count": len(actions),
            "yaml_ref": str(gt_yaml.relative_to(ROOT)) if gt_yaml.exists() else None,
            "yaml_action_count": len(expected_actions),
            "validation_status": status.get("classification"),
            "tags": ["synthetic", "auto_generated"],
            "provenance": "rule_engine_auto_capture_v1"
        })
    save_manifest(manifest)
    print("Manifest updated.")

if __name__ == "__main__":
    main()
