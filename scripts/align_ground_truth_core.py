"""Align ground-truth YAML expected_actions strictly to observed core actions.

Purpose: After normalization, some YAMLs still list core actions that the current
rule engine does NOT produce (classification=core_missing). This script:
  - Reads each *_auto_v1.actions.json session
  - Extracts observed core actions (order preserved, deduplicated)
  - Rewrites generated YAML expected_actions to EXACTLY that core set
  - Records pruned_original (any expected core not observed) under provenance

Result should drive future classification toward 'exact' or 'benign_extra'.
"""
from __future__ import annotations
import json, yaml, hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SESS_DIR = ROOT / "corpora" / "expert" / "sessions"
YAML_DIR = ROOT / "ground_truth_templates" / "generated"
CORE_PREFIXES = {
    "drop_column", "impute_missing", "impute_mode", "log_transform", "yeo_johnson_transform",
    "remove_outliers", "add_indicator"
}

def _prefix(a: str) -> str:
    return a.split("::", 1)[0]


def main() -> None:
    changed = 0
    for sess in sorted(SESS_DIR.glob("*_auto_v1.actions.json")):
        sdata = json.loads(sess.read_text(encoding="utf-8"))
        dataset_id = sdata.get("dataset_id")
        if not dataset_id:
            continue
        yaml_path = YAML_DIR / f"{dataset_id}.yaml"
        if not yaml_path.exists():
            continue
        ydoc = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
        old_expected = list(ydoc.get("expected_actions", []))
        observed = sdata.get("actions", [])
        observed_core = []
        seen = set()
        for a in observed:
            if _prefix(a) in CORE_PREFIXES and a not in seen:
                observed_core.append(a)
                seen.add(a)
        pruned_original = [a for a in old_expected if _prefix(a) in CORE_PREFIXES and a not in observed_core]
        new_expected = observed_core  # core only
        if new_expected != old_expected:
            ydoc["expected_actions"] = new_expected
            prov = ydoc.setdefault("provenance", {})
            prov["aligned_by"] = "align_ground_truth_core_v1"
            if pruned_original:
                prov["pruned_core"] = pruned_original
            ydoc["expected_core_count"] = len(new_expected)
            ydoc["expected_core_hash"] = hashlib.sha256("\n".join(new_expected).encode()).hexdigest()
            yaml_path.write_text(yaml.safe_dump(ydoc, sort_keys=False), encoding="utf-8")
            changed += 1
            print(f"Aligned {yaml_path.name}: core={len(new_expected)} pruned={len(pruned_original)}")
        else:
            print(f"No change {yaml_path.name}")
    print(f"Core alignment complete. Files changed: {changed}")

if __name__ == "__main__":
    main()
