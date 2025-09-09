"""Derive ground-truth YAML expectations from a recipe + config heuristics.

For now we map recipe.expected_rules into fine-grained action expectations:
- drop -> drop_column::<col>
- impute -> impute_missing::<col>
- skew_transform -> log_transform::<col> (placeholder; could branch to yeo_johnson)
- indicator -> add_indicator::<col>_missing

Writes YAML into ground_truth_templates/generated/<dataset_id>.yaml
"""
from __future__ import annotations
import json, yaml
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[1]
RECIPES_DIR = ROOT / "corpora" / "expert" / "recipes"
YAML_OUT_DIR = ROOT / "ground_truth_templates" / "generated"

ACTION_MAP = {
    "drop": lambda c: f"drop_column::{c}",
    "impute": lambda c: f"impute_missing::{c}",
    "impute_mode": lambda c: f"impute_mode::{c}",
    "skew_transform": lambda c: f"log_transform::{c}",  # could switch to yeo_johnson later
    "skew_transform_yj": lambda c: f"yeo_johnson_transform::{c}",
    "indicator": lambda c: f"add_indicator::{c}_missing",
    "outliers": lambda c: f"remove_outliers::{c}",
    "scale_standard": lambda c: f"scale_standard::{c}",
    "scale_robust": lambda c: f"scale_robust::{c}",
    "encode_one_hot": lambda c: f"encode_one_hot::{c}",
    "encode_binary": lambda c: f"encode_binary::{c}",
    "id_like": lambda c: f"drop_column::{c}",  # id-like treated as drop
    "corr_rep": lambda c: f"drop_column::{c}",  # non-representatives dropped
}

def load_recipe(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def derive_actions(expected_rules: Dict[str, List[str]]) -> List[str]:
    actions: List[str] = []
    for key, cols in expected_rules.items():
        if key not in ACTION_MAP:
            continue
        for col in cols:
            actions.append(ACTION_MAP[key](col))
    return actions


def write_yaml(dataset_id: str, actions: List[str], recipe_hash: str, recipe_path: Path) -> Path:
    YAML_OUT_DIR.mkdir(parents=True, exist_ok=True)
    # ensure recipe_path is absolute for relative_to
    rp = recipe_path.resolve()
    data = {
        "dataset_name": dataset_id,
        "expected_actions": actions,
        "provenance": {
            "recipe_file": str(rp.relative_to(ROOT)),
            "recipe_hash": recipe_hash,
            "generator": "derive_ground_truth_v1"
        }
    }
    out_path = YAML_OUT_DIR / f"{dataset_id}.yaml"
    with open(out_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False)
    return out_path


def main() -> None:
    import argparse, hashlib
    p = argparse.ArgumentParser(description="Derive ground truth YAML from recipes")
    p.add_argument("--recipes-dir", default=str(RECIPES_DIR))
    args = p.parse_args()
    rdir = Path(args.recipes_dir)
    files = sorted(rdir.glob("*.json"))
    for f in files:
        rec = load_recipe(f)
        exp = rec.get("expected_rules")
        if not exp:
            print(f"Skipping {f.name} (no expected_rules)")
            continue
        recipe_hash = hashlib.sha256(json.dumps(rec, sort_keys=True).encode()).hexdigest()
        actions = derive_actions(exp)
        out = write_yaml(rec["dataset_id"], actions, recipe_hash, f)
        print(f"YAML written {out} actions={len(actions)}")

if __name__ == "__main__":
    main()
