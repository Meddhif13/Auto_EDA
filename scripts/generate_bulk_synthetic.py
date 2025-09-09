"""Generate multiple synthetic datasets from recipe JSON files.

Each recipe file in corpora/expert/recipes/*.json defines a dataset_id, row_count, seed,
and a list of generator directives. Outputs CSVs under stress_data/generated/.
Also writes a per-dataset metadata JSON (recipe + realized stats) for hashing.

This is deterministic given the same recipe + code version.
"""
from __future__ import annotations
import json, math, os, hashlib, random
from pathlib import Path
from dataclasses import dataclass
from typing import List, Dict, Any
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RECIPES_DIR = ROOT / "corpora" / "expert" / "recipes"
OUT_DIR = ROOT / "stress_data" / "generated"
META_DIR = OUT_DIR / "_meta"

@dataclass
class Recipe:
    dataset_id: str
    row_count: int
    seed: int
    generators: List[Dict[str, Any]]
    expected_rules: Dict[str, List[str]] | None = None
    notes: str | None = None


def load_recipe(path: Path) -> Recipe:
    data = json.loads(path.read_text(encoding="utf-8"))
    return Recipe(**{k: data.get(k) for k in ["dataset_id", "row_count", "seed", "generators", "expected_rules", "notes"]})


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def apply_generators(r: Recipe) -> pd.DataFrame:
    n = r.row_count
    cols: Dict[str, Any] = {}
    numeric_idx = 0
    for g in r.generators:
        gtype = g["type"]
        if gtype == "numeric":
            count = g.get("n", 1)
            dist = g.get("distribution", "normal")
            for _ in range(count):
                name = f"num_{numeric_idx}"
                numeric_idx += 1
                if dist == "normal":
                    cols[name] = np.random.normal(loc=0, scale=1, size=n)
                elif dist == "uniform":
                    cols[name] = np.random.uniform(-1, 1, size=n)
                else:
                    raise ValueError(f"Unsupported numeric distribution {dist}")
        elif gtype == "wide_numeric":
            count = g.get("n", 50)
            for _ in range(count):
                name = f"num_{numeric_idx}"
                numeric_idx += 1
                cols[name] = np.random.normal(size=n)
        elif gtype == "missing_block":
            col = g["column"]
            frac = g.get("missing_frac", 0.3)
            if col not in cols:
                # initialize if not created yet
                cols[col] = np.random.normal(size=n)
            m = int(frac * n)
            idx = np.random.choice(n, m, replace=False)
            arr = cols[col].astype(object)
            for i in idx:
                arr[i] = None
            cols[col] = arr
        elif gtype == "skew":
            col = g["column"]
            skew_type = g.get("skew_type", "lognormal")
            if skew_type == "lognormal":
                sigma = g.get("sigma", 1.0)
                cols[col] = np.random.lognormal(mean=0, sigma=sigma, size=n)
            else:
                raise ValueError(f"Unsupported skew_type {skew_type}")
        elif gtype == "constant":
            col = g.get("column", f"const_{len(cols)}")
            cols[col] = np.zeros(n)
        elif gtype == "categorical":
            col_base = g.get("name", "cat")
            k = g.get("k", 3)
            probs = g.get("probs")
            if probs is None:
                probs = np.ones(k) / k
            probs = np.array(probs)
            probs = probs / probs.sum()
            values = [f"{col_base}_{i}" for i in range(k)]
            chosen = np.random.choice(values, size=n, p=probs)
            cols[col_base] = chosen
        elif gtype == "high_cardinality":
            col = g.get("name", "high_card")
            unique = g.get("unique", int(n * 0.9))
            base = [f"id_{i}" for i in range(unique)]
            if unique < n:
                base.extend(np.random.choice(base, size=n - unique))
            np.random.shuffle(base)
            cols[col] = base[:n]
        elif gtype == "id_column":
            name = g.get("name", "id_col")
            cols[name] = np.arange(1, n + 1)
        elif gtype == "correlation_cluster":
            cluster_size = g.get("size", 4)
            base_name = g.get("base", f"cluster_{len([c for c in cols if c.startswith('cluster_')])}")
            base = np.random.normal(size=n)
            cols[f"{base_name}_0"] = base
            noise = g.get("noise", 0.02)
            for i in range(1, cluster_size):
                cols[f"{base_name}_{i}"] = base + np.random.normal(scale=noise, size=n)
        elif gtype == "outliers":
            col = g["column"]
            if col not in cols:
                cols[col] = np.random.normal(size=n)
            frac = g.get("frac", 0.02)
            scale = g.get("scale", 25)
            m = max(1, int(frac * n))
            idx = np.random.choice(n, m, replace=False)
            arr = cols[col].copy()
            arr[idx] = arr[idx] * scale
            cols[col] = arr
        elif gtype == "noise":
            col = g["column"]
            if col in cols:
                cols[col] = cols[col] + np.random.normal(scale=g.get("sigma", 0.1), size=n)
        else:
            raise ValueError(f"Unsupported generator type {gtype}")
    return pd.DataFrame(cols)


def hash_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def write_dataset(r: Recipe, df: pd.DataFrame) -> dict:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    META_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = OUT_DIR / f"{r.dataset_id}.csv"
    df.to_csv(csv_path, index=False)
    meta = {
        "dataset_id": r.dataset_id,
        "row_count": r.row_count,
        "seed": r.seed,
        "columns": list(df.columns),
        "dtypes": {c: str(df[c].dtype) for c in df.columns},
        "na_counts": {c: int(df[c].isna().sum()) for c in df.columns},
        "recipe_file_hash": hash_bytes(json.dumps(r.__dict__, sort_keys=True).encode()),
    }
    meta_path = META_DIR / f"{r.dataset_id}.meta.json"
    meta_json = json.dumps(meta, sort_keys=True)
    meta_hash = hash_bytes(meta_json.encode())
    meta["meta_hash"] = meta_hash
    meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8")
    return {"csv": str(csv_path), "meta": str(meta_path), "meta_hash": meta_hash}


def main() -> None:
    import argparse
    p = argparse.ArgumentParser(description="Generate bulk synthetic datasets from recipes")
    p.add_argument("--recipes-dir", default=str(RECIPES_DIR))
    args = p.parse_args()
    rdir = Path(args.recipes_dir)
    files = sorted(rdir.glob("*.json"))
    if not files:
        print("No recipe files found.")
        return
    for f in files:
        r = load_recipe(f)
        set_seed(r.seed)
        df = apply_generators(r)
        out = write_dataset(r, df)
        print(f"Generated {r.dataset_id} -> {out['csv']} (meta_hash={out['meta_hash'][:12]})")

if __name__ == "__main__":
    main()
