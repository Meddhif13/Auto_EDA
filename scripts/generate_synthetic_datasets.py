#!/usr/bin/env python
"""Generate synthetic datasets for governance corpus enrichment.
Produces CSVs under datasets/synth/ with controlled characteristics:
  - high_missing.csv
  - correlated_wide.csv
  - skew_heavy_tail.csv
All deterministic given --seed.
"""
import argparse, numpy as np, pandas as pd
from pathlib import Path


def high_missing(n_rows=800, n_core=12, missing_frac=0.45, seed=42):
    rng = np.random.default_rng(seed)
    data = {}
    for i in range(n_core):
        col = rng.normal(loc=0, scale=1, size=n_rows)
        mask = rng.random(n_rows) < missing_frac
        col[mask] = np.nan
        data[f"num_{i}"] = col
    # categorical with missing
    # use numpy array to satisfy type expectations; None used to induce missing category
    cat_values = np.array(["A","B","C", None], dtype=object)
    cat = rng.choice(cat_values, size=n_rows, p=[0.25,0.25,0.25,0.25])  # type: ignore[arg-type]
    data["cat_1"] = cat
    return pd.DataFrame(data)


def correlated_wide(n_rows=1000, n_clusters=5, cluster_size=6, seed=123):
    rng = np.random.default_rng(seed)
    data = {}
    for c in range(n_clusters):
        base = rng.normal(size=n_rows)
        for j in range(cluster_size):
            noise = rng.normal(scale=0.05, size=n_rows)
            data[f"c{c}_f{j}"] = base + noise
    return pd.DataFrame(data)


def skew_heavy_tail(n_rows=900, n_cols=10, seed=7):
    rng = np.random.default_rng(seed)
    data = {f"s{i}": rng.lognormal(mean=0.0, sigma=1.2, size=n_rows) for i in range(n_cols)}
    # Add a Pareto tail feature
    data["pareto"] = rng.pareto(a=2.0, size=n_rows) + 1
    return pd.DataFrame(data)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default="datasets/synth")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    df1 = high_missing(seed=args.seed)
    df1.to_csv(outdir/"high_missing.csv", index=False)

    df2 = correlated_wide(seed=args.seed+1)
    df2.to_csv(outdir/"correlated_wide.csv", index=False)

    df3 = skew_heavy_tail(seed=args.seed+2)
    df3.to_csv(outdir/"skew_heavy_tail.csv", index=False)
    print("Generated:", ", ".join(str(p.name) for p in outdir.iterdir()))

if __name__ == "__main__":
    main()
