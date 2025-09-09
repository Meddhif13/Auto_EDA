from __future__ import annotations

import argparse, json
from pathlib import Path
from typing import List


def main() -> None:
    ap = argparse.ArgumentParser(description="Replicate recipe JSONs with new dataset_id suffixes and seeds")
    ap.add_argument("--recipes-dir", default="corpora/expert/recipes")
    ap.add_argument("--out-dir", default=None, help="Directory to write expanded recipes (default: in-place)")
    ap.add_argument("--replicates", type=int, default=5)
    ap.add_argument("--only", nargs="*", default=[], help="Dataset IDs to replicate (exact match). If empty, all recipes are candidates.")
    ap.add_argument("--seed-step", type=int, default=1000, help="Seed increment per replicate")
    args = ap.parse_args()

    rdir = Path(args.recipes_dir)
    outdir = Path(args.out_dir) if args.out_dir else rdir
    outdir.mkdir(parents=True, exist_ok=True)

    files = sorted(rdir.glob("*.json"))
    if not files:
        print("No recipes found.")
        return
    selected: List[Path] = []
    if args.only:
        wanted = set(args.only)
        for f in files:
            try:
                data = json.loads(f.read_text(encoding="utf-8"))
                if data.get("dataset_id") in wanted:
                    selected.append(f)
            except Exception:
                continue
    else:
        selected = files

    count = 0
    for f in selected:
        try:
            data = json.loads(f.read_text(encoding="utf-8"))
        except Exception:
            continue
        base_id = data.get("dataset_id")
        if not base_id:
            continue
        base_seed = int(data.get("seed", 0))
        for i in range(1, args.replicates + 1):
            new = dict(data)
            new_id = f"{base_id}_r{i}"
            new_seed = base_seed + i * int(args.seed_step)
            new["dataset_id"] = new_id
            new["seed"] = new_seed
            out_path = outdir / f"{new_id}.json"
            out_path.write_text(json.dumps(new, indent=2, sort_keys=False), encoding="utf-8")
            count += 1
    print(json.dumps({"status": "ok", "replicas_written": count, "out_dir": str(outdir)}))


if __name__ == "__main__":
    main()
