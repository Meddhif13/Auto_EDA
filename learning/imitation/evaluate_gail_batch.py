from __future__ import annotations

import argparse, json, glob
from pathlib import Path
from typing import Dict, Any, List, Sequence

import numpy as np
import torch

# Ensure repo root on path
import sys
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from learning.imitation.gail import load_policy, load_trajectories, state_to_vector


def eval_policy_on_trajs(model_dir: str, traj_files: Sequence[str], drop_stop: bool = False) -> Dict[str, Any]:
    policy, actions = load_policy(model_dir)
    # Load model feature list
    feat_cols = json.loads(Path(model_dir, "features.json").read_text(encoding="utf-8"))

    trajs = load_trajectories(traj_files)
    if not trajs:
        return {"samples": 0}

    xs: List[np.ndarray] = []
    ys: List[int] = []
    skipped = 0
    for r in trajs:
        st = r.get("state", {})
        ds = r.get("dataset_id")
        col = r.get("column")
        vec = state_to_vector(st, feat_cols, dataset_id=ds, column_name=str(col))
        a = str(r.get("action"))
        if drop_stop and a == "STOP":
            skipped += 1
            continue
        if a not in actions:
            skipped += 1
            continue
        xs.append(vec)
        ys.append(actions.index(a))

    if not ys:
        return {"accuracy": None, "samples": 0, "per_class": {}, "skipped": int(skipped)}
    X = torch.from_numpy(np.vstack(xs))
    y = torch.tensor(ys, dtype=torch.long)
    with torch.no_grad():
        logits = policy(X)
        pred = torch.argmax(logits, dim=1)
        acc = float((pred == y).float().mean().item())
    # Per-class breakdown
    counts: Dict[int, int] = {}
    correct: Dict[int, int] = {}
    for yi, pi in zip(y.tolist(), pred.tolist()):
        counts[yi] = counts.get(yi, 0) + 1
        if yi == pi:
            correct[yi] = correct.get(yi, 0) + 1
    per_class = {int(k): {"count": int(counts.get(k, 0)), "acc": (correct.get(k, 0) / counts.get(k, 1)) if counts.get(k, 0) else None} for k in counts.keys()}
    res: Dict[str, Any] = {"accuracy": acc, "samples": int(len(ys)), "per_class": per_class}
    if skipped:
        res["skipped"] = int(skipped)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models-root", default="learning/models/gail_sweeps_long")
    ap.add_argument("--out", default=None)
    ap.add_argument("--trajectories-glob", default="learning/data/trajectories/*.jsonl", help="Glob of .jsonl trajectories; .aug.jsonl are skipped")
    ap.add_argument("--drop-stop", action="store_true", help="Exclude STOP actions when computing accuracy if model was trained without STOP")
    args = ap.parse_args()

    model_dirs = [p for p in Path(args.models_root).glob("*") if p.is_dir()]
    # Gather traj files (skip augmented to reduce leakage)
    traj_files = [p for p in glob.glob(args.trajectories_glob) if not p.endswith(".aug.jsonl")]

    summary: Dict[str, Any] = {"evaluations": []}
    best = None
    for md in sorted(model_dirs):
        res = eval_policy_on_trajs(str(md), traj_files, drop_stop=args.drop_stop)
        item = {"model_dir": str(md), **res}
        summary["evaluations"].append(item)
        if res.get("samples", 0) > 0:
            acc = res.get("accuracy", 0.0)
            if best is None or acc > best[0]:
                best = (acc, item)
        print(json.dumps(item))

    if best:
        summary["best"] = best[1]
    if args.out:
        Path(args.out).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    else:
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
