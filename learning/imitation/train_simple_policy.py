from __future__ import annotations

import argparse, json, hashlib, platform, sys
from pathlib import Path
from typing import List

from .policy import SimplePolicy


def main():
    ap = argparse.ArgumentParser(description="Train a simple imitation policy from trajectories (frequency-based)")
    ap.add_argument("--trajectories", nargs="+", help="List of JSONL trajectory files")
    ap.add_argument("--out-dir", default="learning/models/gail_simple_v1")
    ap.add_argument("--model-name", default="policy.json")
    args = ap.parse_args()

    policy = SimplePolicy.train_from_trajectories(args.trajectories)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = out_dir / args.model_name
    phash = policy.save(str(model_path))

    # Sidecar-like metadata
    payload = {
        "algo": "gail-simple-freq",
        "policy_path": str(model_path),
        "policy_hash": phash,
        "training_command": "python " + " ".join([sys.argv[0]] + [a for a in sys.argv[1:]]),
        "environment_fingerprint": {
            "python": platform.python_version(),
            "platform": platform.platform(),
        },
    }
    sidecar = out_dir / "policy.sidecar.json"
    sidecar.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps({"status": "ok", "policy": str(model_path), "hash": phash, "sidecar": str(sidecar)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
