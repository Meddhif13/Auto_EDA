from __future__ import annotations

import argparse, itertools, json
from pathlib import Path
import subprocess


def run(cmd: list[str]) -> dict:
    print("RUN:", " ".join(cmd), flush=True)
    p = subprocess.run(cmd, capture_output=True, text=True)
    out = p.stdout.strip()
    try:
        last_json = out.splitlines()[-1]
        return json.loads(last_json)
    except Exception:
        return {"raw": out, "returncode": p.returncode}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trajectories", nargs="+", required=True)
    ap.add_argument("--out-root", default="learning/models/gail_sweeps")
    ap.add_argument("--drop-stop", action="store_true")
    ap.add_argument("--pretrain-epochs", type=int, default=6)
    ap.add_argument("--gail-steps", type=int, default=3000)
    ap.add_argument("--batch-size", type=int, default=256)
    # Pass-through advanced training controls
    ap.add_argument("--patience", type=int, default=0)
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--disc-steps", type=int, default=1)
    ap.add_argument("--holdout-frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--scheduler-step", type=int, default=1000)
    ap.add_argument("--scheduler-gamma", type=float, default=0.5)
    ap.add_argument("--drop-feature-prefixes", nargs="*", default=["dataset_id","column_name_hash"], help="Feature prefixes to drop from input state vectors")
    args = ap.parse_args()
    # Expand globs for trajectories
    import glob as _glob
    trajs: list[str] = []
    for p in args.trajectories:
        if any(ch in p for ch in "*?[]"):
            trajs.extend(sorted(_glob.glob(p)))
        else:
            trajs.append(p)

    grid = {
        "policy_lr": [1e-4],
        "disc_lr": [1e-4],
    "lambda_bc": [0.6, 0.8, 1.0],
    "entropy_beta": [0.005, 0.02],
        "rare_action_boost": [0.8],
        "scheduler": ["cos"],
        "weight_decay": [1e-4],
    "hidden": [256, 384],
    "depth": [3, 4],
    "dropout": [0.1, 0.2],
    "kd_teacher": ["hgb"],
    "kd_alpha": [0.3, 0.5],
    "kd_temperature": [2.0],
    }
    keys = list(grid.keys())
    best = None
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    for values in itertools.product(*[grid[k] for k in keys]):
        params = dict(zip(keys, values))
        tag = "+".join(f"{k}={params[k]}" for k in keys)
        out_dir = out_root / tag.replace("/","_")
        cmd = [
            ".\\.venv\\Scripts\\python.exe", "learning/imitation/train_gail.py",
            "--out-dir", str(out_dir),
            "--pretrain-epochs", str(args.pretrain_epochs),
            "--gail-steps", str(args.gail_steps),
            "--batch-size", str(args.batch_size),
            "--eval-every", str(args.eval_every),
            "--disc-steps", str(args.disc_steps),
            "--holdout-frac", str(args.holdout_frac),
            "--seed", str(args.seed),
            "--scheduler-step", str(args.scheduler_step),
            "--scheduler-gamma", str(args.scheduler_gamma),
        ]
        if args.drop_feature_prefixes:
            cmd.append("--drop-feature-prefixes")
            cmd.extend(args.drop_feature_prefixes)
        if args.drop_stop:
            cmd.append("--drop-stop")
        for t in trajs:
            cmd.extend(["--trajectories", t])
        for k, v in params.items():
            cmd.extend([f"--{k.replace('_','-')}", str(v)])
        r = run(cmd)
        # Collect result metric
        metrics_path = out_dir / "metrics.json"
        acc = None
        if metrics_path.exists():
            m = json.loads(metrics_path.read_text(encoding="utf-8"))
            # Require a minimally sized validation split to trust val accuracy
            split = m.get("split", {})
            n_val = int(split.get("val", 0)) if isinstance(split, dict) else 0
            if n_val >= 20:
                acc = m.get("accuracy_final_val", m.get("accuracy_final", None))
            else:
                acc = None
        res = {"out_dir": str(out_dir), "params": params, "acc": acc}
        print("RESULT:", json.dumps(res))
        if acc is not None:
            if best is None or acc > best[0]:
                best = (acc, res)
                Path(out_root, "best.json").write_text(json.dumps(best[1], indent=2), encoding="utf-8")

    summary = {"best": best[1] if best else None}
    Path(out_root, "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("SUMMARY:", json.dumps(summary))


if __name__ == "__main__":
    main()
