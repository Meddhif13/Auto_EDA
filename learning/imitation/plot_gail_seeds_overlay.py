from __future__ import annotations

import json
from pathlib import Path
from typing import List, Dict, Any, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_history(model_dir: str) -> List[Dict[str, Any]]:
    p = Path(model_dir)
    hp = p / "history.json"
    if hp.exists():
        return json.loads(hp.read_text(encoding="utf-8"))
    mp = p / "metrics.json"
    if mp.exists():
        m = json.loads(mp.read_text(encoding="utf-8"))
        h = m.get("history")
        if isinstance(h, list):
            return h
        prog = m.get("accuracy_progress")
        if isinstance(prog, dict):
            return [{
                "step": int(prog.get("step", 0)),
                "train_acc": float(prog.get("train", 0.0)),
                "val_acc": float(prog.get("val", 0.0)),
                "d_loss": None,
                "p_loss": None,
            }]
    return []


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dirs", nargs="+", required=True)
    ap.add_argument("--labels", nargs="*", default=None)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    model_dirs: List[str] = args.model_dirs
    labels: List[str] = args.labels if args.labels else [Path(d).name for d in model_dirs]
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Plot overlay of val_acc vs steps
    plt.figure(figsize=(9, 5))
    per_seed: List[Dict[str, Any]] = []
    for d, lab in zip(model_dirs, labels):
        hist = load_history(d)
        if not hist:
            continue
        steps = [int(h.get("step", i)) for i, h in enumerate(hist)]
        vals: List[float] = []
        for h in hist:
            v = h.get("val_acc")
            vals.append(float(v) if v is not None else float("nan"))
        plt.plot(steps, vals, label=lab)

        # Collect metrics for aggregate
        mp = Path(d) / "metrics.json"
        metric_val: Optional[float] = None
        if mp.exists():
            m = json.loads(mp.read_text(encoding="utf-8"))
            metric_val = float(m.get("accuracy_final_val")) if m.get("accuracy_final_val") is not None else None
        ep = Path(d) / "eval_report.json"
        traj_acc: Optional[float] = None
        traj_n: Optional[int] = None
        if ep.exists():
            e = json.loads(ep.read_text(encoding="utf-8"))
            traj_acc = float(e.get("trajectory_accuracy")) if e.get("trajectory_accuracy") is not None else None
            traj_n = int(e.get("trajectory_samples")) if e.get("trajectory_samples") is not None else None
        per_seed.append({
            "dir": d,
            "label": lab,
            "final_val_accuracy": metric_val,
            "trajectory_accuracy": traj_acc,
            "trajectory_samples": traj_n,
        })

    plt.xlabel("Step (eval)")
    plt.ylabel("Validation accuracy")
    plt.title("GAIL validation accuracy across seeds")
    plt.grid(True, alpha=0.3)
    plt.legend()
    acc_out = out / "overlay_val_accuracy.png"
    plt.tight_layout()
    plt.savefig(acc_out.as_posix(), dpi=150)
    plt.close()

    # Aggregate stats
    import math
    vals = [p["final_val_accuracy"] for p in per_seed if isinstance(p.get("final_val_accuracy"), float)]
    trajs = [p["trajectory_accuracy"] for p in per_seed if isinstance(p.get("trajectory_accuracy"), float)]
    def mean_std(xs: List[float]) -> Dict[str, float]:
        if not xs:
            return {"mean": float("nan"), "std": float("nan"), "n": 0}
        mu = sum(xs) / len(xs)
        var = sum((x - mu) ** 2 for x in xs) / max(1, (len(xs) - 1))
        return {"mean": mu, "std": math.sqrt(var), "n": len(xs)}

    agg = {
        "per_seed": per_seed,
        "final_val_accuracy": mean_std(vals),
        "trajectory_accuracy": mean_std(trajs),
        "plots": {
            "overlay_val_accuracy": acc_out.as_posix(),
        },
    }
    (out / "aggregate.json").write_text(json.dumps(agg, indent=2), encoding="utf-8")
    print(json.dumps(agg, indent=2))


if __name__ == "__main__":
    main()
