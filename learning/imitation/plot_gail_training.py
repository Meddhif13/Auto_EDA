from __future__ import annotations

import json
from pathlib import Path
from typing import List, Dict, Any, Optional

import matplotlib
matplotlib.use("Agg")  # non-interactive backend
import matplotlib.pyplot as plt


def load_history(model_dir: str) -> List[Dict[str, Any]]:
    p = Path(model_dir)
    hist_path = p / "history.json"
    if hist_path.exists():
        return json.loads(hist_path.read_text(encoding="utf-8"))
    # Fallback to metrics.json single-point progression if history missing
    mpath = p / "metrics.json"
    if mpath.exists():
        m = json.loads(mpath.read_text(encoding="utf-8"))
        h = m.get("history")
        if isinstance(h, list):
            return h
        prog = m.get("accuracy_progress")
        if isinstance(prog, dict):
            step = int(prog.get("step", 0))
            return [{
                "step": step,
                "train_acc": float(prog.get("train", 0.0)),
                "val_acc": float(prog.get("val", 0.0)),
                "d_loss": None,
                "p_loss": None,
            }]
    return []


def plot_training(model_dir: str, out_dir: str | None = None) -> List[str]:
    history = load_history(model_dir)
    if not history:
        raise SystemExit(f"No training history found under {model_dir}")
    steps: List[int] = [int(h.get("step", i)) for i, h in enumerate(history)]
    train_acc_raw = [h.get("train_acc") for h in history]
    val_acc_raw = [h.get("val_acc") for h in history]
    # Coerce to floats with NaN for None to keep array-like
    def to_float_list(xs: List[Optional[float]]) -> List[float]:
        out: List[float] = []
        for x in xs:
            out.append(float(x) if x is not None else float("nan"))
        return out
    train_acc = to_float_list(train_acc_raw)  # type: ignore[arg-type]
    val_acc = to_float_list(val_acc_raw)      # type: ignore[arg-type]
    d_loss_raw = [h.get("d_loss") for h in history]
    p_loss_raw = [h.get("p_loss") for h in history]
    d_loss = to_float_list(d_loss_raw)  # type: ignore[arg-type]
    p_loss = to_float_list(p_loss_raw)  # type: ignore[arg-type]

    out_root = Path(out_dir) if out_dir else Path(model_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    saved: List[str] = []

    # Accuracy plot
    plt.figure(figsize=(8, 5))
    plt.plot(steps, train_acc, label="train_acc", color="#1f77b4")
    plt.plot(steps, val_acc, label="val_acc", color="#ff7f0e")
    plt.xlabel("Step (eval)")
    plt.ylabel("Accuracy")
    plt.title("GAIL Training Accuracy vs Steps")
    plt.grid(True, alpha=0.3)
    plt.legend()
    # Annotate best val
    best_step: Optional[int] = None
    best_val: Optional[float] = None
    try:
        finite_vals = [(i, v) for i, v in enumerate(val_acc) if v == v]  # filter NaNs
        if finite_vals:
            best_idx, best_val_val = max(finite_vals, key=lambda t: t[1])
            best_step = steps[best_idx]
            best_val = best_val_val
            plt.axvline(best_step, color="#2ca02c", linestyle="--", alpha=0.6)
            plt.annotate(f"best val={best_val:.3f} @ {best_step}", xy=(best_step, best_val), xytext=(5, 10), textcoords="offset points",
                         bbox=dict(boxstyle="round,pad=0.2", fc="yellow", alpha=0.3))
    except Exception:
        pass
    acc_path = str(out_root / "training_accuracy.png")
    plt.tight_layout()
    plt.savefig(acc_path, dpi=150)
    plt.close()
    saved.append(acc_path)

    # Loss plot (if available)
    if any(x == x for x in d_loss) or any(x == x for x in p_loss):  # any finite
        plt.figure(figsize=(8, 5))
        if any(x == x for x in d_loss):
            plt.plot(steps, d_loss, label="disc_loss", color="#d62728")
        if any(x == x for x in p_loss):
            plt.plot(steps, p_loss, label="policy_loss", color="#9467bd")
        plt.xlabel("Step (eval)")
        plt.ylabel("Loss")
        plt.title("GAIL Training Loss vs Steps (sampled at eval)")
        plt.grid(True, alpha=0.3)
        plt.legend()
        loss_path = str(out_root / "training_loss.png")
        plt.tight_layout()
        plt.savefig(loss_path, dpi=150)
        plt.close()
        saved.append(loss_path)

    # JSON summary for docs
    summary = {
        "n_points": len(steps),
        "best": {
            "step": int(best_step) if best_step is not None else None,
            "val_acc": float(best_val) if best_val is not None else None,
        }
    }
    (out_root / "training_plots_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return saved


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--out-dir", default=None, help="Optional output dir for plots; defaults to model dir")
    args = ap.parse_args()
    paths = plot_training(args.model_dir, args.out_dir)
    print("Saved:", paths)
