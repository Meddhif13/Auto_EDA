from __future__ import annotations

import argparse, json, sys
from pathlib import Path
from typing import Dict, Any

# Ensure repository root in sys.path when running directly
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from learning.imitation.gail import load_policy, _load_feature_list, policy_predict, load_trajectories, action_vocab, state_to_vector


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="learning/models/gail_v1")
    ap.add_argument("--yaml", default="ground_truth_templates/example.yaml")
    ap.add_argument("--trajectories", nargs="*", default=[])
    ap.add_argument("--drop-stop", action="store_true", help="Exclude STOP actions during trajectory evaluation if present")
    args = ap.parse_args()

    policy, actions = load_policy(args.model_dir)
    # Prefer best checkpoint if available
    try:
        best_path = Path(args.model_dir, "policy_best.pt")
        if best_path.exists():
            import torch
            state = torch.load(best_path, map_location="cpu")
            policy.load_state_dict(state)
            policy.eval()
    except Exception:
        pass
    # Use the features saved with the model to ensure identical encoding
    try:
        feat_cols = json.loads(Path(args.model_dir, "features.json").read_text(encoding="utf-8"))
    except Exception:
        feat_cols = _load_feature_list()

    import yaml
    y = yaml.safe_load(Path(args.yaml).read_text(encoding="utf-8"))
    # Build trivial per-column states with placeholders; real eval should run planner/env
    cols = [c for c in y.get("columns", [])] or [e.get("column") for e in y.get("expected_actions", []) if e.get("column")]
    results = []
    for c in cols:
        # Placeholder minimal state
        st: Dict[str, Any] = {"missing_frac": 0.0, "n_unique": 0, "is_constant": 0, "semantic_type": "unknown", "dtype": "unknown", "source": "eval"}
        act, prob = policy_predict(policy, feat_cols, actions, st, dataset_id="evalset", column_name=str(c))
        results.append({"column": c, "action": act, "prob": prob})
    report: Dict[str, Any] = {"results": results}
    # Optional: compute accuracy on provided trajectories
    if args.trajectories:
        # Expand any globs passed for trajectories
        import glob as _glob
        traj_paths = []
        for p in args.trajectories:
            if any(ch in p for ch in "*?[]"):
                traj_paths.extend(sorted(_glob.glob(p)))
            else:
                traj_paths.append(p)
        trajs = load_trajectories(traj_paths)
        # Use the same feature list and action vocab as the loaded model
        feats = feat_cols
        acts = actions
        device = next(policy.parameters()).device
        import torch
        import numpy as np
        xs: list[np.ndarray] = []
        ys: list[int] = []
        skipped = 0
        for r in trajs:
            st = r.get("state", {})
            ds = r.get("dataset_id")
            col = r.get("column")
            xs.append(state_to_vector(st, feats, dataset_id=ds, column_name=str(col)))
            a = str(r.get("action"))
            # Keep STOP handling consistent: optionally drop STOP; always skip actions not known by the model
            if args.drop_stop and a == "STOP":
                skipped += 1
                xs.pop()  # drop last added feature row
                continue
            if a not in acts:
                skipped += 1
                xs.pop()  # drop last added feature row
                continue
            ys.append(acts.index(a))
        X = torch.from_numpy(np.vstack(xs)).to(device)
        y = torch.tensor(ys, dtype=torch.long).to(device)
        with torch.no_grad():
            logits = policy(X)
            pred = torch.argmax(logits, dim=1)
            acc = float((pred == y).float().mean().item())
        report["trajectory_accuracy"] = acc
        report["trajectory_samples"] = int(len(ys))
        if skipped:
            report["trajectory_skipped"] = int(skipped)
        # Per-class precision/recall/f1 support
        try:
            from sklearn.metrics import classification_report, confusion_matrix
            y_true = y.cpu().numpy().tolist()
            y_pred = pred.cpu().numpy().tolist()
            labels = list(range(len(acts)))
            target_names = [str(a) for a in acts]
            cls_rep = classification_report(y_true, y_pred, labels=labels, target_names=target_names, output_dict=True, zero_division=0)
            cm = confusion_matrix(y_true, y_pred, labels=labels).tolist()
            report["classification_report"] = cls_rep
            report["confusion_matrix"] = {
                "labels": target_names,
                "matrix": cm,
            }
        except Exception:
            pass
    out = Path(args.model_dir, "eval_report.json")
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
