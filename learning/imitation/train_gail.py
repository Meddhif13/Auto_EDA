from __future__ import annotations

import argparse, json
from pathlib import Path
import sys
from typing import List

# Ensure repository root in sys.path when running directly
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from learning.imitation.gail import _load_feature_list, load_trajectories, action_vocab, train_gail, derive_feature_columns


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trajectories", nargs="+", default=[
        "learning/data/trajectories/real_adult.jsonl",
        "learning/data/trajectories/real_titanic.jsonl",
    ])
    ap.add_argument("--out-dir", default="learning/models/gail_v1")
    ap.add_argument("--pretrain-epochs", type=int, default=3)
    ap.add_argument("--gail-steps", type=int, default=400)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--policy-lr", type=float, default=1e-4)
    ap.add_argument("--disc-lr", type=float, default=1e-4)
    ap.add_argument("--label-smoothing", type=float, default=0.0)
    ap.add_argument("--entropy-beta", type=float, default=0.0)
    ap.add_argument("--disc-steps", type=int, default=1)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--lambda-bc", type=float, default=0.0)
    ap.add_argument("--drop-feature-prefixes", nargs="*", default=[], help="Drop features starting with these prefixes (e.g., dataset_id_, column_name_hash)")
    ap.add_argument("--rare-action-boost", type=float, default=0.0, help="Multiply rewards for minority classes to counter imbalance (0 disables)")
    ap.add_argument("--drop-stop", action="store_true", help="Exclude STOP action from training")
    # New training controls
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--holdout-frac", type=float, default=0.1)
    ap.add_argument("--min-val", type=int, default=20)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--scheduler", type=str, default="none", choices=["none","step","cos"])
    ap.add_argument("--scheduler-step", type=int, default=1000)
    ap.add_argument("--scheduler-gamma", type=float, default=0.5)
    ap.add_argument("--gp-lambda", type=float, default=0.0, help="Gradient penalty coefficient for discriminator (0 disables)")
    ap.add_argument("--patience", type=int, default=0, help="Early stopping patience in steps (0 disables)")
    ap.add_argument("--hidden", type=int, default=128, help="Hidden units for policy/discriminator MLP")
    ap.add_argument("--depth", type=int, default=3, help="Number of hidden layers in MLPs")
    ap.add_argument("--dropout", type=float, default=0.1, help="Dropout rate in MLPs (0 disables)")
    ap.add_argument("--kd-teacher", type=str, default="hgb", choices=["none","hgb"], help="KD teacher type")
    ap.add_argument("--kd-alpha", type=float, default=0.5, help="Weight of KD loss term")
    ap.add_argument("--kd-temperature", type=float, default=2.0, help="Temperature for KD softening")
    ap.add_argument("--pretrain-class-weighted", action="store_true", help="Use class weights in pretraining CE")
    ap.add_argument("--pretrain-focal-gamma", type=float, default=0.0, help="Focal gamma for pretraining (0 disables)")
    ap.add_argument("--bc-focal-gamma", type=float, default=0.0, help="Focal gamma for behavior cloning term (0 disables)")
    args = ap.parse_args()

    # Expand any globs passed for trajectories for PowerShell/Windows where shells don't expand
    import glob as _glob
    traj_paths: List[str] = []
    for p in args.trajectories:
        if any(ch in p for ch in "*?[]"):
            traj_paths.extend(sorted(_glob.glob(p)))
        else:
            traj_paths.append(p)
    recs = load_trajectories(traj_paths)
    if args.drop_stop:
        recs = [r for r in recs if str(r.get("action")) != "STOP"]
    # Derive features from trajectories to preserve categorical one-hots seen in training data
    feats = derive_feature_columns(recs)
    actions_all = action_vocab()
    actions = [a for a in actions_all if (a != "STOP" if args.drop_stop else True)]
    metrics = train_gail(
        recs, feats, actions,
        pretrain_epochs=args.pretrain_epochs,
        gail_steps=args.gail_steps,
        batch_size=args.batch_size,
        policy_lr=args.policy_lr,
        disc_lr=args.disc_lr,
    hidden=args.hidden,
    depth=args.depth,
    dropout=args.dropout,
        out_dir=args.out_dir,
        label_smoothing=args.label_smoothing,
        entropy_beta=args.entropy_beta,
    disc_steps=args.disc_steps,
    eval_every=args.eval_every,
    lambda_bc=args.lambda_bc,
    drop_feature_prefixes=args.drop_feature_prefixes,
    rare_action_boost=args.rare_action_boost,
    seed=args.seed,
    holdout_frac=args.holdout_frac,
    min_val=args.min_val,
    weight_decay=args.weight_decay,
    scheduler=args.scheduler,
    scheduler_step=args.scheduler_step,
    scheduler_gamma=args.scheduler_gamma,
    gp_lambda=args.gp_lambda,
    patience=args.patience,
    pretrain_class_weighted=args.pretrain_class_weighted,
    pretrain_focal_gamma=args.pretrain_focal_gamma,
    bc_focal_gamma=args.bc_focal_gamma,
    kd_teacher=args.kd_teacher,
    kd_alpha=args.kd_alpha,
    kd_temperature=args.kd_temperature,
    trajectories_sources=traj_paths,
    training_command=" ".join(sys.argv),
    )
    Path(args.out_dir, "train_summary.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    # Emit a compact JSON line with the keys the sweep expects
    summary = {
        "num_samples": metrics.get("num_samples"),
        "split": metrics.get("split"),
        "accuracy_pretrain_train": metrics.get("accuracy_pretrain_train"),
        "accuracy_pretrain_val": metrics.get("accuracy_pretrain_val"),
        "accuracy_final_train": metrics.get("accuracy_final_train"),
        "accuracy_final_val": metrics.get("accuracy_final_val"),
        "total_seconds": metrics.get("total_seconds"),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
