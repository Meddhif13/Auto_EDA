from __future__ import annotations

"""Run the AutoEDA pipeline using a trained RL policy."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

try:  # pragma: no cover - torch is optional for tests
    import torch  # type: ignore
except ModuleNotFoundError:  # pragma: no cover - env without torch
    torch = None  # type: ignore

from learning.rl.env import AutoEDAEnv, ACTIONS

try:  # pragma: no cover - optional torch
    from learning.rl.dqn import DQN
except ModuleNotFoundError:  # pragma: no cover - env without torch
    DQN = None  # type: ignore
from logs.logger import EDALogger


def load_model(path: str, input_dim: int, output_dim: int) -> DQN:
    """Load a trained DQN model from ``path``.

    When PyTorch is unavailable a clear error is raised so that callers may
    handle the situation (e.g. by skipping RL-based tests)."""

    if torch is None or DQN is None:
        raise RuntimeError("PyTorch is required to load RL models")
    model = DQN(input_dim, output_dim)
    state = torch.load(path, map_location="cpu")
    model.load_state_dict(state)
    model.eval()
    return model


def run(dataset: str, model_path: str, max_steps: int = 50, reward_type: str = "coverage", target: str | None = None) -> Path:
    if torch is None:
        raise RuntimeError("PyTorch is required to run RL policies")
    df = pd.read_csv(dataset)
    env = AutoEDAEnv(df, reward_type=reward_type, target=target)
    model = load_model(model_path, env.state_dim, len(ACTIONS))
    logger = EDALogger("rl_v0")

    state = env.reset()
    step = 0
    done = False

    while not done and step < max_steps:
        with torch.no_grad():
            action_idx = int(torch.argmax(model(torch.tensor(state, dtype=torch.float32))))
        next_state, reward, done, info = env.step(action_idx)
        logger.log_step(
            step,
            info.metadata_before,
            {"action": info.action, "column": info.column},
            {"reward": reward},
            info.metadata_after,
        )
        state = next_state
        step += 1

    if target and target in env.df.columns:
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.model_selection import cross_val_score

        X = env.df.drop(columns=[target]).select_dtypes(include=[np.number]).fillna(0)
        y = env.df[target]
        if not X.empty:
            clf = RandomForestClassifier(n_estimators=10, random_state=0)
            acc = float(cross_val_score(clf, X, y, cv=3).mean())
            logger.session["downstream_accuracy"] = acc

    logger.save()
    return Path(logger.log_dir) / f"{logger.session['session_id']}.json"


def main() -> None:  # pragma: no cover - CLI
    parser = argparse.ArgumentParser(description="Run RL-based AutoEDA pipeline")
    parser.add_argument("dataset", help="CSV dataset to process")
    parser.add_argument("model", help="Path to trained RL model")
    parser.add_argument("--max-steps", type=int, default=50)
    parser.add_argument("--reward-type", default="coverage", choices=["coverage", "downstream"], help="Reward strategy")
    parser.add_argument("--target", help="Target column for downstream eval", default=None)
    args = parser.parse_args()

    run(args.dataset, args.model, max_steps=args.max_steps, reward_type=args.reward_type, target=args.target)


if __name__ == "__main__":  # pragma: no cover
    main()
