from __future__ import annotations

"""Simple Deep Q-Network utilities for AutoEDA policy learning."""

from collections import deque
import random
from typing import Deque, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim


class DQN(nn.Module):
    """Small feed-forward network returning Q-values for each action."""

    def __init__(self, input_dim: int, output_dim: int, hidden_dim: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        return self.net(x)


class ReplayBuffer:
    """A very small replay buffer for experience replay."""

    def __init__(self, capacity: int = 1000) -> None:
        self.buffer: Deque[Tuple[np.ndarray, int, float, np.ndarray, bool]] = deque(maxlen=capacity)

    def push(self, state: np.ndarray, action: int, reward: float, next_state: np.ndarray, done: bool) -> None:
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = map(np.array, zip(*batch))
        return states, actions, rewards, next_states, dones.astype(np.float32)

    def __len__(self) -> int:  # pragma: no cover - trivial
        return len(self.buffer)


def optimize(model: DQN, optimizer: optim.Optimizer, batch: Tuple[np.ndarray, ...], gamma: float) -> float:
    """One optimisation step on a batch of experiences."""
    states, actions, rewards, next_states, dones = batch
    states_t = torch.tensor(states, dtype=torch.float32)
    actions_t = torch.tensor(actions, dtype=torch.long)
    rewards_t = torch.tensor(rewards, dtype=torch.float32)
    next_states_t = torch.tensor(next_states, dtype=torch.float32)
    dones_t = torch.tensor(dones, dtype=torch.float32)

    q_values = model(states_t).gather(1, actions_t.unsqueeze(1)).squeeze(1)
    next_q = model(next_states_t).max(1)[0]
    target = rewards_t + gamma * next_q * (1 - dones_t)
    loss = nn.functional.mse_loss(q_values, target.detach())

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return float(loss.item())
