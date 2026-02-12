"""Pretrain the Actor-Critic on behavioral cloning data.

Loads human demonstration recordings and trains the actor head
with BCE loss to give PPO a non-random starting policy.

Run directly::

    python -m player.bc_pretrain [--epochs 30] [--lr 0.001]
"""

from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from player.model import ActorCritic

_RECORDINGS_DIR = os.path.join(os.path.dirname(__file__), "recordings")
_CHECKPOINTS_DIR = os.path.join(os.path.dirname(__file__), "checkpoints")


class BCDataset(Dataset):
    """Loads all .npz demonstration files into memory."""

    def __init__(self, recordings_dir: str = _RECORDINGS_DIR):
        self.visuals: list[np.ndarray] = []
        self.states: list[np.ndarray] = []
        self.actions: list[np.ndarray] = []

        files = sorted(glob.glob(os.path.join(recordings_dir, "*.npz")))
        if not files:
            raise FileNotFoundError(
                f"No recordings in {recordings_dir}. "
                f"Run 'python main.py --mode record' first.")

        for path in files:
            try:
                data = np.load(path)
                # data['visuals'] is (N, 1, 84, 84)
                # data['states'] is (N, 7)
                # data['actions'] is (N, 3)
                self.visuals.append(data['visuals'])
                self.states.append(data['states'])
                self.actions.append(data['actions'])
            except Exception as e:
                print(f"[BC] Error loading {path}: {e}")

        if not self.states:
            raise ValueError("No valid data found in recordings.")

        # Concatenate all sessions
        self.visuals_t = torch.tensor(np.concatenate(self.visuals), dtype=torch.float32)
        self.states_t = torch.tensor(np.concatenate(self.states), dtype=torch.float32)
        self.actions_t = torch.tensor(np.concatenate(self.actions), dtype=torch.float32)

        # Class balance
        pos = self.actions_t.sum(dim=0)
        neg = len(self.actions_t) - pos
        self.pos_weight = neg / pos.clamp(min=1.0)

        print(f"[BC] Loaded {len(self)} samples from {len(files)} file(s)")

    def __len__(self):
        return len(self.states_t)

    def __getitem__(self, idx):
        return self.visuals_t[idx], self.states_t[idx], self.actions_t[idx]


def pretrain(epochs: int = 30, lr: float = 1e-3, batch_size: int = 64):
    """Pretrain actor-critic on BC data, saving weights for PPO."""

    dataset = BCDataset()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ActorCritic().to(device)
    pos_weight = dataset.pos_weight.to(device)

    # Only train actor head + backbone (not critic)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    os.makedirs(_CHECKPOINTS_DIR, exist_ok=True)
    bc_path = os.path.join(_CHECKPOINTS_DIR, "bc_actor_critic.pt")

    print(f"[BC] Pretraining for {epochs} epochs on {device}")

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        correct = torch.zeros(3)
        total = 0

        for visuals, states, actions in loader:
            visuals = visuals.to(device)
            states = states.to(device)
            actions = actions.to(device)

            logits, _ = model(visuals, states)
            
            # BCE with logits and pos_weight for class imbalance
            loss = nn.functional.binary_cross_entropy_with_logits(
                logits, actions, pos_weight=pos_weight)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * len(states)
            preds = (torch.sigmoid(logits) > 0.5).float().cpu()
            correct += (preds == actions.cpu()).sum(dim=0)
            total += len(states)

        avg_loss = total_loss / total
        acc = correct / total
        print(f"Epoch {epoch:3d}/{epochs} | loss={avg_loss:.4f} | "
              f"acc L:{acc[0]:.1%} R:{acc[1]:.1%} P:{acc[2]:.1%}")

    # Save BC checkpoint
    torch.save({
        "model_state_dict": model.state_dict(),
        "epochs": epochs,
    }, bc_path)
    print(f"[BC] Saved pretrained weights → {bc_path}")

    # Also save as the PPO checkpoint so training can start from here
    ppo_path = os.path.join(_CHECKPOINTS_DIR, "ppo_pinball.pt")
    torch.save({
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "total_updates": 0,
        "episode_rewards": [],
    }, ppo_path)
    print(f"[BC] Also saved as PPO starting point → {ppo_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pretrain Actor-Critic on human demos")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch", type=int, default=64)
    args = parser.parse_args()
    pretrain(epochs=args.epochs, lr=args.lr, batch_size=args.batch)
