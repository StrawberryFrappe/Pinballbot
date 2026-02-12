"""Behavioral cloning trainer for PinballNet.

Loads human demonstration recordings from ``player/recordings/*.jsonl``,
trains the MLP with binary cross-entropy loss, and saves the best
checkpoint to ``player/checkpoints/pinball_net.pt``.

Run directly::

    python -m player.trainer [--epochs 50] [--lr 0.001] [--batch 64]
"""

from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split

from player.model import PinballNet

_RECORDINGS_DIR = os.path.join(os.path.dirname(__file__), "recordings")
_CHECKPOINTS_DIR = os.path.join(os.path.dirname(__file__), "checkpoints")


# ---------- Dataset -------------------------------------------------------

class PinballDataset(Dataset):
    """Loads all JSONL demonstration files into memory."""

    def __init__(self, recordings_dir: str = _RECORDINGS_DIR):
        self.states: list[list[float]] = []
        self.actions: list[list[int]] = []

        files = sorted(glob.glob(os.path.join(recordings_dir, "*.jsonl")))
        if not files:
            raise FileNotFoundError(
                f"No recording files found in {recordings_dir}. "
                f"Run 'python main.py --mode record' first.")

        for path in files:
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    record = json.loads(line)
                    self.states.append(record["state"])
                    self.actions.append(record["action"])

        self.states_t = torch.tensor(self.states, dtype=torch.float32)
        self.actions_t = torch.tensor(self.actions, dtype=torch.float32)

        # Compute class balance for pos_weight
        pos_counts = self.actions_t.sum(dim=0)
        neg_counts = len(self.actions_t) - pos_counts
        # Avoid division by zero
        self.pos_weight = neg_counts / pos_counts.clamp(min=1.0)

        print(f"[Trainer] Loaded {len(self)} samples from {len(files)} file(s)")
        print(f"[Trainer] Action press rates: "
              f"Left {pos_counts[0]/len(self):.1%} | "
              f"Right {pos_counts[1]/len(self):.1%} | "
              f"Plunger {pos_counts[2]/len(self):.1%}")
        print(f"[Trainer] pos_weight: {self.pos_weight.tolist()}")

    def __len__(self):
        return len(self.states)

    def __getitem__(self, idx):
        return self.states_t[idx], self.actions_t[idx]


# ---------- Training -------------------------------------------------------

def train(epochs: int = 50, lr: float = 1e-3, batch_size: int = 64,
          val_split: float = 0.15):
    """Train PinballNet on recorded demonstrations."""

    dataset = PinballDataset()

    # Train / validation split
    val_size = max(1, int(len(dataset) * val_split))
    train_size = len(dataset) - val_size
    train_ds, val_ds = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Trainer] Device: {device}")

    model = PinballNet().to(device)
    pos_weight = dataset.pos_weight.to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    # Since we use BCEWithLogitsLoss (which includes sigmoid internally),
    # we need a version of the model WITHOUT the final Sigmoid.
    # Alternatively, we can use BCELoss with the model as-is.
    # Let's use BCELoss since our model already has Sigmoid.
    criterion = nn.BCELoss(
        weight=None  # per-sample weighting handled differently
    )
    # Actually, let's build a custom weighted BCE since BCELoss doesn't
    # have pos_weight. We'll implement it manually.
    def weighted_bce(pred, target):
        # Per-class weighting to counteract imbalance
        # pos_weight amplifies the loss on positive samples
        loss = -pos_weight * target * torch.log(pred.clamp(min=1e-7)) \
               - (1 - target) * torch.log((1 - pred).clamp(min=1e-7))
        return loss.mean()

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=5)

    os.makedirs(_CHECKPOINTS_DIR, exist_ok=True)
    best_val_loss = float("inf")
    best_path = os.path.join(_CHECKPOINTS_DIR, "pinball_net.pt")

    print(f"\n[Trainer] Training for {epochs} epochs "
          f"({train_size} train / {val_size} val)")
    print("-" * 65)

    for epoch in range(1, epochs + 1):
        # ---- Train ----
        model.train()
        train_loss = 0.0
        for states, actions in train_loader:
            states, actions = states.to(device), actions.to(device)
            preds = model(states)
            loss = weighted_bce(preds, actions)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(states)
        train_loss /= train_size

        # ---- Validate ----
        model.eval()
        val_loss = 0.0
        correct = torch.zeros(3)
        total = 0
        with torch.no_grad():
            for states, actions in val_loader:
                states, actions = states.to(device), actions.to(device)
                preds = model(states)
                loss = weighted_bce(preds, actions)
                val_loss += loss.item() * len(states)
                # Accuracy per action
                predicted = (preds > 0.5).float().cpu()
                correct += (predicted == actions.cpu()).sum(dim=0)
                total += len(states)
        val_loss /= val_size
        acc = correct / max(total, 1)

        scheduler.step(val_loss)

        # ---- Log ----
        lr_now = optimizer.param_groups[0]["lr"]
        print(f"Epoch {epoch:3d}/{epochs} | "
              f"train_loss={train_loss:.4f} | "
              f"val_loss={val_loss:.4f} | "
              f"acc L:{acc[0]:.2%} R:{acc[1]:.2%} P:{acc[2]:.2%} | "
              f"lr={lr_now:.1e}")

        # ---- Checkpoint ----
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save({
                "model_state_dict": model.state_dict(),
                "epoch": epoch,
                "val_loss": val_loss,
                "accuracy": acc.tolist(),
            }, best_path)
            print(f"  → Saved best model (val_loss={val_loss:.4f})")

    print("-" * 65)
    print(f"[Trainer] Best val_loss={best_val_loss:.4f}")
    print(f"[Trainer] Checkpoint saved to {best_path}")


# ---------- CLI ------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train PinballNet on human demos")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch", type=int, default=64)
    args = parser.parse_args()
    train(epochs=args.epochs, lr=args.lr, batch_size=args.batch)
