"""Tests for launch reward in PPO trainer."""

import os
import sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
from player.model import ActorCritic
from player.ppo import PPOTrainer


def test_launch_reward_positive():
    """LAUNCH_REWARD must be positive."""
    device = torch.device("cpu")
    model = ActorCritic()
    trainer = PPOTrainer(model, device)
    assert trainer.LAUNCH_REWARD > 0, f"Expected positive, got {trainer.LAUNCH_REWARD}"
    print("[PASS] test_launch_reward_positive")


def test_launched_gives_higher_reward():
    """compute_reward(launched=True) should return more than launched=False."""
    device = torch.device("cpu")
    model = ActorCritic()
    trainer = PPOTrainer(model, device)

    action = np.zeros(3, dtype=np.float32)
    r_normal = trainer.compute_reward(score_delta=0, ball_lost=False, action=action, launched=False)
    r_launch = trainer.compute_reward(score_delta=0, ball_lost=False, action=action, launched=True)

    assert r_launch > r_normal, f"Expected launch reward ({r_launch}) > normal ({r_normal})"
    assert r_launch - r_normal == trainer.LAUNCH_REWARD
    print("[PASS] test_launched_gives_higher_reward")


def test_backward_compatible_default():
    """compute_reward() without launched kwarg should still work."""
    device = torch.device("cpu")
    model = ActorCritic()
    trainer = PPOTrainer(model, device)

    action = np.zeros(3, dtype=np.float32)
    r = trainer.compute_reward(score_delta=0, ball_lost=False, action=action)
    # Should equal survival bonus only (no flipper penalty with zeros, no launch)
    assert abs(r - trainer.SURVIVAL_BONUS) < 1e-6
    print("[PASS] test_backward_compatible_default")


if __name__ == "__main__":
    test_launch_reward_positive()
    test_launched_gives_higher_reward()
    test_backward_compatible_default()
    print("\nAll launch reward tests passed!")
