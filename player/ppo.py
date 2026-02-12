"""PPO (Proximal Policy Optimization) for online pinball training.

Supports the multi-modal ActorCritic (diff mask + ball state).
Collects rollouts during live gameplay, then updates the actor-critic.

Usage:
    ppo = PPOTrainer(model, device)
    ...
    ppo.store_transition(diff_frame, state, action, reward, value, log_prob, done)
    ...
    if ppo.ready():
        ppo.update()
"""

from __future__ import annotations

import os

import numpy as np
import torch
import torch.nn as nn

from player.model import ActorCritic

_CHECKPOINTS_DIR = os.path.join(os.path.dirname(__file__), "checkpoints")


class RolloutBuffer:
    """Stores transitions for one rollout (multi-modal)."""

    def __init__(self):
        self.diff_frames: list[np.ndarray] = []  # 84×84 float32
        self.states: list[np.ndarray] = []        # 7-float
        self.actions: list[np.ndarray] = []
        self.rewards: list[float] = []
        self.values: list[float] = []
        self.log_probs: list[float] = []
        self.dones: list[bool] = []

    def store(self, diff_frame: np.ndarray, state: np.ndarray, action: np.ndarray,
              reward: float, value: float, log_prob: float, done: bool):
        self.diff_frames.append(diff_frame)
        self.states.append(state)
        self.actions.append(action)
        self.rewards.append(reward)
        self.values.append(value)
        self.log_probs.append(log_prob)
        self.dones.append(done)

    def __len__(self):
        return len(self.states)

    def clear(self):
        self.diff_frames.clear()
        self.states.clear()
        self.actions.clear()
        self.rewards.clear()
        self.values.clear()
        self.log_probs.clear()
        self.dones.clear()


class PPOTrainer:
    """Online PPO trainer for the multi-modal actor-critic."""

    # ---- Hyperparameters ----
    ROLLOUT_LENGTH = 2048     # Steps before update (increased for long-term credit)
    PPO_EPOCHS = 8            # Update passes per rollout
    MINIBATCH_SIZE = 256
    CLIP_EPSILON = 0.2
    GAMMA = 0.99
    GAE_LAMBDA = 0.95
    LR = 3e-4
    ENTROPY_COEFF = 0.01      # Encourage exploration
    VALUE_COEFF = 0.5
    MAX_GRAD_NORM = 0.5

    # ---- Reward shaping ----
    SCORE_REWARD_SCALE = 0.002  # 1 reward per 1000 in-game points
    BALL_LOST_PENALTY = -69.0  # MASSIVE penalty for losing ball (applied ONCE)
    FLIPPER_PENALTY = -0.01   # Increased: discourages spam without preventing all flipping
    SURVIVAL_BONUS = 0.0      # Small reward for each frame alive while PLAYING
    LAUNCH_REWARD = 35.0        # Reward for successfully launching the ball into play
    LAUNCH_IDLE_PENALTY = -1.0  # Penalty per frame for staying in LAUNCHING state

    def __init__(self, model: ActorCritic, device: torch.device):
        self.model = model
        self.device = device
        self.optimizer = torch.optim.Adam(model.parameters(), lr=self.LR)
        self.buffer = RolloutBuffer()

        self.total_updates = 0
        self.episode_reward = 0.0
        self.episode_rewards: list[float] = []

        os.makedirs(_CHECKPOINTS_DIR, exist_ok=True)

    def compute_reward(self, score_delta: int, ball_lost: bool, action: np.ndarray,
                       launched: bool = False, is_launching: bool = False) -> float:
        """Compute shaped reward from game signals."""
        reward = score_delta * self.SCORE_REWARD_SCALE

        if launched:
            reward += self.LAUNCH_REWARD

        if is_launching:
            reward += self.LAUNCH_IDLE_PENALTY

        if ball_lost:
            reward += self.BALL_LOST_PENALTY
        else:
            # Survival bonus for staying alive
            reward += self.SURVIVAL_BONUS

        # Light flipper usage penalty (discourages spam, not all usage)
        if action is not None:
            if action[0] > 0.5: reward += self.FLIPPER_PENALTY
            if action[1] > 0.5: reward += self.FLIPPER_PENALTY

        return reward

    def store_transition(self, diff_frame: np.ndarray, state: np.ndarray,
                         action: np.ndarray, reward: float, value: float,
                         log_prob: float, done: bool):
        """Store a single transition (multi-modal)."""
        self.buffer.store(diff_frame, state, action, reward, value, log_prob, done)
        self.episode_reward += reward

        if done:
            self.episode_rewards.append(self.episode_reward)
            self.episode_reward = 0.0

    def ready(self) -> bool:
        return len(self.buffer) >= self.ROLLOUT_LENGTH

    def update(self) -> dict:
        """Run PPO update on current rollout buffer."""
        buf = self.buffer
        n = len(buf)
        if n == 0:
            return {}

        # Convert to tensors
        # Diff frames: [N, 84, 84] → [N, 1, 84, 84]
        diff_frames = torch.tensor(
            np.array(buf.diff_frames), dtype=torch.float32,
            device=self.device).unsqueeze(1)
        states = torch.tensor(
            np.array(buf.states), dtype=torch.float32,
            device=self.device)
        actions = torch.tensor(
            np.array(buf.actions), dtype=torch.float32,
            device=self.device)
        old_log_probs = torch.tensor(
            buf.log_probs, dtype=torch.float32,
            device=self.device)
        rewards = buf.rewards
        values = buf.values
        dones = buf.dones

        # ---- Compute GAE advantages ----
        advantages = np.zeros(n, dtype=np.float32)
        returns = np.zeros(n, dtype=np.float32)
        last_gae = 0.0

        with torch.no_grad():
            next_value = self.model.get_value(
                diff_frames[-1:], states[-1:]).item()

        for t in reversed(range(n)):
            if t == n - 1:
                next_val = next_value
                next_non_terminal = 1.0 - float(dones[t])
            else:
                next_val = values[t + 1]
                next_non_terminal = 1.0 - float(dones[t])

            delta = rewards[t] + self.GAMMA * next_val * next_non_terminal - values[t]
            last_gae = delta + self.GAMMA * self.GAE_LAMBDA * next_non_terminal * last_gae
            advantages[t] = last_gae
            returns[t] = advantages[t] + values[t]

        advantages_t = torch.tensor(advantages, dtype=torch.float32,
                                    device=self.device)
        returns_t = torch.tensor(returns, dtype=torch.float32,
                                 device=self.device)

        # Normalize advantages
        advantages_t = (advantages_t - advantages_t.mean()) / (advantages_t.std() + 1e-8)

        # ---- PPO epochs ----
        total_policy_loss = 0.0
        total_value_loss = 0.0
        total_entropy = 0.0
        n_updates = 0

        indices = np.arange(n)
        for _ in range(self.PPO_EPOCHS):
            np.random.shuffle(indices)
            for start in range(0, n, self.MINIBATCH_SIZE):
                end = min(start + self.MINIBATCH_SIZE, n)
                mb_idx = indices[start:end]

                mb_diff = diff_frames[mb_idx]
                mb_states = states[mb_idx]
                mb_actions = actions[mb_idx]
                mb_old_log_probs = old_log_probs[mb_idx]
                mb_advantages = advantages_t[mb_idx]
                mb_returns = returns_t[mb_idx]

                # Forward pass (multi-modal)
                _, new_log_probs, entropy, new_values = \
                    self.model.get_action_and_value(mb_diff, mb_states, mb_actions)

                # Policy loss (clipped surrogate)
                ratio = torch.exp(new_log_probs - mb_old_log_probs)
                surr1 = ratio * mb_advantages
                surr2 = torch.clamp(ratio, 1.0 - self.CLIP_EPSILON,
                                    1.0 + self.CLIP_EPSILON) * mb_advantages
                policy_loss = -torch.min(surr1, surr2).mean()

                # Value loss
                value_loss = nn.functional.mse_loss(new_values, mb_returns)

                # Entropy bonus
                entropy_loss = -entropy.mean()

                # Total loss
                loss = (policy_loss
                        + self.VALUE_COEFF * value_loss
                        + self.ENTROPY_COEFF * entropy_loss)

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), self.MAX_GRAD_NORM)
                self.optimizer.step()

                total_policy_loss += policy_loss.item()
                total_value_loss += value_loss.item()
                total_entropy += (-entropy_loss.item())
                n_updates += 1

        self.total_updates += 1
        self.buffer.clear()

        stats = {
            "policy_loss": total_policy_loss / max(n_updates, 1),
            "value_loss": total_value_loss / max(n_updates, 1),
            "entropy": total_entropy / max(n_updates, 1),
            "total_updates": self.total_updates,
            "rollout_steps": n,
        }

        if self.episode_rewards:
            stats["mean_episode_reward"] = np.mean(self.episode_rewards[-10:])

        # Checkpoint every 10 updates
        if self.total_updates % 10 == 0:
            self.save_checkpoint()

        return stats

    def save_checkpoint(self):
        path = os.path.join(_CHECKPOINTS_DIR, "ppo_pinball.pt")
        torch.save({
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "total_updates": self.total_updates,
            "episode_rewards": self.episode_rewards,
        }, path)
        print(f"[PPO] Checkpoint saved (update {self.total_updates})")

    def load_checkpoint(self) -> bool:
        path = os.path.join(_CHECKPOINTS_DIR, "ppo_pinball.pt")
        if not os.path.exists(path):
            return False
        try:
            ckpt = torch.load(path, map_location=self.device, weights_only=True)
            self.model.load_state_dict(ckpt["model_state_dict"])
            self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            self.total_updates = ckpt.get("total_updates", 0)
            self.episode_rewards = ckpt.get("episode_rewards", [])
            print(f"[PPO] Resumed from update {self.total_updates}")
            return True
        except Exception as e:
            print(f"[PPO] Failed to load checkpoint: {e}")
            return False
