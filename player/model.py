"""Multi-Modal Actor-Critic for PPO-based pinball play.

Architecture:
  Vision Branch (CNN): 84×84 diff mask → 128-d feature
  State Branch  (MLP): 7-float ball state → 64-d feature
  Decision Head:       192-d fused → Actor (3 logits) + Critic (1 value)

Also includes the simple PinballNet MLP for backward compatibility,
and preprocessing utilities.
"""

import os

import cv2
import torch
import torch.nn as nn
import numpy as np


# ---------- Preprocessing ------------------------------------------------

VEL_SCALE = 1000.0
ACC_SCALE = 50000.0
DIFF_SIZE = 84  # Input resolution for CNN


def preprocess_state(ball_stats: dict, frame_w: int, frame_h: int) -> np.ndarray | None:
    """Convert raw tracker output into a normalized 7-float state vector.

    Returns None if the ball position is unknown.
    """
    pos = ball_stats.get("pos")
    if pos is None:
        return None

    x = pos[0] / max(frame_w, 1)
    y = pos[1] / max(frame_h, 1)

    vel = ball_stats.get("velocity", (0.0, 0.0))
    vx = vel[0] / VEL_SCALE
    vy = vel[1] / VEL_SCALE

    acc = ball_stats.get("acceleration", (0.0, 0.0))
    ax = acc[0] / ACC_SCALE
    ay = acc[1] / ACC_SCALE

    conf = ball_stats.get("confidence", 0.0)

    return np.array([x, y, vx, vy, ax, ay, conf], dtype=np.float32)


def preprocess_diff(diff_frame: np.ndarray) -> np.ndarray:
    """Resize a diff mask to 84×84 and normalize to [0, 1].

    Args:
        diff_frame: Grayscale diff image (any size)

    Returns:
        np.ndarray of shape (84, 84), float32, range [0, 1]
    """
    if diff_frame is None:
        return np.zeros((DIFF_SIZE, DIFF_SIZE), dtype=np.float32)

    # Ensure grayscale
    if len(diff_frame.shape) == 3:
        diff_frame = cv2.cvtColor(diff_frame, cv2.COLOR_BGR2GRAY)

    resized = cv2.resize(diff_frame, (DIFF_SIZE, DIFF_SIZE),
                         interpolation=cv2.INTER_AREA)
    return resized.astype(np.float32) / 255.0


# ---------- Simple MLP (backward compat with BC trainer) -----------------

class PinballNet(nn.Module):
    """Simple MLP that maps game state to binary actions (for BC)."""

    def __init__(self, input_dim: int = 7, hidden: int = 128, output_dim: int = 3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden // 2),
            nn.ReLU(),
            nn.Linear(hidden // 2, output_dim),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ---------- Vision Branch (CNN) ------------------------------------------

class VisionBranch(nn.Module):
    """3-layer CNN processing the 84×84 diff mask.

    Architecture follows the Nature DQN paper (Mnih et al., 2015)
    but adapted for single-channel input.
    """

    def __init__(self, out_features: int = 512):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=8, stride=4),   # 84→20
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),  # 20→9
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),  # 9→7
            nn.ReLU(),
        )
        # 64 * 7 * 7 = 3136
        self.fc = nn.Linear(3136, out_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Args: x shape [batch, 1, 84, 84]. Returns [batch, out_features]."""
        h = self.conv(x)
        h = h.reshape(h.size(0), -1)
        return torch.relu(self.fc(h))


# ---------- State Branch (MLP) -------------------------------------------

class StateBranch(nn.Module):
    """2-layer MLP processing the 7-float ball state vector."""

    def __init__(self, input_dim: int = 7, out_features: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, out_features),
            nn.ReLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Args: x shape [batch, 7]. Returns [batch, out_features]."""
        return self.net(x)


# ---------- Multi-Modal Actor-Critic for PPO ------------------------------

class ActorCritic(nn.Module):
    """Late-fusion multi-modal Actor-Critic.

    Fuses Vision (CNN on diff mask) + State (MLP on ball tracking)
    into a shared decision representation, then splits into
    actor (action logits) and critic (state value) heads.
    """

    VISION_DIM = 512
    STATE_DIM = 128
    FUSED_DIM = VISION_DIM + STATE_DIM  # 640

    def __init__(self, state_dim: int = 7, n_actions: int = 3):
        super().__init__()

        self.vision = VisionBranch(out_features=self.VISION_DIM)
        self.state = StateBranch(input_dim=state_dim, out_features=self.STATE_DIM)

        # Decision head (fused)
        self.decision = nn.Sequential(
            nn.Linear(self.FUSED_DIM, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
        )

        self.actor = nn.Linear(256, n_actions)
        self.critic = nn.Linear(256, 1)

        self.n_actions = n_actions

    def forward(self, diff_img: torch.Tensor, state_vec: torch.Tensor):
        """Forward pass.

        Args:
            diff_img:  [batch, 1, 84, 84] normalized diff mask
            state_vec: [batch, 7] ball state

        Returns:
            logits: [batch, n_actions]
            value:  [batch]
        """
        v_feat = self.vision(diff_img)
        s_feat = self.state(state_vec)
        fused = torch.cat([v_feat, s_feat], dim=-1)
        decision = self.decision(fused)

        logits = self.actor(decision)
        value = self.critic(decision).squeeze(-1)
        return logits, value

    def get_action_and_value(self, diff_img: torch.Tensor, state_vec: torch.Tensor,
                             action: torch.Tensor | None = None):
        """Sample actions and compute log-probs + entropy + value.

        Args:
            diff_img:  [batch, 1, 84, 84]
            state_vec: [batch, 7]
            action:    optional pre-chosen action [batch, n_actions]

        Returns:
            action, log_prob, entropy, value
        """
        logits, value = self.forward(diff_img, state_vec)
        probs = torch.sigmoid(logits)

        dist = torch.distributions.Bernoulli(probs=probs)

        if action is None:
            action = dist.sample()

        log_prob = dist.log_prob(action).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)

        return action, log_prob, entropy, value

    def get_value(self, diff_img: torch.Tensor, state_vec: torch.Tensor) -> torch.Tensor:
        """Get state value only (for bootstrapping)."""
        v_feat = self.vision(diff_img)
        s_feat = self.state(state_vec)
        fused = torch.cat([v_feat, s_feat], dim=-1)
        decision = self.decision(fused)
        return self.critic(decision).squeeze(-1)
