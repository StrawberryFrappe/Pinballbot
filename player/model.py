"""Multi-Modal Actor-Critic for PPO-based pinball play.

The architecture follows a 4-block vertical hierarchy:

Block 1: YOLO v8 Tracker (External Sensor)
   - Provides: [x, y, vx, vy, ax, ay, confidence]

Block 2: Diff Mask Generation (External Sensor)
   - Provides: 84x84 temporal difference mask capturing motion/lighting.

Block 3: State Branch (MLP)
   - Processes Block 1 output into a feature vector.

Block 4: Vision Branch (CNN)
   - Processes Block 2 output into a feature vector.

Decision Head (Fusion):
   - Fuses Block 3 & 4 into an Actor (Actions) and Critic (Value).
"""

import cv2
import torch
import torch.nn as nn
import numpy as np


# ---------- Preprocessing ------------------------------------------------

VEL_SCALE = 1000.0
ACC_SCALE = 50000.0
DIFF_SIZE = 84


def preprocess_state(ball_stats: dict, frame_w: int, frame_h: int) -> np.ndarray | None:
    """Convert Block 1 (YOLO) output into a normalized 7-float state vector."""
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
    """Prepare Block 2 (Diff Mask) for Block 4 (CNN)."""
    if diff_frame is None:
        return np.zeros((DIFF_SIZE, DIFF_SIZE), dtype=np.float32)

    if len(diff_frame.shape) == 3:
        diff_frame = cv2.cvtColor(diff_frame, cv2.COLOR_BGR2GRAY)

    resized = cv2.resize(diff_frame, (DIFF_SIZE, DIFF_SIZE),
                         interpolation=cv2.INTER_AREA)
    return resized.astype(np.float32) / 255.0


# ---------- Block 4: Vision Branch (CNN) ---------------------------------

class VisionBranch(nn.Module):
    """Processes Block 2 (Diff Mask) to capture motion and lighting."""

    def __init__(self, out_features: int = 512):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=8, stride=4),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.ReLU(),
        )
        self.fc = nn.Linear(3136, out_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv(x)
        h = h.reshape(h.size(0), -1)
        return torch.relu(self.fc(h))


# ---------- Block 3: State Branch (MLP) ----------------------------------

class StateBranch(nn.Module):
    """Processes Block 1 (YOLO) ball coordinates."""

    def __init__(self, input_dim: int = 7, out_features: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, out_features),
            nn.ReLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ---------- Block 4: ActorCritic (Decision Head) -------------------------

class ActorCritic(nn.Module):
    """Fuses Block 3 (State) and Block 4 (Vision) into actions."""

    VISION_DIM = 512
    STATE_DIM = 128
    FUSED_DIM = VISION_DIM + STATE_DIM

    def __init__(self, state_dim: int = 7, n_actions: int = 3):
        super().__init__()

        self.vision = VisionBranch(out_features=self.VISION_DIM)
        self.state = StateBranch(input_dim=state_dim, out_features=self.STATE_DIM)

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
        fused = torch.cat([self.vision(diff_img), self.state(state_vec)], dim=-1)
        decision = self.decision(fused)
        return self.actor(decision), self.critic(decision).squeeze(-1)

    def get_action_and_value(self, diff_img: torch.Tensor, state_vec: torch.Tensor,
                             action: torch.Tensor | None = None):
        logits, value = self.forward(diff_img, state_vec)
        dist = torch.distributions.Bernoulli(probs=torch.sigmoid(logits))
        if action is None:
            action = dist.sample()
        return action, dist.log_prob(action).sum(dim=-1), dist.entropy().sum(dim=-1), value

    def get_value(self, diff_img: torch.Tensor, state_vec: torch.Tensor) -> torch.Tensor:
        fused = torch.cat([self.vision(diff_img), self.state(state_vec)], dim=-1)
        return self.critic(self.decision(fused)).squeeze(-1)
