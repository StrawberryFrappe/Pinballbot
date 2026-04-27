"""Unified agent for both play and train modes.

Uses the 3-block ActorCritic architecture:
  Block 1 (VisionBranch) + Block 2 (StateBranch) → Block 3 (DecisionHead)

In play mode  (training=False): runs inference only, no gradient updates.
In train mode (training=True):  stores transitions and runs PPO updates.
"""

from __future__ import annotations

import numpy as np
import torch

from player.env import Observation, RewardSignals
from player.game_state import GamePhase
from player.input_controller import InputController
from player.model import ActorCritic, preprocess_state, preprocess_diff
from player.ppo import PPOTrainer


class PinballAgent:
    """Single agent interface for play and train modes.

    Args:
        hwnd:     Window handle for the game.
        training: If True, stores transitions and runs PPO updates.
    """

    def __init__(self, hwnd: int, training: bool = False):
        self.training = training
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[PinballAgent] Device: {self.device} | Mode: {'TRAIN' if training else 'PLAY'}")

        self.model = ActorCritic().to(self.device)
        self.input = InputController(hwnd)

        self._trainer: PPOTrainer | None = None
        if training:
            self._trainer = PPOTrainer(self.model, self.device)
            if not self._trainer.load_checkpoint():
                print("[PinballAgent] No checkpoint — starting fresh.")
        else:
            # In play mode, try to load PPO checkpoint for inference
            trainer = PPOTrainer(self.model, self.device)
            if trainer.load_checkpoint():
                print("[PinballAgent] Loaded checkpoint for inference.")
            else:
                print("[PinballAgent] No checkpoint found — using random weights.")
            self.model.eval()

    # ------------------------------------------------------------------ #

    def act(self, obs: Observation) -> tuple[bool, bool, bool]:
        """Decide action from observation, apply to game, optionally train.

        Returns:
            (left_flipper, right_flipper, plunger)
        """
        left = right = plunger = False
        phase = obs.game_phase

        if phase == GamePhase.GAME_OVER:
            self.input.restart_game()
            return left, right, plunger

        state_vec = preprocess_state(obs.ball_stats, obs.game_w, obs.game_h)
        diff_processed = preprocess_diff(obs.diff)

        if phase in (GamePhase.LAUNCHING, GamePhase.PLAYING) and state_vec is not None:
            diff_t = torch.tensor(diff_processed, device=self.device).unsqueeze(0).unsqueeze(0)
            state_t = torch.tensor(state_vec, device=self.device).unsqueeze(0)

            with torch.no_grad():
                action, log_prob, _, value = self.model.get_action_and_value(diff_t, state_t)

            action_np = action.squeeze(0).cpu().numpy()
            left = bool(action_np[0])
            right = bool(action_np[1])
            plunger = bool(action_np[2])

            if self.training and self._trainer is not None:
                self._record_transition(obs, state_vec, diff_processed,
                                        action_np, log_prob.item(), value.item())

        self.input.apply_actions(left, right, plunger)
        return left, right, plunger

    def get_overlay_lines(self) -> list[str]:
        """Returns debug lines for the render overlay (training stats)."""
        if self._trainer is None:
            return []
        lines = [f"Updates: {self._trainer.total_updates}"]
        if self._trainer.episode_rewards:
            avg = np.mean(self._trainer.episode_rewards[-5:])
            lines.append(f"Avg reward: {avg:.1f}")
        return lines

    def save(self):
        if self._trainer is not None:
            self._trainer.save_checkpoint()

    def release(self):
        self.input.release_all()

    # ------------------------------------------------------------------ #

    def _record_transition(self, obs: Observation, state_vec, diff_processed,
                           action_np, log_prob, value):
        signals: RewardSignals | None = getattr(obs, "_signals", None)
        if signals is None or self._trainer is None:
            return

        phase = obs.game_phase

        # Drain penalty — stored as a terminal transition
        if signals.ball_drained:
            self._trainer.store_transition(
                diff_processed, state_vec, np.zeros(3),
                self._trainer.BALL_LOST_PENALTY, 0.0, 0.0, True,
            )
            print(f"[Agent] Ball drained — penalty {self._trainer.BALL_LOST_PENALTY}")

        reward = self._trainer.compute_reward(
            signals.score_delta,
            ball_lost=False,
            action=action_np,
            launched=signals.launched,
            is_launching=(phase == GamePhase.LAUNCHING),
        )

        if signals.launched:
            print(f"[Agent] Launched! +{self._trainer.LAUNCH_REWARD:.1f}")
        if signals.score_delta > 0:
            scale = self._trainer.SCORE_REWARD_SCALE
            print(f"[Agent] Score +{signals.score_delta} → +{signals.score_delta * scale:.2f}")

        self._trainer.store_transition(
            diff_processed, state_vec, action_np,
            reward, value, log_prob, False,
        )

        if self._trainer.ready():
            self._trainer.update()
