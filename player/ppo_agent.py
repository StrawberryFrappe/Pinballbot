"""Unified PinballAgent: Decides actions using the 4-block architecture.

Block 1 (YOLO) + Block 2 (Diff) -> Block 3 (State) + Block 4 (Vision) -> Decision.

In training mode, it stores transitions and optimizes weights via PPO.
In play mode, it performs inference only.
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
    """Unified agent implementing the 4-block decision logic."""

    def __init__(self, hwnd: int, training: bool = False):
        self.training = training
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[PinballAgent] Device: {self.device} | Mode: {'TRAIN' if training else 'PLAY'}")

        self.model = ActorCritic().to(self.device)
        self.input = InputController(hwnd)

        self._trainer: PPOTrainer | None = None
        if training:
            self._trainer = PPOTrainer(self.model, self.device)
            self._trainer.load_checkpoint()
        else:
            trainer = PPOTrainer(self.model, self.device)
            trainer.load_checkpoint()
            self.model.eval()

        # Storage for the current step's metadata (to be used in observe() later)
        self._last_state_vec = None
        self._last_diff_processed = None
        self._last_action_np = None
        self._last_log_prob = None
        self._last_value = None

    def act(self, obs: Observation) -> tuple[bool, bool, bool]:
        """Decide an action based on the 4-block architecture.

        This method performs inference (Decision Head). If in training mode,
        it caches the results to be paired with a reward in observe().
        """
        left = right = plunger = False
        phase = obs.game_phase

        if phase == GamePhase.GAME_OVER:
            self.input.restart_game()
            return left, right, plunger

        # Preprocess Blocks 1 & 2
        state_vec = preprocess_state(obs.ball_stats, obs.game_w, obs.game_h)
        diff_processed = preprocess_diff(obs.diff)

        if phase in (GamePhase.LAUNCHING, GamePhase.PLAYING) and state_vec is not None:
            # Prepare tensors for late fusion
            diff_t = torch.tensor(diff_processed, device=self.device).unsqueeze(0).unsqueeze(0)
            state_t = torch.tensor(state_vec, device=self.device).unsqueeze(0)

            with torch.no_grad():
                # Blocks 3 & 4 + Decision Head
                action, log_prob, _, value = self.model.get_action_and_value(diff_t, state_t)

            action_np = action.squeeze(0).cpu().numpy()
            left, right, plunger = bool(action_np[0]), bool(action_np[1]), bool(action_np[2])

            if self.training:
                # Cache for the upcoming observe() call
                self._last_state_vec = state_vec
                self._last_diff_processed = diff_processed
                self._last_action_np = action_np
                self._last_log_prob = log_prob.item()
                self._last_value = value.item()

        self.input.apply_actions(left, right, plunger)
        return left, right, plunger

    def observe(self, signals: RewardSignals, game_phase: GamePhase):
        """Record the outcome of the last action taken.

        Restores the 'Reward Thief' by correctly pairing the last action with
        the resulting reward signal from the environment.
        """
        if not self.training or self._trainer is None or self._last_state_vec is None:
            return

        # Handle Ball Drained (Terminal Penalty)
        if signals.ball_drained:
            self._trainer.store_transition(
                self._last_diff_processed, self._last_state_vec, np.zeros(3),
                self._trainer.BALL_LOST_PENALTY, 0.0, 0.0, True,
            )
            print(f"[Agent] Ball drained - penalty {self._trainer.BALL_LOST_PENALTY}")

        # Compute Shaped Reward
        reward = self._trainer.compute_reward(
            signals.score_delta,
            ball_lost=False,
            action=self._last_action_np,
            launched=signals.launched,
            is_launching=(game_phase == GamePhase.LAUNCHING),
        )

        if signals.launched:
            print(f"[Agent] Launched! +{self._trainer.LAUNCH_REWARD}")
        if signals.score_delta > 0:
            print(f"[Agent] Score +{signals.score_delta} -> reward +{reward:.2f}")

        # Store transition for PPO rollout
        self._trainer.store_transition(
            self._last_diff_processed, self._last_state_vec, self._last_action_np,
            reward, self._last_value, self._last_log_prob, False,
        )

        if self._trainer.ready():
            self._trainer.update()

    def get_overlay_lines(self) -> list[str]:
        if self._trainer is None: return []
        lines = [f"Updates: {self._trainer.total_updates}"]
        if self._trainer.episode_rewards:
            avg = np.mean(self._trainer.episode_rewards[-5:])
            lines.append(f"Avg reward: {avg:.1f}")
        return lines

    def save(self):
        if self._trainer: self._trainer.save_checkpoint()

    def release(self):
        self.input.release_all()
