"""PPO Agent: encapsulates the train-mode loop logic from main.py.

Owns the ActorCritic model, PPOTrainer, and InputController.
Exposes a clean act(obs) -> action interface consistent with PinballAgent.
"""

from __future__ import annotations

import numpy as np
import torch

from player.env import Observation, RewardSignals
from player.game_state import GamePhase
from player.input_controller import InputController
from player.model import ActorCritic, preprocess_state, preprocess_diff
from player.ppo import PPOTrainer


class PPOAgent:
    """Online PPO agent that acts and learns from live gameplay.

    All reward calculation, transition storage, and update logic
    that previously lived in main.py now lives here.
    """

    def __init__(self, hwnd: int):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[PPOAgent] Device: {self.device}")

        self.model = ActorCritic().to(self.device)
        self.trainer = PPOTrainer(self.model, self.device)
        self.input = InputController(hwnd)

        if not self.trainer.load_checkpoint():
            print("[PPOAgent] No checkpoint found — starting fresh.")

    def act(self, obs: Observation) -> tuple[bool, bool, bool]:
        """Decide action, store transition, trigger update when ready.

        Returns:
            (left_flipper, right_flipper, plunger)
        """
        phase = obs.game_phase
        left = right = plunger = False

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

            self._store_and_update(obs, state_vec, diff_processed,
                                   action_np, log_prob.item(), value.item())

        self.input.apply_actions(left, right, plunger)
        return left, right, plunger

    def get_train_stats(self) -> list[str]:
        """Returns display lines for the debug overlay."""
        lines = [f"Updates: {self.trainer.total_updates}"]
        if self.trainer.episode_rewards:
            avg = np.mean(self.trainer.episode_rewards[-5:])
            lines.append(f"Avg reward: {avg:.1f}")
        return lines

    def save(self):
        self.trainer.save_checkpoint()

    def release(self):
        self.input.release_all()

    # ------------------------------------------------------------------ #
    #  Internal                                                            #
    # ------------------------------------------------------------------ #

    def _store_and_update(self, obs: Observation, state_vec, diff_processed,
                          action_np, log_prob, value):
        signals: RewardSignals = getattr(obs, "_signals", None)
        if signals is None:
            return

        phase = obs.game_phase

        # Ball drain penalty: stored on transition back to LAUNCHING
        if signals.ball_drained and state_vec is not None:
            self.trainer.store_transition(
                diff_processed, state_vec, np.zeros(3),
                self.trainer.BALL_LOST_PENALTY, 0.0, 0.0, True,
            )
            print(f"[PPOAgent] Ball drained — penalty {self.trainer.BALL_LOST_PENALTY}")

        reward = self.trainer.compute_reward(
            signals.score_delta,
            ball_lost=False,
            action=action_np,
            launched=signals.launched,
            is_launching=(phase == GamePhase.LAUNCHING),
        )

        if signals.launched:
            print(f"[PPOAgent] Launched! +{self.trainer.LAUNCH_REWARD:.1f}")
        if signals.score_delta > 0:
            print(f"[PPOAgent] Score +{signals.score_delta} → "
                  f"+{signals.score_delta * self.trainer.SCORE_REWARD_SCALE:.2f}")

        self.trainer.store_transition(
            diff_processed, state_vec, action_np,
            reward, value, log_prob, False,
        )

        if self.trainer.ready():
            self.trainer.update()
