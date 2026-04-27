"""PinballEnv: Gym-like environment wrapping screen capture and game state.

Decouples the capture/processing pipeline from agent logic.
Agents interact via step(action) -> obs, reward_signals, info.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Optional, Tuple

import cv2
import numpy as np
from PIL import Image
from mss import mss

from image_recog import image_processing
from image_recog import screen_capture
from image_recog.ball_tracking import BallTracker
from player.game_state import GameState, GamePhase
from player.score_reader import ScoreReader


@dataclass
class Observation:
    """All sensor data for a single frame."""
    ball_stats: dict
    diff: Optional[np.ndarray]
    game_region: np.ndarray
    ui_region: np.ndarray
    ui_state: object      # ScoreReader output
    game_phase: GamePhase
    prev_phase: GamePhase
    game_w: int
    game_h: int


@dataclass
class RewardSignals:
    """Raw signals for reward computation. Agents decide how to weight these."""
    score_delta: int = 0
    launched: bool = False
    ball_drained: bool = False
    suppressed: bool = False   # score suppression active (drain zone)


class PinballEnv:
    """Screen-capture environment for 3D Pinball Space Cadet.

    Usage:
        env = PinballEnv(hwnd, tracker="nn")
        obs = env.reset()
        while True:
            obs, signals, done = env.step(action=(left, right, plunger))
    """

    TARGET_FPS = 60
    FRAME_TIME = 1.0 / TARGET_FPS

    def __init__(self, hwnd: int, tracker: str = "classic"):
        self.hwnd = hwnd

        if tracker == "nn":
            from image_recog.nn_ball_tracking import NNBallTracker
            self._tracker = NNBallTracker()
        else:
            self._tracker = BallTracker()

        self._score_reader = ScoreReader()
        self._game_state = GameState()

        # Auto-restart tracking (env responsibility, not agent responsibility)
        self._last_ball_seen_time = time.time()
        self._restart_attempted_time: Optional[float] = None

        # mss context opened on reset
        self._sct = None
        self._frame_start: float = 0.0

    # ------------------------------------------------------------------ #
    #  Public API                                                          #
    # ------------------------------------------------------------------ #

    def reset(self) -> Observation:
        """Open screen-capture context and return first observation."""
        if self._sct is not None:
            self._sct.__exit__(None, None, None)
        self._sct = mss().__enter__()
        self._score_reader.reset()
        self._game_state._restart()
        self._last_ball_seen_time = time.time()
        self._restart_attempted_time = None
        return self._capture_obs()

    def step(self, action: Tuple[bool, bool, bool]) -> Tuple[Observation, RewardSignals, bool]:
        """Advance one frame.

        Args:
            action: (left_flipper, right_flipper, plunger)

        Returns:
            obs, reward_signals, done
        """
        # Rate-limit to TARGET_FPS
        elapsed = time.time() - self._frame_start
        if elapsed < self.FRAME_TIME:
            time.sleep(self.FRAME_TIME - elapsed)

        self._frame_start = time.time()

        obs = self._capture_obs()
        signals, done = self._compute_signals(obs)
        return obs, signals, done

    def handle_session_watchdog(self, input_controller=None) -> bool:
        """Check ball-missing watchdog. Returns True if session should end."""
        now = time.time()

        if self._game_state.last_ball_seen_time is not None:
            self._last_ball_seen_time = self._game_state.last_ball_seen_time

        no_ball_duration = now - self._last_ball_seen_time
        if no_ball_duration <= 3.0:
            self._restart_attempted_time = None
            return False

        if input_controller is None:
            print(f"\n[Env] Ball missing {no_ball_duration:.1f}s. No input controller — ending.")
            return True

        if self._restart_attempted_time is None:
            print(f"\n[Env] Ball missing {no_ball_duration:.1f}s. Restarting (F2)...")
            input_controller.restart_game()
            self._game_state._restart()
            self._score_reader.reset()
            self._restart_attempted_time = now
            return False

        time_since = now - self._restart_attempted_time
        if time_since > 5.0:
            print(f"\n[Env] Restart failed after {time_since:.1f}s. Exiting.")
            return True

        print(f"\r[Env] Waiting for ball... ({time_since:.1f}s)", end="", flush=True)
        return False

    def close(self):
        if self._sct is not None:
            self._sct.__exit__(None, None, None)
            self._sct = None

    # ------------------------------------------------------------------ #
    #  Debug window helpers                                                #
    # ------------------------------------------------------------------ #

    def setup_debug_windows(self):
        cv2.namedWindow("Full Capture + Debug", cv2.WINDOW_NORMAL)
        cv2.namedWindow("NN Input", cv2.WINDOW_NORMAL)
        cv2.namedWindow("UI Region", cv2.WINDOW_NORMAL)
        cv2.namedWindow("Diff", cv2.WINDOW_NORMAL)
        cv2.moveWindow("Full Capture + Debug", 0, 0)
        cv2.moveWindow("NN Input", 640, 0)
        cv2.moveWindow("UI Region", 1000, 0)
        cv2.moveWindow("Diff", 0, 500)

    def render(self, obs: Observation, action: Tuple, mode_label: str = "",
               extra_lines: list[str] = None):
        """Draw debug overlays and show OpenCV windows."""
        isolated = obs.ball_stats.get("_isolated_img")
        if isolated is None:
            return

        phase_colors = {
            "LAUNCHING": (255, 200, 0),
            "PLAYING": (0, 255, 0),
            "BALL_LOST": (0, 0, 255),
            "GAME_OVER": (0, 0, 200),
        }

        # Ball physics overlay
        if obs.ball_stats["pos"]:
            px, py = obs.ball_stats["pos"]
            vx, vy = obs.ball_stats.get("velocity", (0, 0))
            ax, ay = obs.ball_stats.get("acceleration", (0, 0))
            cv2.putText(isolated, f"Pos: ({px}, {py})", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            cv2.putText(isolated, f"Vel: ({vx:.1f}, {vy:.1f})", (10, 55),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            cv2.putText(isolated, f"Acc: ({ax:.1f}, {ay:.1f})", (10, 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

        conf = obs.ball_stats.get("confidence", 0.0)
        conf_color = (0, 255, 0) if conf > 0.5 else (0, 255, 255) if conf > 0.3 else (0, 0, 255)
        cv2.putText(isolated, f"Conf: {conf:.2f}", (10, 105),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, conf_color, 1)

        # Phase label
        phase_name = obs.game_phase.name
        color = phase_colors.get(phase_name, (255, 255, 255))
        cv2.putText(isolated, f"{mode_label}: {phase_name}", (10, 130),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        # Action indicators
        left, right, plunger = action
        action_text = " ".join(
            f"[{lbl}]" if val else f" {lbl} "
            for lbl, val in zip(["L", "R", "P"], [left, right, plunger])
        )
        cv2.putText(isolated, f"Act: {action_text}", (10, 155),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 1)

        # Extra lines (e.g. training stats)
        if extra_lines:
            for i, line in enumerate(extra_lines):
                cv2.putText(isolated, line, (10, 175 + i * 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 0), 1)

        cv2.imshow("NN Input", isolated)
        cv2.imshow("UI Region", obs.ui_region)
        if obs.diff is not None:
            cv2.imshow("Diff", obs.diff)

    # ------------------------------------------------------------------ #
    #  Internals                                                           #
    # ------------------------------------------------------------------ #

    def _capture_obs(self) -> Observation:
        lx, top, width, height = screen_capture.grab_window_rect(self.hwnd)
        if width <= 0 or height <= 0:
            # Return a blank observation; caller should skip
            return self._blank_obs()

        monitor = {"left": lx, "top": top, "width": width, "height": height}
        sct_img = self._sct.grab(monitor)
        img = Image.frombytes("RGB", sct_img.size, sct_img.rgb)
        bgr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)

        game_region, ui_region, div_x = image_processing.isolate_ui_and_game(bgr)
        isolated, ball_stats, debug_info = self._tracker.update(game_region)

        # Stash isolated image inside ball_stats for rendering (avoids extra returns)
        ball_stats["_isolated_img"] = isolated

        game_h, game_w = game_region.shape[:2]
        ui_state = self._score_reader.read_state(ui_region)

        prev_phase = self._game_state.phase
        game_phase = self._game_state.update(ball_stats, ui_state, game_w, game_h)

        # Update ball-seen watchdog
        if ui_state.ball is not None and ui_state.ball > 0:
            self._last_ball_seen_time = time.time()
            if self._restart_attempted_time is not None:
                print(f"\n[Env] Ball {ui_state.ball} detected — restart OK.")
                self._restart_attempted_time = None

        return Observation(
            ball_stats=ball_stats,
            diff=debug_info.get("diff"),
            game_region=game_region,
            ui_region=ui_region,
            ui_state=ui_state,
            game_phase=game_phase,
            prev_phase=prev_phase,
            game_w=game_w,
            game_h=game_h,
        )

    def _compute_signals(self, obs: Observation) -> Tuple[RewardSignals, bool]:
        """Derive reward signals from observation. Does not apply rewards."""
        done = False
        score_delta = 0

        if not hasattr(self, "_last_score"):
            self._last_score = obs.ui_state.score

        raw_delta = max(0, obs.ui_state.score - self._last_score)
        self._last_score = obs.ui_state.score

        suppressed = getattr(self._game_state, "suppress_score_rewards", False)
        if not suppressed:
            score_delta = raw_delta

        launched = (
            obs.prev_phase == GamePhase.LAUNCHING
            and obs.game_phase == GamePhase.PLAYING
        )
        ball_drained = (
            obs.prev_phase is not None
            and obs.prev_phase != GamePhase.LAUNCHING
            and obs.game_phase == GamePhase.LAUNCHING
        )

        return RewardSignals(
            score_delta=score_delta,
            launched=launched,
            ball_drained=ball_drained,
            suppressed=suppressed,
        ), done

    def _blank_obs(self) -> Observation:
        blank = np.zeros((1, 1, 3), dtype=np.uint8)
        return Observation(
            ball_stats={"pos": None, "velocity": (0, 0), "acceleration": (0, 0), "confidence": 0.0},
            diff=None,
            game_region=blank,
            ui_region=blank,
            ui_state=None,
            game_phase=self._game_state.phase,
            prev_phase=self._game_state.phase,
            game_w=1,
            game_h=1,
        )
