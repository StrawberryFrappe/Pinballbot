"""Game state machine - ground truth version.

Uses OCR data from the UI (Ball count, Game Over) to track state,
instead of relying solely on heuristic timeouts.
"""

from __future__ import annotations

import time
from enum import Enum, auto


class GamePhase(Enum):
    LAUNCHING = auto()    # Ball in plunger lane
    PLAYING = auto()      # Ball in play
    BALL_LOST = auto()    # Ball lost, waiting for next
    GAME_OVER = auto()    # Game over detected


class GameState:
    """Manages game lifecycle using hybrid Tracker + UI Ground Truth."""

    # Plunger zone (normalized)
    PLUNGER_X_MIN = 0.79
    PLUNGER_Y_MIN = 0.0
    
    # Drain/gutter zone (normalized) — bottom center between flippers
    DRAIN_Y_MIN = 0.95     # Ball is draining if below 95% of frame height (was 0.92)
    DRAIN_X_MIN = 0.35     # Gutter is in the center area (narrower to avoid flippers)
    DRAIN_X_MAX = 0.65
    

    
    def __init__(self):
        self.phase = GamePhase.LAUNCHING
        self.balls_used = 0   # Tracked via OCR "BALL X"
        self.last_ui_ball = 1
        
        # Timing
        self.launch_start_time: float | None = None
        self.game_over_time: float | None = None
        self.last_valid_ball_time = time.time()
        
        # Reward hack prevention
        self.suppress_score_rewards = False

        print("[GameState] Initialized (Hybrid UI/Tracker)")

    def update(self, ball_stats: dict, ui_state, frame_w: int, frame_h: int) -> GamePhase:
        """Update phase based on Tracker and UI State."""
        now = time.time()
        pos = ball_stats.get("pos")
        
        # Normalize pos
        nx, ny = None, None
        if pos:
            nx = pos[0] / max(frame_w, 1)
            ny = pos[1] / max(frame_h, 1)
            self.last_valid_ball_time = now

        # --- Helper: check zones ---
        # User observation: Ball X never goes below 300 while in launch lane.
        # We use absolute coordinates to be robust to visibility dropouts.
        in_plunger = False
        if pos:
             in_plunger = pos[0] > 306
        
        # Restore explicit drain check for reward suppression (but not state transition yet)
        in_drain = nx is not None and ny >= self.DRAIN_Y_MIN and self.DRAIN_X_MIN <= nx <= self.DRAIN_X_MAX

        # Helper: valid playfield means visible and neither in plunger nor drain
        in_playfield = nx is not None and not in_plunger and not in_drain

        # Logic to suppress rewards if ball is draining/drained (e.g. end-of-ball bonus)
        # We only re-enable rewards once the ball is strictly in the playfield.
        if in_drain:
            self.suppress_score_rewards = True
        elif in_playfield:
            self.suppress_score_rewards = False
        # If in_plunger, we maintain the previous state (keep suppressing if we just drained)

        # --- Ground Truth: UI State Overrides ---
        if ui_state.game_over:
            self.suppress_score_rewards = False # Reset on game over just in case
            if self.phase != GamePhase.GAME_OVER:
                self._transition(GamePhase.GAME_OVER, pos)
            return self.phase

        # Ball count change logic
        # Space Cadet: Starts at BALL 1. Goes to BALL 2, BALL 3.
        # If UI says BALL 2, and we thought BALL 1, implies ball lost & new ball ready.
        if ui_state.ball is not None:
            if ui_state.ball > self.last_ui_ball:
                # Ball incremented -> We definitely lost the previous ball.
                # If we aren't already launching, go to launching (or ball lost first)
                print(f"[GameState] Ball count increased {self.last_ui_ball} -> {ui_state.ball}")
                self.last_ui_ball = ui_state.ball
                self.balls_used = ui_state.ball - 1
                self.suppress_score_rewards = False # New ball, so stop suppressing
                if self.phase != GamePhase.LAUNCHING:
                     self._transition(GamePhase.LAUNCHING, pos) 
            
            # Sync internal counter
            self.balls_used = ui_state.ball - 1

        # --- Phase Logic ---

        if self.phase == GamePhase.GAME_OVER:
            # If UI says BALL 1 again, game restarted
            if ui_state.ball == 1 and not ui_state.game_over:
                self._restart(pos)

        elif self.phase == GamePhase.LAUNCHING:
            if self.launch_start_time is None:
                self.launch_start_time = now

            # If ball leaves plunger zone, we are playing
            if nx is not None and not in_plunger:
                # Only transition if we've held launch long enough or ball is moving fast
                if now - self.launch_start_time > 0.5:
                    self._transition(GamePhase.PLAYING, pos)
            
            # Timeout fallback
            if now - self.launch_start_time > 3.0:
                # If ball is STILL in plunger zone, retry launch
                if in_plunger:
                     print("[GameState] Launch failed (ball stuck). Retrying.")
                     self.launch_start_time = None # Reset to trigger hold again
                else:
                     # Ball gone (or lost), assume playing
                     self._transition(GamePhase.PLAYING, pos)

        elif self.phase == GamePhase.PLAYING:
            # CHECK: Ball in drain/gutter?
            # REVISION: We do NOT transition to BALL_LOST here anymore (user request).
            # We just let the "suppress_score_rewards" flag handle the bonus hacking.
            # But we might want to log it.
            if in_drain:
                 # print(f"[GameState] Ball in drain zone. Suppressing rewards.")
                 pass

            # CHECK: Ball back in plunger lane?
            if in_plunger:
                 print("[GameState] Ball in plunger zone. Resetting to LAUNCHING.")
                 self._transition(GamePhase.LAUNCHING, pos)
            
            # Check for ball lost via tracker timeout
            # REVISION: Removed timeout to prevent "lost" state when ball is held on flipper.
            # else:
            #     time_since_ball = now - self.last_valid_ball_time
            #     if time_since_ball > 2.0:
            #          self._transition(GamePhase.BALL_LOST)

        elif self.phase == GamePhase.BALL_LOST:
            # Wait for ball to appear in plunger (next ball is ready)
            if in_plunger:
                self._transition(GamePhase.LAUNCHING, pos)
            
            # Ball appeared clearly in play area (not near drain or plunger)
            elif nx is not None and not in_drain and ny < 0.95:
                  # Ball is solidly in play area — resume
                  self._transition(GamePhase.PLAYING, pos)

        return self.phase

    def _transition(self, new_phase: GamePhase, pos=None):
        if pos:
            print(f"[GameState] {self.phase.name} -> {new_phase.name} (Ball: {pos})")
        else:
            print(f"[GameState] {self.phase.name} -> {new_phase.name}")
        self.phase = new_phase
        if new_phase == GamePhase.LAUNCHING:
            self.launch_start_time = None

    def _restart(self, pos=None):
        print("[GameState] Restart detected")
        self.balls_used = 0
        self.last_ui_ball = 1
        self._transition(GamePhase.LAUNCHING, pos)



    @property
    def last_ball_seen_time(self) -> float:
        return self.last_valid_ball_time

    @property
    def should_restart(self) -> bool:
        return self.phase == GamePhase.GAME_OVER
