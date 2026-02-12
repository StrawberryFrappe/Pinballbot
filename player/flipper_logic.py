"""Reactive flipper logic for pinball.

Decides when to fire each flipper based on ball position and velocity.
No neural network needed — pure geometry + timing.
"""

from __future__ import annotations

import time


class FlipperLogic:
    """Determines when to fire left/right flippers based on ball state.

    The play area is divided into left and right halves. When the ball
    is near the flipper zone and moving downward, the appropriate flipper
    fires. A hold timer prevents the flipper from being permanently held.

    All coordinates are normalized (0–1) where:
        x: 0 = left edge, 1 = right edge
        y: 0 = top, 1 = bottom
    """

    # ---- Tunables ----
    # Y threshold: flip when ball is below this (near flippers)
    FLIPPER_Y_TRIGGER = 0.72

    # X midpoint separating left/right flipper responsibility
    FLIPPER_X_MID = 0.50

    # Minimum downward velocity (normalized) to trigger a flip
    # Prevents flipping when ball is going up past flippers
    MIN_DOWNWARD_VEL = 5.0

    # How long to hold a flipper after triggering (seconds)
    HOLD_DURATION = 0.18

    # Cooldown between flips for the same flipper (seconds)
    COOLDOWN = 0.10

    # Extra "panic zone" — ball very close to bottom, flip regardless of velocity
    PANIC_Y_TRIGGER = 0.84

    def __init__(self):
        self.left_fire_time: float | None = None
        self.right_fire_time: float | None = None
        self.left_release_time: float = 0.0
        self.right_release_time: float = 0.0

    def update(self, ball_stats: dict, frame_w: int, frame_h: int) -> tuple[bool, bool]:
        """Decide whether to press left and right flippers.

        Args:
            ball_stats: dict from BallTracker with pos, velocity, confidence
            frame_w, frame_h: game region dimensions for normalization

        Returns:
            (left_flipper, right_flipper) — True means the key should be held
        """
        now = time.time()
        pos = ball_stats.get("pos")
        vel = ball_stats.get("velocity", (0.0, 0.0))
        conf = ball_stats.get("confidence", 0.0)

        # If ball is lost, release flippers
        if pos is None or conf < 0.3:
            return self._apply_holds(now)

        # Normalize
        nx = pos[0] / max(frame_w, 1)
        ny = pos[1] / max(frame_h, 1)
        vy = vel[1]  # positive = downward

        # --- Decide whether to trigger ---

        in_flipper_zone = ny >= self.FLIPPER_Y_TRIGGER
        in_panic_zone = ny >= self.PANIC_Y_TRIGGER
        moving_down = vy > self.MIN_DOWNWARD_VEL
        on_left = nx < self.FLIPPER_X_MID
        on_right = nx >= self.FLIPPER_X_MID

        # Trigger left flipper
        if on_left and (in_flipper_zone and moving_down or in_panic_zone):
            if now - self.left_release_time > self.COOLDOWN:
                if self.left_fire_time is None:
                    self.left_fire_time = now

        # Trigger right flipper
        if on_right and (in_flipper_zone and moving_down or in_panic_zone):
            if now - self.right_release_time > self.COOLDOWN:
                if self.right_fire_time is None:
                    self.right_fire_time = now

        return self._apply_holds(now)

    def _apply_holds(self, now: float) -> tuple[bool, bool]:
        """Apply hold timers — return current key states."""
        left = False
        right = False

        if self.left_fire_time is not None:
            if now - self.left_fire_time < self.HOLD_DURATION:
                left = True
            else:
                self.left_release_time = now
                self.left_fire_time = None

        if self.right_fire_time is not None:
            if now - self.right_fire_time < self.HOLD_DURATION:
                right = True
            else:
                self.right_release_time = now
                self.right_fire_time = None

        return left, right
