"""Game input controller using pydirectinput for DirectInput-compatible key sending.

Handles focusing the game window and sending keypresses that games
actually read (as opposed to win32api.keybd_event which they ignore).
"""

from __future__ import annotations

import time

import pydirectinput
import win32gui


# Key mappings for Space Cadet Pinball
KEY_LEFT_FLIPPER = "z"
KEY_RIGHT_FLIPPER = "/"
KEY_PLUNGER = "space"
KEY_NEW_GAME = "f2"


class InputController:
    """Sends keypresses to the pinball game via DirectInput.

    The game window must be focused for DirectInput to register.
    This controller calls SetForegroundWindow before each action burst.
    """

    def __init__(self, hwnd: int):
        self.hwnd = hwnd
        self._held: dict[str, bool] = {
            "left": False,
            "right": False,
            "plunger": False,
        }
        # Disable pydirectinput's built-in pause between actions
        pydirectinput.PAUSE = 0.0

        self._last_focus_time = 0.0
        self._focus_interval = 1.0  # Re-focus every 1 second
        
        # Minimum hold time for plunger (seconds)
        self._plunger_release_time = 0.0
        self.MIN_PLUNGER_HOLD = 0.5 

        print(f"[InputController] Targeting hwnd={hwnd}")

    def _ensure_focus(self):
        """Focus the game window (throttled to avoid spam)."""
        now = time.time()
        if now - self._last_focus_time > self._focus_interval:
            try:
                win32gui.SetForegroundWindow(self.hwnd)
                self._last_focus_time = now
            except Exception:
                pass  # Window might be minimized, etc.

    def set_key(self, name: str, key: str, pressed: bool):
        """Press or release a key, tracking hold state."""
        if pressed and not self._held.get(name, False):
            self._ensure_focus()
            pydirectinput.keyDown(key)
            self._held[name] = True
        elif not pressed and self._held.get(name, False):
            pydirectinput.keyUp(key)
            self._held[name] = False

    def tap_key(self, key: str, duration: float = 0.05):
        """Quick press-and-release."""
        self._ensure_focus()
        pydirectinput.keyDown(key)
        time.sleep(duration)
        pydirectinput.keyUp(key)

    def apply_actions(self, left: bool, right: bool, plunger: bool):
        """Apply all three game actions at once., with minimum plunger hold time."""
        # 1. Logic for plunger hold duration
        now = time.time()
        
        # If plunger requested and NOT already held, set the minimum release time
        if plunger and not self._held["plunger"]:
            self._plunger_release_time = now + self.MIN_PLUNGER_HOLD
            
        # If release requested, but we haven't held long enough, force it to stay held
        if not plunger and self._held["plunger"]:
            if now < self._plunger_release_time:
                plunger = True  # Override: keep holding
        
        self.set_key("left", KEY_LEFT_FLIPPER, left)
        self.set_key("right", KEY_RIGHT_FLIPPER, right)
        self.set_key("plunger", KEY_PLUNGER, plunger)

    def restart_game(self):
        """Send F2 to start a new game."""
        self.tap_key(KEY_NEW_GAME, duration=0.1)

    def release_all(self):
        """Release all held keys."""
        for name, key in [("left", KEY_LEFT_FLIPPER),
                          ("right", KEY_RIGHT_FLIPPER),
                          ("plunger", KEY_PLUNGER)]:
            if self._held.get(name, False):
                pydirectinput.keyUp(key)
                self._held[name] = False
