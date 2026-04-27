"""Platform-agnostic input controller using pyautogui.

Supports Windows and Linux. On Windows, it maintains compatibility
with the original game's DirectInput requirements.
"""

from __future__ import annotations

import time
import os
import pyautogui
import pygetwindow as gw

# Key mappings (Space Cadet standard)
KEY_LEFT_FLIPPER = "z"
KEY_RIGHT_FLIPPER = "/"
KEY_PLUNGER = "space"
KEY_NEW_GAME = "f2"


class InputController:
    """Sends keypresses to the pinball game.
    
    Uses pyautogui for cross-platform support. On Windows, it uses
    win32gui for robust window focusing.
    """

    def __init__(self, window_obj):
        """Args: window_obj can be an HWND (int) or a pygetwindow Window."""
        self.window = window_obj
        self._held: dict[str, bool] = {
            "left": False,
            "right": False,
            "plunger": False,
        }
        
        # Disable pyautogui delay for high-performance pinball
        pyautogui.PAUSE = 0.0
        
        self._last_focus_time = 0.0
        self._focus_interval = 2.0  # Focus every 2 seconds
        
        self._plunger_release_time = 0.0
        self.MIN_PLUNGER_HOLD = 0.5 

        title = "Unknown"
        if isinstance(window_obj, int):
            if os.name == 'nt':
                import win32gui
                title = win32gui.GetWindowText(window_obj)
        elif hasattr(window_obj, 'title'):
            title = window_obj.title
            
        print(f"[InputController] Targeting: {title}")

    def _ensure_focus(self):
        """Focus the game window."""
        now = time.time()
        if now - self._last_focus_time > self._focus_interval:
            try:
                if isinstance(self.window, int) and os.name == 'nt':
                    import win32gui
                    win32gui.SetForegroundWindow(self.window)
                elif hasattr(self.window, 'activate'):
                    self.window.activate()
                self._last_focus_time = now
            except Exception:
                pass

    def set_key(self, name: str, key: str, pressed: bool):
        """Press or release a key using pyautogui."""
        if pressed and not self._held.get(name, False):
            self._ensure_focus()
            pyautogui.keyDown(key)
            self._held[name] = True
        elif not pressed and self._held.get(name, False):
            pyautogui.keyUp(key)
            self._held[name] = False

    def tap_key(self, key: str, duration: float = 0.1):
        """Press and release."""
        self._ensure_focus()
        pyautogui.press(key)

    def apply_actions(self, left: bool, right: bool, plunger: bool):
        """Apply actions with minimum plunger hold time."""
        now = time.time()
        
        if plunger and not self._held["plunger"]:
            self._plunger_release_time = now + self.MIN_PLUNGER_HOLD
            
        if not plunger and self._held["plunger"]:
            if now < self._plunger_release_time:
                plunger = True
        
        self.set_key("left", KEY_LEFT_FLIPPER, left)
        self.set_key("right", KEY_RIGHT_FLIPPER, right)
        self.set_key("plunger", KEY_PLUNGER, plunger)

    def restart_game(self):
        self.tap_key(KEY_NEW_GAME)

    def release_all(self):
        for name, key in [("left", KEY_LEFT_FLIPPER),
                          ("right", KEY_RIGHT_FLIPPER),
                          ("plunger", KEY_PLUNGER)]:
            if self._held.get(name, False):
                pyautogui.keyUp(key)
                self._held[name] = False
