"""Human demonstration recorder for behavioral cloning.

Captures (game_state, human_action) pairs every frame and writes them
to a JSONL file in ``player/recordings/``.

Usage (from main.py):
    recorder = HumanRecorder()
    ...
    action = recorder.record_frame(ball_stats, frame_w, frame_h)
    ...
    recorder.close()   # flushes and closes the file
"""

from __future__ import annotations

import json
import os
import time
from datetime import datetime

import numpy as np
import win32api

from player.model import preprocess_state

# Virtual-key codes for the three actions we record
_VK_Z = 0x5A          # Left flipper
_VK_SLASH = 0xBF      # Right flipper  (VK_OEM_2 = /)
_VK_SPACE = 0x20      # Plunger

_RECORDINGS_DIR = os.path.join(os.path.dirname(__file__), "recordings")


def _key_pressed(vk: int) -> bool:
    """Return True if the key is currently held down."""
    # Bit 15 (0x8000) is set when the key is down
    return (win32api.GetAsyncKeyState(vk) & 0x8000) != 0


class HumanRecorder:
    """Records human demonstrations to a compressed .npz file.

    Captures:
      - visual: (N, 1, 84, 84) float32 diff masks
      - state:  (N, 7) float32 normalized ball states
      - action: (N, 3) int binary actions
    """

    def __init__(self):
        os.makedirs(_RECORDINGS_DIR, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.path = os.path.join(_RECORDINGS_DIR, f"demo_{stamp}.npz")
        
        # In-memory buffers
        self.states = []
        self.visuals = []
        self.actions = []
        
        self._count = 0
        self._start_time = time.time()
        
        print(f"[Recorder] Recording to {self.path}")
        print(f"[Recorder] Controls: Z=left flipper, /=right flipper, Space=plunger")
        print(f"[Recorder] Press Q in the OpenCV window to stop recording.")

    def record_frame(self, ball_stats: dict, frame_w: int, frame_h: int, 
                     diff_img: np.ndarray | None) -> tuple[int, int, int]:
        """Sample actions, process inputs, and store if valid."""
        # Always read keyboard
        left = int(_key_pressed(_VK_Z))
        right = int(_key_pressed(_VK_SLASH))
        plunger = int(_key_pressed(_VK_SPACE))
        action = (left, right, plunger)

        state = preprocess_state(ball_stats, frame_w, frame_h)
        
        # We need both state and visual input
        if state is not None and diff_img is not None:
             # Preprocess visual: (84, 84) -> (1, 84, 84)
             # Assumption: diff_img is already 84x84 float32 from main.py or we process it here.
             # To be safe and consistent with main.py, we assume main passes the raw diff 
             # and we preprocess it, OR main passes preprocessed.
             # Let's assume passed as raw/partial and we use preprocess_diff from model
             from player.model import preprocess_diff
             
             vis = preprocess_diff(diff_img)  # (84, 84)
             vis = np.expand_dims(vis, axis=0) # (1, 84, 84)

             self.states.append(state)
             self.visuals.append(vis)
             self.actions.append(action)
             self._count += 1

             if self._count % 100 == 0:
                 elapsed = time.time() - self._start_time
                 fps = self._count / max(elapsed, 0.01)
                 print(f"[Recorder] Captured {self._count} frames ({fps:.1f} fps)")

        return action

    def close(self):
        """Save buffers to .npz file."""
        if self._count == 0:
            print("[Recorder] No frames captured (nothing to save).")
            return

        print("[Recorder] Saving compressed dataset...")
        states_np = np.array(self.states, dtype=np.float32)
        visuals_np = np.array(self.visuals, dtype=np.float32)
        actions_np = np.array(self.actions, dtype=np.uint8)

        np.savez_compressed(
            self.path,
            states=states_np,
            visuals=visuals_np,
            actions=actions_np
        )
        
        elapsed = time.time() - self._start_time
        print(f"\n[Recorder] Done! Saved {self._count} samples to {self.path}")
        
        # Stats
        act_sum = actions_np.sum(axis=0)
        print(f"[Recorder] Action distribution: L={act_sum[0]} R={act_sum[1]} P={act_sum[2]}")
