"""Hybrid agent combining Rule-based State Machine + Optional NN.

Now includes ScoreReader to provide ground-truth state from the UI.
"""
import time
import numpy as np
import torch
import cv2

from .game_state import GameState, GamePhase
from .flipper_logic import FlipperLogic
from .input_controller import InputController
from .model import PinballNet, preprocess_state
from .score_reader import ScoreReader


class PinballAgent:
    def __init__(self, hwnd: int, model_path: str = None):
        self.input = InputController(hwnd)
        self.game_state = GameState()
        self.flipper_logic = FlipperLogic()
        self.score_reader = ScoreReader()
        
        # Load NN if provided, otherwise pure rule-based
        self.model = None
        if model_path:
            # We use the simple PinballNet for the 'play' mode agent for now,
            # or we could switch to ActorCritic if we want PPO inference.
            # For now, let's assume PinballNet or compatible.
            try:
                self.model = PinballNet()
                self.model.load_state_dict(torch.load(model_path, map_location="cpu"))
                self.model.eval()
                print(f"[PinballAgent] Loaded model from {model_path}")
            except Exception as e:
                print(f"[PinballAgent] Failed to load model: {e}")

    def act(self, ball_stats: dict, frame_w: int, frame_h: int, ui_region: np.ndarray = None) -> dict:
        """Decide an action based on visual state and game phase."""
        
        # 1. Update Game State (with UI ground truth if available)
        ui_state = self.score_reader.read_state(ui_region)
        phase = self.game_state.update(ball_stats, ui_state, frame_w, frame_h)
        
        left = right = plunger = False
        
        # 2. Decide actions based on phase
        if phase == GamePhase.GAME_OVER:
            if self.game_state.should_restart:
                self.input.restart_game()
                self.game_state._restart()
        
        elif phase in (GamePhase.LAUNCHING, GamePhase.PLAYING, GamePhase.BALL_LOST):
            # NN handles ALL actions including plunger (in both phases)
            if self.model and ball_stats['pos']:
                state = preprocess_state(ball_stats, frame_w, frame_h)
                if state is not None:
                    with torch.no_grad():
                        out = self.model(torch.tensor(state).unsqueeze(0))
                        # out is [left, right, plunger] probs
                        probs = out[0].numpy()
                        left = probs[0] > 0.5
                        right = probs[1] > 0.5
                        plunger = probs[2] > 0.5
            
            # Fallback: Rule-based flipper logic if no model
            if not self.model:
                l_rule, r_rule = self.flipper_logic.update(ball_stats, frame_w, frame_h)
                left = left or l_rule
                right = right or r_rule
        
        # 3. Execute
        self.input.apply_actions(left, right, plunger)
        
        return {
            "left": left,
            "right": right,
            "plunger": plunger,
            "phase": phase.name,
            "balls_used": self.game_state.balls_used,
            "score": ui_state.score
        }

    def release_all(self):
        self.input.release_all()
