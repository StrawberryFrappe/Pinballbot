
import sys
import os
import time

# Add repo root to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from player.game_state import GameState, GamePhase

class MockUIState:
    def __init__(self, ball=1, game_over=False, score=0):
        self.ball = ball
        self.game_over = game_over
        self.score = score

def test_ball_lost_recovery():
    gs = GameState()
    
    # 1. Force state to BALL_LOST
    gs._transition(GamePhase.BALL_LOST)
    assert gs.phase == GamePhase.BALL_LOST
    
    # 2. Simulate ball at y=0.9 (above drain 0.95, but below old threshold 0.85)
    # DRAIN_Y_MIN is 0.95.
    # We want to ensure this valid ball position triggers PLAYING.
    
    frame_w, frame_h = 100, 100
    # Pos (50, 90) -> nx=0.5, ny=0.9
    ball_stats = {"pos": (50, 90)} 
    ui_state = MockUIState()
    
    gs.update(ball_stats, ui_state, frame_w, frame_h)
    
    print(f"Phase after valid ball update (y=0.9): {gs.phase}")
    
    if gs.phase == GamePhase.PLAYING:
        print("[PASS] Recovered to PLAYING")
    else:
        print("[FAIL] Stuck in BALL_LOST")

if __name__ == "__main__":
    test_ball_lost_recovery()
