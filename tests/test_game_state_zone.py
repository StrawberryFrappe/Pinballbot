import sys
import os
import unittest

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from player.game_state import GameState

class TestGameStateZone(unittest.TestCase):
    def test_plunger_zone_height(self):
        """Test that the plunger zone extends high enough."""
        gs = GameState()
        
        # Test a point high in the plunger lane (x=0.85, y=0.20)
        # This was previously NOT in plunger (min y was 0.40)
        # Now it SHOULD be in plunger (min y is 0.15)
        
        # We need to simulate the update logic or access internal check if possible.
        # GameState.update uses internal logic:
        # in_plunger = nx is not None and nx >= self.PLUNGER_X_MIN and ny >= self.PLUNGER_Y_MIN
        
        # Let's inspect the constants directly to be sure
        self.assertEqual(gs.PLUNGER_Y_MIN, 0.0, "PLUNGER_Y_MIN should be 0.0")
        
        # Let's also verify via update logic
        frame_w, frame_h = 100, 100
        # Position: x=0.85 (85px), y=0.20 (20px)
        ball_stats = {"pos": (85, 20)}
        
        # Create a dummy UI state
        class DummyUI:
            game_over = False
            ball = 1
        
        ui = DummyUI()
        
        # Force phase to LAUNCHING initially
        gs.phase = gs.phase.LAUNCHING
        gs.launch_start_time = 0 # Simulate start
        
        # Perform update
        # If still in plunger, it should NOT transition to PLAYING (unless timeout/speed check)
        # We just want to know if it considers it "in plunger".
        # If in plunger, it stays in LAUNCHING (mostly).
        # We can enable debug print in manual run, but here we can check if it stays LAUNCHING
        # However, update() logic is complex. 
        # Easier check: The logic `in_plunger` is local to `update`. 
        # But we can verify by checking if it *fails* to transition to PLAYING immediately.
        
        # If we are in LAUNCHING, and "not in_plunger", it transitions to PLAYING (after 0.5s check).
        # We can simulate time passing.
        
        import time
        gs.launch_start_time = time.time() - 1.0 # 1 second ago
        
        # Update
        # If y=0.20 is IN PLUNGER, it should stay LAUNCHING (assuming not stuck timeout)
        # If y=0.20 is NOT IN PLUNGER, it transitions to PLAYING
        
        new_phase = gs.update(ball_stats, ui, frame_w, frame_h)
        self.assertEqual(new_phase, gs.phase.LAUNCHING, 
                         "Ball at y=0.20 should be considered IN PLUNGER, so phase should remain LAUNCHING")

if __name__ == '__main__':
    unittest.main()
