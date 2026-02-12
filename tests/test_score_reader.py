"""Smoke tests for the template-based ScoreReader.

Tests template loading, digit segmentation, and score reading logic.
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import cv2


def test_templates_load():
    """Templates should load from data/digit_templates/."""
    from player.score_reader import ScoreReader
    sr = ScoreReader()
    assert len(sr.templates) > 0, "No digit templates loaded"
    for digit, tmpl in sr.templates.items():
        assert tmpl.shape == (24, 16), f"Template '{digit}' has wrong shape: {tmpl.shape}"
    print(f"[PASS] test_templates_load — loaded {len(sr.templates)} templates: {sorted(sr.templates.keys())}")


def test_match_digit_self():
    """Each template should match itself with high confidence."""
    from player.score_reader import ScoreReader
    sr = ScoreReader()
    for digit, tmpl in sr.templates.items():
        matched, conf = sr._match_digit(tmpl)
        assert matched == digit, f"Template '{digit}' matched as '{matched}'"
        assert conf > 0.7, f"Self-match confidence {conf:.2f} too low for '{digit}'"
    print(f"[PASS] test_match_digit_self — all {len(sr.templates)} templates self-match")


def test_read_state_no_crash():
    """read_state should not crash on a blank image."""
    from player.score_reader import ScoreReader
    sr = ScoreReader()
    blank = np.zeros((200, 100, 3), dtype=np.uint8)
    state = sr.read_state(blank)
    assert state.score == 0
    # A blank (all-black) image triggers game_over heuristic — that's expected
    assert isinstance(state.game_over, bool)
    print("[PASS] test_read_state_no_crash")


def test_read_state_none():
    """read_state should handle None gracefully."""
    from player.score_reader import ScoreReader
    sr = ScoreReader()
    state = sr.read_state(None)
    assert state.score == 0
    print("[PASS] test_read_state_none")


def test_reset():
    """reset() should clear score tracking."""
    from player.score_reader import ScoreReader
    sr = ScoreReader()
    sr.last_score = 12345
    sr.last_ball = 3
    sr.reset()
    assert sr.last_score == 0
    assert sr.last_ball == 1
    print("[PASS] test_reset")


def test_score_reward_integration():
    """Score delta should flow correctly to compute_reward."""
    from player.ppo import PPOTrainer
    from player.model import ActorCritic
    import torch

    model = ActorCritic()
    ppo = PPOTrainer(model, torch.device("cpu"))

    # Score delta of 1000 points → 1000 * 0.01 = 10.0 reward component
    r_with_score = ppo.compute_reward(score_delta=1000, ball_lost=False, action=np.zeros(3))
    r_no_score = ppo.compute_reward(score_delta=0, ball_lost=False, action=np.zeros(3))
    diff = r_with_score - r_no_score
    expected = 1000 * ppo.SCORE_REWARD_SCALE
    assert abs(diff - expected) < 0.001, f"Score reward diff={diff}, expected={expected}"
    print(f"[PASS] test_score_reward_integration — 1000 pts → +{expected:.1f} reward")


if __name__ == "__main__":
    test_templates_load()
    test_match_digit_self()
    test_read_state_no_crash()
    test_read_state_none()
    test_reset()
    test_score_reward_integration()
    print("\n✓ All score reader tests passed!")
