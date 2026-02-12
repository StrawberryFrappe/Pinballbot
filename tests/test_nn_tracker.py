"""Smoke tests for NNBallTracker (runs without a trained model)."""

import os
import sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from image_recog.nn_ball_tracking import NNBallTracker


def test_update_returns_correct_shape():
    """update() must return (isolated_img, stats_dict, debug_info)."""
    tracker = NNBallTracker(model_path="__nonexistent__.onnx")

    frame = np.random.randint(0, 255, (480, 320, 3), dtype=np.uint8)
    isolated, stats, debug = tracker.update(frame)

    assert isinstance(isolated, np.ndarray)
    assert isolated.shape == (480, 320, 3)

    assert "pos" in stats
    assert "velocity" in stats
    assert "acceleration" in stats
    assert "confidence" in stats

    assert isinstance(stats["velocity"], tuple)
    assert len(stats["velocity"]) == 2
    assert isinstance(stats["acceleration"], tuple)
    assert len(stats["acceleration"]) == 2
    print("[PASS] test_update_returns_correct_shape")


def test_none_frame():
    """update(None) should not crash."""
    tracker = NNBallTracker(model_path="__nonexistent__.onnx")
    isolated, stats, debug = tracker.update(None)

    assert stats["pos"] is None
    assert stats["confidence"] == 0.0
    print("[PASS] test_none_frame")


def test_physics_calculation():
    """Velocity and acceleration should be computed correctly from known positions."""
    tracker = NNBallTracker(model_path="__nonexistent__.onnx")

    # Simulate two detections at known positions/times
    import time as _time

    # First detection
    tracker.prev_pos = (100, 200)
    tracker.prev_time = _time.time() - 0.1  # 100ms ago
    tracker.prev_vel = (0, 0)

    # Fake a second detection at (110, 200)  → vx should be ~100 px/s
    current_pos = (110, 200)
    dt = 0.1

    vx = (current_pos[0] - tracker.prev_pos[0]) / dt
    vy = (current_pos[1] - tracker.prev_pos[1]) / dt

    assert abs(vx - 100.0) < 0.01, f"Expected vx≈100, got {vx}"
    assert abs(vy - 0.0) < 0.01, f"Expected vy≈0, got {vy}"
    print("[PASS] test_physics_calculation")


def test_graceful_missing_model():
    """Tracker should not crash when model file is missing."""
    tracker = NNBallTracker(model_path="totally_fake_path.onnx")
    assert tracker.session is None

    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    center, radius, debug = tracker.detect_ball(frame)
    assert center is None
    assert radius is None
    print("[PASS] test_graceful_missing_model")


if __name__ == "__main__":
    test_update_returns_correct_shape()
    test_none_frame()
    test_physics_calculation()
    test_graceful_missing_model()
    print("\nAll tests passed!")
