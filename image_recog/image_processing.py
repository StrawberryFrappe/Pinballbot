"""Image processing helpers for Pinballbot.

Splits the captured game window into game and UI regions.
"""
from __future__ import annotations

from typing import Optional, Tuple

import cv2
import numpy as np


def _find_vertical_divider(gray: np.ndarray, min_x_ratio: float = 0.5) -> Optional[int]:
    """Try to find a strong vertical divider (the UI panel border) in the image.

    Uses edge detection + HoughLinesP to detect near-vertical lines on the
    right-hand side of the image. Returns the x coordinate of the divider or
    None if no reliable line is found.
    """
    h, w = gray.shape[:2]
    # edge detect
    edges = cv2.Canny(gray, 50, 150)
    # HoughLinesP parameters tuned for reasonably large straight borders
    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180,
        threshold=100,
        minLineLength=int(w * 0.18),
        maxLineGap=12,
    )

    if lines is None:
        return None

    candidates = []
    for line in lines[:, 0]:
        x1, y1, x2, y2 = line
        dx = x2 - x1
        dy = y2 - y1
        # vertical-ish
        if abs(dx) <= 10 and abs(dy) > 20:
            x = int((x1 + x2) / 2)
            if x > int(w * min_x_ratio):
                candidates.append(x)

    if not candidates:
        return None

    # choose the left-most of the candidate vertical lines (closest to game area)
    return int(min(candidates))


def isolate_ui_and_game(image: np.ndarray, fallback_ratio: float = 0.65, crop_ui_top_ratio: float = 0.25) -> Tuple[np.ndarray, np.ndarray, int]:
    """Split a full-window capture into (game_region, ui_region, divider_x).

    Also crops the top of the UI region (controlled by `crop_ui_top_ratio`)
    to remove the logo/astronaut, keeping just the score/ball info.

    Args:
        image: BGR image as loaded by OpenCV.
        fallback_ratio: fallback divider position as fraction of width.
        crop_ui_top_ratio: percent of UI height to crop from the top (0.0 to 1.0).

    Returns:
        (game_image, ui_image, divider_x)
    """
    if image is None:
        raise ValueError("image must be a valid numpy array")

    h, w = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    x = _find_vertical_divider(gray, min_x_ratio=0.5)
    if x is None or x <= 10 or x >= w - 10:
        x = int(w * fallback_ratio)

    game_region = image[:, :x].copy()
    
    # Crop UI top
    y_start = int(h * crop_ui_top_ratio)
    ui_region = image[y_start:, x:].copy()
    
    return game_region, ui_region, x



