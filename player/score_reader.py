"""UI Reader — extracts score, ball count, and game over status from the UI.

Uses template-based digit matching for fast, reliable score reading.
No external OCR dependencies required.

Templates must be captured first using tools/capture_digits.py.
"""

from __future__ import annotations

import os
import re
import time

import cv2
import numpy as np


TEMPLATE_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "digit_templates")
TEMPLATE_H = 24
TEMPLATE_W = 16


class UIState:
    """Holds extracted UI information."""
    def __init__(self, score: int = 0, ball: int | None = None, game_over: bool = False):
        self.score = score
        self.ball = ball
        self.game_over = game_over

    def __repr__(self):
        return f"UIState(ball={self.ball}, score={self.score}, game_over={self.game_over})"


class ScoreReader:
    """Reads pinball UI text using template-based digit matching.
    
    Much faster than OCR (~0.1ms vs ~100ms per frame) and more reliable
    for the fixed LED font used in Space Cadet.
    """

    def __init__(self):
        self.last_score = 0
        self.last_ball: int | None = 1

        # Load digit templates
        self.templates: dict[str, np.ndarray] = {}
        self._load_templates()

        # Throttle: skip frames to avoid wasted work
        self._last_read_time = 0.0
        self._read_interval = 0.15  # Read every 150ms (plenty fast for score changes)

    def _load_templates(self):
        """Load digit templates from data/digit_templates/."""
        if not os.path.isdir(TEMPLATE_DIR):
            print(f"[ScoreReader] WARNING: no templates at {TEMPLATE_DIR}")
            print("[ScoreReader] Run: python tools/capture_digits.py")
            return

        for fname in os.listdir(TEMPLATE_DIR):
            if fname.endswith(".png") and fname[0].isdigit():
                digit = fname.split(".")[0]
                path = os.path.join(TEMPLATE_DIR, fname)
                tmpl = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
                if tmpl is not None:
                    self.templates[digit] = tmpl

        if self.templates:
            print(f"[ScoreReader] Loaded {len(self.templates)} digit templates: {sorted(self.templates.keys())}")
        else:
            print("[ScoreReader] WARNING: no digit templates found")
            print("[ScoreReader] Run: python tools/capture_digits.py")

    def _get_score_region(self, ui_region: np.ndarray) -> np.ndarray | None:
        """Extract just the score digit area using fixed proportional coordinates.
        
        Space Cadet has a fixed UI layout, so proportional positioning is
        more reliable than contour-based detection.
        """
        h, w = ui_region.shape[:2]

        # Score box proportions (measured from captured UI region):
        # - Top:   ~33% of UI height (below BALL text area)
        # - Bottom: ~43% of UI height
        # - Left (skip player number): ~20% of UI width
        # - Right:  ~95% of UI width
        y1 = int(h * 0.28)
        y2 = int(h * 0.40)
        x1 = int(w * 0.20)
        x2 = int(w * 0.95)

        if y2 <= y1 or x2 <= x1:
            return None

        roi = ui_region[y1:y2, x1:x2]

        # Add inner padding to skip the score box border (grey frame)
        rh, rw = roi.shape[:2]
        pad_y = max(2, int(rh * 0.15))
        pad_x_left = max(2, int(rw * 0.03))
        pad_x_right = max(2, int(rw * 0.08))  # More padding on right (border thicker)
        return roi[pad_y:rh-pad_y, pad_x_left:rw-pad_x_right]

    def _get_ball_number_region(self, ui_region: np.ndarray) -> np.ndarray | None:
        """Extract just the ball NUMBER digit area (not the 'BALL' text label).
        
        The Space Cadet UI layout has 'BALL' text on the left and the digit
        (1, 2, or 3) on the far right of that area. We crop tightly to just
        the digit zone.
        """
        h, w = ui_region.shape[:2]

        # The ball number digit sits in the top-right corner of the UI region:
        # The ball number digit sits in the top-right corner of the UI region:
        # "BALL" text is at y=0..35px (0-8% height).
        # The digit is at y=42..61px (10-15% height).
        # So we can safely crop vertically to skip the text, and be generous horizontally.
        y1 = int(h * 0.095)  # Start just below the "BALL" text
        y2 = int(h * 0.25)   # End below the digit (avoid bottom border)
        x1 = int(w * 0.72)   # Skip "BALL" text on left
        x2 = int(w * 0.91)   # Avoid right border (bright gray)

        if y2 <= y1 or x2 <= x1:
            return None

        return ui_region[y1:y2, x1:x2]

    def _has_ball_number(self, ui_region: np.ndarray, threshold=80) -> bool:
        """Check if the ball number digit is visible (any digit present).
        
        Instead of trying to OCR which digit, we just check for sufficient
        bright content in the digit area. When the game is over, this area
        is empty/dark. During play, a digit (1/2/3) is displayed.
        
        Returns True if a digit appears present, False if area is empty.
        """
        roi = self._get_ball_number_region(ui_region)
        if roi is None:
            return False

        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY) if len(roi.shape) == 3 else roi
        _, binary = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)
        
        bright_pixels = np.sum(binary > 0)
        total_pixels = binary.size
        bright_ratio = bright_pixels / max(total_pixels, 1)
        
        # A digit like "1" occupies ~8-15% of this tight crop.
        # Background stars can cause ~2-3% noise.
        # So we use 5% as a safe threshold.
        return bright_ratio > 0.05

    def _segment_digits(self, score_roi: np.ndarray, min_digit_w=4, threshold=120):
        """Segment individual digits using vertical projection profiling.
        
        Sums bright pixels per column and splits at gaps (columns with no
        bright pixels). Also handles merged digits (like 2 and 5) by checking
        for vertical "weak spots" in wide blobs.
        
        Returns list of (x, y, w, h) bounding boxes sorted left-to-right.
        """
        gray = score_roi if len(score_roi.shape) == 2 else cv2.cvtColor(score_roi, cv2.COLOR_BGR2GRAY)
        _, binary = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)

        # Dilate to connect the dot-matrix pixels within each digit
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        binary = cv2.dilate(binary, kernel, iterations=1)

        h, w = binary.shape[:2]

        # Vertical projection: sum bright pixels in each column
        col_sums = np.sum(binary, axis=0) / 255

        # First pass: split by empty columns (traditional gap)
        initial_boxes = []
        in_digit = False
        start_x = 0

        for x in range(w):
            if col_sums[x] > 0 and not in_digit:
                start_x = x
                in_digit = True
            elif col_sums[x] == 0 and in_digit:
                width = x - start_x
                if width >= min_digit_w:
                    initial_boxes.append((start_x, width))
                in_digit = False

        if in_digit:
            width = w - start_x
            if width >= min_digit_w:
                initial_boxes.append((start_x, width))

        # Second pass: check for merged digits (recursive split)
        final_boxes = []
        queue = list(initial_boxes)
        
        while queue:
            x, width = queue.pop(0)
            
            splitted = False
            if width > 18:
                # Look for a valley in the column sums within this blob
                blob_cols = col_sums[x:x+width]

                # Find the minimum column sum in the middle region (exclude edges)
                padding = 4
                if width > 2 * padding:
                    middle_region = blob_cols[padding:-padding]
                    min_val = np.min(middle_region)
                    # Find index of min_val in middle_region
                    min_idx_rel = np.argmin(middle_region)
                    min_idx = min_idx_rel + padding

                    # If the connection is thin (e.g. <= 6 pixels vertically), separate them.
                    if min_val <= 6:
                        split_x = x + min_idx
                        w1 = min_idx
                        w2 = width - min_idx

                        if w1 >= min_digit_w and w2 >= min_digit_w:
                            # Add split parts back to the FRONT of the queue to re-check them
                            queue.insert(0, (split_x, w2))
                            queue.insert(0, (x, w1))
                            splitted = True

            if not splitted:
                final_boxes.append((x, width))

        # Sort boxes by x coordinate just to be safe
        final_boxes.sort(key=lambda b: b[0])

        # Convert to (x, y, w, h) boxes
        result_boxes = []
        for x, w_box in final_boxes:
            # Find vertical extent for each confirmed digit
            digit_col = binary[:, x:x+w_box]
            row_sums = np.sum(digit_col, axis=1)
            nonzero_rows = np.where(row_sums > 0)[0]
            if len(nonzero_rows) > 0:
                y1 = int(nonzero_rows[0])
                y2 = int(nonzero_rows[-1]) + 1
                result_boxes.append((x, y1, w_box, y2 - y1))

        return result_boxes

    def _match_digit(self, digit_img: np.ndarray) -> tuple[str, float]:
        """Match a digit image against all templates.
        
        Returns (digit_str, confidence) where confidence is 0-1.
        """
        if not self.templates:
            return "?", 0.0

        # Normalize to template size
        resized = cv2.resize(digit_img, (TEMPLATE_W, TEMPLATE_H),
                             interpolation=cv2.INTER_AREA)
        _, resized = cv2.threshold(resized, 120, 255, cv2.THRESH_BINARY)

        best_digit = "?"
        best_score = -1.0

        for digit, tmpl in self.templates.items():
            # Normalized cross-correlation
            result = cv2.matchTemplate(
                resized.astype(np.float32),
                tmpl.astype(np.float32),
                cv2.TM_CCOEFF_NORMED
            )
            score = float(result[0, 0])
            if score > best_score:
                best_score = score
                best_digit = digit

        return best_digit, max(0.0, best_score)

        try:
            return int(score_str)
        except ValueError:
            return None

    def _read_int_from_roi(self, roi: np.ndarray, min_conf=0.4, threshold=120) -> int | None:
        """Generic integer reader from a specific ROI."""
        if roi is None:
            return None
            
        digit_boxes = self._segment_digits(roi, threshold=threshold)
        # For Ball count, we might find noise, but usually just one digit.
        if not digit_boxes:
            return None

        gray_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY) if len(roi.shape) == 3 else roi
        score_str = ""
        
        for box in digit_boxes:
            x, y, w, h = box
            digit_img = gray_roi[y:y+h, x:x+w]
            digit, conf = self._match_digit(digit_img)
            if conf < min_conf:
                continue # Skip low confidence garbage
            score_str += digit

        if not score_str:
            return None

        try:
            return int(score_str)
        except ValueError:
            return None

    def _read_score(self, ui_region: np.ndarray) -> int | None:
        """Read the score from the UI region using template matching."""
        if not self.templates:
            return None
        
        # Use existing specific logic for score (stricter validation)
        score_roi = self._get_score_region(ui_region)
        if score_roi is None:
            return None

        # Segment digits
        digit_boxes = self._segment_digits(score_roi)
        if not digit_boxes:
            return None

        # Match each digit
        gray_roi = cv2.cvtColor(score_roi, cv2.COLOR_BGR2GRAY) if len(score_roi.shape) == 3 else score_roi
        score_str = ""
        min_conf = 1.0

        for box in digit_boxes:
            x, y, w, h = box
            digit_img = gray_roi[y:y+h, x:x+w]
            digit, conf = self._match_digit(digit_img)
            score_str += digit
            min_conf = min(min_conf, conf)

        # Stricter for score: if ANY digit is dubious, fail whole read
        if "?" in score_str or min_conf < 0.3:
            return None

        try:
            return int(score_str)
        except ValueError:
            return None

    def read_state(self, ui_region: np.ndarray) -> UIState:
        """Extract full UI state from the image."""
        if ui_region is None:
            return UIState(self.last_score, self.last_ball, False)

        now = time.time()

        # Throttle reads
        if now - self._last_read_time < self._read_interval:
            return UIState(self.last_score, self.last_ball, False)
        self._last_read_time = now

        try:
            # Read score via template matching
            score = self._read_score(ui_region)
            if score is not None and score >= self.last_score:
                self.last_score = score

            # Ball number presence check (brightness-based)
            ball_visible = self._has_ball_number(ui_region)
            if ball_visible:
                # We know a digit is there; keep last_ball as-is (1, 2, or 3)
                # We can't easily OCR which digit it is with the current approach,
                # but for auto-close we only care about presence vs absence.
                if self.last_ball is None:
                    self.last_ball = 1  # Assume ball 1 if we lost track
            else:
                self.last_ball = None

            # Game over: check if most of the UI is dim (game over screen is dark)
            # Simple heuristic: if very few bright pixels, likely game over
            gray = cv2.cvtColor(ui_region, cv2.COLOR_BGR2GRAY)
            bright_ratio = np.sum(gray > 150) / gray.size
            game_over = bool(bright_ratio < 0.01)  # Almost no bright content

            return UIState(self.last_score, self.last_ball, game_over)

        except Exception as e:
            pass

        return UIState(self.last_score, self.last_ball, False)

    def reset(self):
        """Reset score tracking (e.g., on game restart)."""
        self.last_score = 0
        self.last_ball = 1
