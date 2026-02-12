import cv2
import numpy as np
import time
import os


class BallTracker:
    """Two-box attention tracker for pinball with template-validated detection.

    Maintains two conceptual rectangles:

    1. **Belief box** (yellow in debug) — "where we THINK the ball is."
       Only moves on motion-confirmed, template-validated detections.
       Static Hough hits inside this box reset the expansion timer but
       never move the box — and only if they also pass template matching.

    2. **Search box** (green in debug) — "where we're LOOKING."
       Starts tight around the belief box.  If we get zero valid
       candidates near the belief box for several frames, the search
       box grows.  Once it finds the ball with motion + template match,
       the belief box jumps there and the search box snaps tight again.

    Key anti-false-positive measures:
    - Template matching against the actual ball texture
    - Velocity-consistency gating (penalizes impossible jumps)
    - Confidence decay (breaks false locks when only static Hough fires)
    """

    # --- Tunables --------------------------------------------------------
    BELIEF_HALF = 50          # Half-size of the belief box (px)
    SEARCH_HALF_MIN = 60      # Tight search box half-size (px)
    SEARCH_HALF_MAX = 400     # Max search — effectively full-frame
    SEARCH_GROW_PX = 15       # Search box growth per missed frame
    STATIC_HOLD_DIST = 40     # Max dist from belief center for a static
                              #   hit to count as "near enough"
    EXPAND_DELAY = 5          # Frames with zero near-hits before search grows
    MOTION_THRESH = 20        # absdiff threshold
    SAT_CUTOFF = 60           # Max saturation in motion mask
    HOUGH_P1 = 100
    HOUGH_P2_MOTION = 15
    HOUGH_P2_STATIC = 10
    MIN_RADIUS = 2
    MAX_RADIUS = 18
    MAX_HOLD_FRAMES = 12      # Frames to hold last pos in output
    FORGET_FRAMES = 60        # Full reset after ~2s @30fps (was 120)
    COLOR_SAT_STRICT = 35
    COLOR_VAL_STRICT = 70
    COLOR_SAT_LENIENT = 55
    COLOR_VAL_LENIENT = 45
    NUDGE_ALPHA = 0.6

    # Template matching
    TEMPLATE_MIN_SCORE = 0.45   # Minimum normalized cross-correlation score
    TEMPLATE_PATCH_PAD = 6      # Extra pixels around radius for patch extraction

    # Velocity consistency
    MAX_JUMP_PX = 120            # Max allowed jump from predicted position
    JUMP_P2_PENALTY = 10         # Extra param2 required for far-away candidates

    # Confidence decay
    CONFIDENCE_MOTION_SET = 1.0  # Confidence on motion-confirmed detection
    CONFIDENCE_STATIC_DECAY = 0.08  # Per-frame decay on static-only hold
    CONFIDENCE_MISS_DECAY = 0.12    # Per-frame decay on complete miss
    CONFIDENCE_EXPAND_THRESH = 0.3  # Force search expansion below this
    CONFIDENCE_RESET_THRESH = 0.0   # Force full search at zero
    # ---------------------------------------------------------------------

    def __init__(self):
        # Belief box center (None = cold start)
        self.belief_cx = None
        self.belief_cy = None
        self.has_ever_locked = False

        # Search box
        self.search_cx = None
        self.search_cy = None
        self.search_half = self.SEARCH_HALF_MIN
        self.no_near_hit_frames = 0   # Consecutive frames with no hit near belief

        # Frame dimensions (updated each frame)
        self.frame_h = 0
        self.frame_w = 0

        # Ball state
        self.prev_pos = None
        self.prev_vel = (0, 0)
        self.prev_time = None
        self.velocity = (0, 0)
        self.acceleration = (0, 0)

        self.prev_frame_gray = None
        self.missing_frames = 0

        # Confidence score (1.0 = certain, 0.0 = lost)
        self.confidence = 0.0

        # Load ball template for template matching
        self.ball_templates = self._load_templates()

    # ----- template loading ----------------------------------------------

    def _load_templates(self):
        """Load the ball template at multiple scales for multi-scale matching."""
        template_path = os.path.join(
            os.path.dirname(__file__), "ball_template.png")
        if not os.path.exists(template_path):
            print(f"[BallTracker] WARNING: ball_template.png not found at {template_path}")
            return []

        tmpl = cv2.imread(template_path, cv2.IMREAD_GRAYSCALE)
        if tmpl is None:
            print(f"[BallTracker] WARNING: could not read ball_template.png")
            return []

        templates = []
        # Generate templates at multiple scales to handle size variation
        for scale in [0.6, 0.8, 1.0, 1.2, 1.5]:
            h, w = tmpl.shape[:2]
            new_w = max(3, int(w * scale))
            new_h = max(3, int(h * scale))
            resized = cv2.resize(tmpl, (new_w, new_h), interpolation=cv2.INTER_AREA)
            templates.append(resized)

        print(f"[BallTracker] Loaded ball template ({tmpl.shape[1]}x{tmpl.shape[0]}) "
              f"at {len(templates)} scales")
        return templates

    # ----- helpers -------------------------------------------------------

    def _clamp_roi(self, cx, cy, half, h, w):
        """Return (x1, y1, x2, y2) clamped to frame bounds."""
        return (max(0, cx - half), max(0, cy - half),
                min(w, cx + half), min(h, cy + half))

    def _plunger_ref(self):
        """Default position: plunger lane (bottom-right)."""
        return (int(self.frame_w * 0.90), int(self.frame_h * 0.80))

    def _validate_color(self, hsv, cx, cy, lenient=False):
        """Check if a candidate point looks silver/white."""
        y1 = max(0, cy - 3)
        y2 = min(hsv.shape[0], cy + 4)
        x1 = max(0, cx - 3)
        x2 = min(hsv.shape[1], cx + 4)
        patch = hsv[y1:y2, x1:x2]
        if patch.size == 0:
            return False
        mean = np.mean(patch, axis=(0, 1))
        sat, val = mean[1], mean[2]
        if lenient:
            return sat <= self.COLOR_SAT_LENIENT and val >= self.COLOR_VAL_LENIENT
        return sat <= self.COLOR_SAT_STRICT and val >= self.COLOR_VAL_STRICT

    def _template_score(self, gray, cx, cy, r):
        """Score a candidate against the ball template using normalized cross-correlation.

        Returns the best match score across all template scales (0.0 to 1.0).
        Returns 1.0 if no templates are loaded (graceful fallback).
        """
        if not self.ball_templates:
            return 1.0  # No template → skip validation

        pad = r + self.TEMPLATE_PATCH_PAD
        y1 = max(0, cy - pad)
        y2 = min(gray.shape[0], cy + pad)
        x1 = max(0, cx - pad)
        x2 = min(gray.shape[1], cx + pad)
        patch = gray[y1:y2, x1:x2]

        if patch.shape[0] < 5 or patch.shape[1] < 5:
            return 0.0

        best_score = 0.0
        for tmpl in self.ball_templates:
            # Template must be smaller than patch
            if tmpl.shape[0] > patch.shape[0] or tmpl.shape[1] > patch.shape[1]:
                continue
            result = cv2.matchTemplate(patch, tmpl, cv2.TM_CCOEFF_NORMED)
            _, max_val, _, _ = cv2.minMaxLoc(result)
            best_score = max(best_score, max_val)

        return best_score

    def _predicted_pos(self, dt=0.033):
        """Predict where the ball should be based on last position + velocity."""
        if self.prev_pos is None:
            return None
        px = self.prev_pos[0] + self.velocity[0] * dt
        py = self.prev_pos[1] + self.velocity[1] * dt
        return (px, py)

    def _jump_distance(self, candidate_pos):
        """Distance from candidate to predicted position (or last known pos)."""
        predicted = self._predicted_pos()
        if predicted is None:
            return 0  # No history → no penalty
        return np.hypot(candidate_pos[0] - predicted[0],
                        candidate_pos[1] - predicted[1])

    def _hough_in_roi(self, gray_roi, p2):
        if gray_roi.size == 0:
            return None
        return cv2.HoughCircles(
            gray_roi, cv2.HOUGH_GRADIENT, dp=1, minDist=30,
            param1=self.HOUGH_P1, param2=p2,
            minRadius=self.MIN_RADIUS, maxRadius=self.MAX_RADIUS)

    def _best_circle(self, circles, roi_x1, roi_y1, hsv, gray,
                     ref_pt=None, lenient=False, require_template=True):
        """Pick the best color+template-valid circle, preferring closest to ref_pt."""
        if circles is None:
            return None
        if ref_pt is None and not self.has_ever_locked:
            ref_pt = self._plunger_ref()
        best = None
        best_score = 1e9
        for circ in circles[0, :]:
            lcx, lcy, r = circ
            gcx, gcy = int(roi_x1 + lcx), int(roi_y1 + lcy)
            if not self._validate_color(hsv, gcx, gcy, lenient=lenient):
                continue
            # Template matching validation
            if require_template:
                tscore = self._template_score(gray, gcx, gcy, int(r))
                if tscore < self.TEMPLATE_MIN_SCORE:
                    continue
            score = np.hypot(gcx - ref_pt[0], gcy - ref_pt[1]) if ref_pt else 0
            if score < best_score:
                best_score = score
                best = ((gcx, gcy), int(r))
        return best

    # ----- main detection ------------------------------------------------

    def detect_ball(self, frame):
        if frame is None:
            return None, None, {}

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        fh, fw = gray.shape
        self.frame_h, self.frame_w = fh, fw

        if (self.prev_frame_gray is not None
                and self.prev_frame_gray.shape != gray.shape):
            self.prev_frame_gray = None

        if self.prev_frame_gray is None:
            self.prev_frame_gray = gray
            return None, None, {}

        # ---- Full-frame diff + cleanup ----
        diff_full = cv2.absdiff(self.prev_frame_gray, gray)
        _, thresh_full = cv2.threshold(
            diff_full, self.MOTION_THRESH, 255, cv2.THRESH_BINARY)
        sat_mask = (hsv[:, :, 1] < self.SAT_CUTOFF).astype(np.uint8) * 255
        thresh_full = cv2.bitwise_and(thresh_full, thresh_full, mask=sat_mask)

        # Mask out flipper zone — flippers moving create false motion blobs
        flipper_y = int(fh * 0.88)
        thresh_full[flipper_y:, :] = 0

        kernel = np.ones((3, 3), np.uint8)
        thresh_clean = cv2.morphologyEx(thresh_full, cv2.MORPH_OPEN, kernel)
        thresh_clean = cv2.dilate(thresh_clean, kernel, iterations=2)
        self.prev_frame_gray = gray

        debug_info = {"diff": diff_full, "thresh": thresh_clean}

        # ---- Cold start: seed both boxes at plunger lane ----
        if self.belief_cx is None:
            plunger = self._plunger_ref()
            self.belief_cx, self.belief_cy = plunger
            self.search_cx, self.search_cy = plunger
            self.search_half = self.SEARCH_HALF_MAX

        # ---- Confidence-driven search expansion ----
        # If confidence is very low, force expansion even if static Hough fires
        if self.confidence <= self.CONFIDENCE_RESET_THRESH and self.has_ever_locked:
            self.search_half = self.SEARCH_HALF_MAX
        elif self.confidence < self.CONFIDENCE_EXPAND_THRESH and self.has_ever_locked:
            self.search_half = min(
                self.search_half + self.SEARCH_GROW_PX * 2,
                self.SEARCH_HALF_MAX)

        # Keep search box centered on belief when tight
        if self.search_half <= self.SEARCH_HALF_MIN * 1.5:
            self.search_cx, self.search_cy = self.belief_cx, self.belief_cy

        is_expanded = self.search_half > self.SEARCH_HALF_MIN * 1.5

        # ---- Determine search region ----
        sx1, sy1, sx2, sy2 = self._clamp_roi(
            self.search_cx, self.search_cy, self.search_half, fh, fw)
        search_gray = gray[sy1:sy2, sx1:sx2]
        search_thresh = thresh_clean[sy1:sy2, sx1:sx2]

        center = None
        radius = None
        motion_confirmed = False

        # ============================================================
        #  STEP 1 — Motion-based detection inside search box
        # ============================================================
        contours, _ = cv2.findContours(
            search_thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        candidates = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if not (5 < area < 1200):
                continue
            x, y, w, h = cv2.boundingRect(cnt)
            pad = 10
            rx1 = max(0, x - pad)
            ry1 = max(0, y - pad)
            rx2 = min(search_gray.shape[1], x + w + pad)
            ry2 = min(search_gray.shape[0], y + h + pad)
            roi = search_gray[ry1:ry2, rx1:rx2]

            # Velocity-consistency gating: increase Hough strictness for
            # candidates far from predicted position
            p2 = self.HOUGH_P2_MOTION
            candidate_center_g = (sx1 + rx1 + (rx2 - rx1) // 2,
                                  sy1 + ry1 + (ry2 - ry1) // 2)
            jump = self._jump_distance(candidate_center_g)
            if jump > self.MAX_JUMP_PX:
                p2 += self.JUMP_P2_PENALTY  # Harder to pass for far candidates

            circles = self._hough_in_roi(roi, p2)
            if circles is not None:
                lx, ly, r = circles[0, 0]
                gcx = int(sx1 + rx1 + lx)
                gcy = int(sy1 + ry1 + ly)
                if not self._validate_color(hsv, gcx, gcy, lenient=is_expanded):
                    continue
                # Template matching validation
                tscore = self._template_score(gray, gcx, gcy, int(r))
                if tscore < self.TEMPLATE_MIN_SCORE:
                    continue
                candidates.append(((gcx, gcy), int(r)))

        if candidates:
            ref = self.prev_pos or (self.belief_cx, self.belief_cy)
            if not self.has_ever_locked:
                ref = self._plunger_ref()
            best = min(candidates, key=lambda c: np.hypot(
                c[0][0] - ref[0], c[0][1] - ref[1]))
            center, radius = best
            motion_confirmed = True

        # ============================================================
        #  STEP 2 — Static Hough inside BELIEF box only
        #  Now also requires template matching to prevent bumper locks
        # ============================================================
        static_near_belief = False
        if center is None:
            bx1, by1, bx2, by2 = self._clamp_roi(
                self.belief_cx, self.belief_cy, self.BELIEF_HALF, fh, fw)
            belief_gray = gray[by1:by2, bx1:bx2]
            circles = self._hough_in_roi(belief_gray, self.HOUGH_P2_STATIC)
            hit = self._best_circle(
                circles, bx1, by1, hsv, gray,
                ref_pt=(self.belief_cx, self.belief_cy),
                lenient=True,
                require_template=True)  # Template validation on static too!
            if hit:
                dist = np.hypot(hit[0][0] - self.belief_cx,
                                hit[0][1] - self.belief_cy)
                if dist <= self.STATIC_HOLD_DIST:
                    # Ball is still here — report it but don't move belief
                    center, radius = hit
                    static_near_belief = True

        # ============================================================
        #  STEP 3 — Motion centroid nudge (search box only)
        # ============================================================
        if center is None:
            motion_pixels = cv2.findNonZero(search_thresh)
            if motion_pixels is not None and len(motion_pixels) > 8:
                mc = np.mean(motion_pixels, axis=0)[0]
                nudge_gx = int(sx1 + mc[0])
                nudge_gy = int(sy1 + mc[1])
                self.search_cx = int(self.search_cx * (1 - self.NUDGE_ALPHA)
                                     + nudge_gx * self.NUDGE_ALPHA)
                self.search_cy = int(self.search_cy * (1 - self.NUDGE_ALPHA)
                                     + nudge_gy * self.NUDGE_ALPHA)

        # ============================================================
        #  Update boxes + confidence
        # ============================================================
        if motion_confirmed and center is not None:
            # High confidence: move belief AND snap search tight
            self.belief_cx, self.belief_cy = center
            self.search_cx, self.search_cy = center
            self.search_half = self.SEARCH_HALF_MIN
            self.has_ever_locked = True
            self.no_near_hit_frames = 0
            self.confidence = self.CONFIDENCE_MOTION_SET

        elif static_near_belief:
            # Ball might be here — hold belief, but decay confidence
            # (if it's really the ball and starts moving, we'll get motion confirmation)
            self.no_near_hit_frames = 0
            self.search_cx, self.search_cy = self.belief_cx, self.belief_cy
            self.confidence = max(0.0, self.confidence - self.CONFIDENCE_STATIC_DECAY)

        else:
            # No valid hit near belief
            self.no_near_hit_frames += 1
            self.confidence = max(0.0, self.confidence - self.CONFIDENCE_MISS_DECAY)
            if self.no_near_hit_frames > self.EXPAND_DELAY:
                self.search_half = min(
                    self.search_half + self.SEARCH_GROW_PX,
                    self.SEARCH_HALF_MAX)

        # ---- Debug rects ----
        debug_info["belief_rect"] = self._clamp_roi(
            self.belief_cx, self.belief_cy, self.BELIEF_HALF, fh, fw)
        debug_info["search_rect"] = self._clamp_roi(
            self.search_cx, self.search_cy, self.search_half, fh, fw)
        debug_info["confidence"] = self.confidence

        return center, radius, debug_info

    # ----- frame-level update --------------------------------------------

    def update(self, frame):
        """Process a new frame.  Returns (isolated_img, stats, debug_info)."""
        current_time = time.time()

        center, radius, debug_info = self.detect_ball(frame)
        detected = center is not None
        current_pos = None

        if detected:
            self.missing_frames = 0
            current_pos = center
            if radius is None:
                radius = 6
        elif self.prev_pos is not None and self.missing_frames < self.MAX_HOLD_FRAMES:
            self.missing_frames += 1
            current_pos = self.prev_pos
            radius = 6
        else:
            self.missing_frames += 1

        # Physics — only on real detections
        if detected and current_pos is not None:
            if self.prev_pos is not None and self.prev_time is not None:
                dt = current_time - self.prev_time
                if 0 < dt < 0.5:
                    vx = (current_pos[0] - self.prev_pos[0]) / dt
                    vy = (current_pos[1] - self.prev_pos[1]) / dt
                    self.velocity = (vx, vy)
                    ax = (vx - self.prev_vel[0]) / dt
                    ay = (vy - self.prev_vel[1]) / dt
                    self.acceleration = (ax, ay)
                    self.prev_vel = (vx, vy)
            self.prev_pos = current_pos
            self.prev_time = current_time

        # Full reset after prolonged loss
        if self.missing_frames > self.FORGET_FRAMES:
            self.prev_pos = None
            self.belief_cx = None
            self.belief_cy = None
            self.search_cx = None
            self.search_cy = None
            self.search_half = self.SEARCH_HALF_MIN
            self.has_ever_locked = False
            self.no_near_hit_frames = 0
            self.confidence = 0.0
            self.velocity = (0, 0)
            self.acceleration = (0, 0)
            self.prev_vel = (0, 0)

        # Render
        h, w = frame.shape[:2]
        isolated_img = np.zeros((h, w, 3), dtype=np.uint8)
        if current_pos is not None:
            cv2.circle(isolated_img, current_pos, radius, (255, 255, 255), -1)

        stats = {
            "pos": current_pos,
            "velocity": self.velocity,
            "acceleration": self.acceleration,
            "confidence": self.confidence,
        }
        return isolated_img, stats, debug_info
