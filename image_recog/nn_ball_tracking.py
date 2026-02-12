"""Neural-network ball tracker using a YOLOv8-exported ONNX model.

Drop-in replacement for BallTracker — same public interface:
    tracker = NNBallTracker()
    isolated_img, stats, debug_info = tracker.update(frame)

    stats = {
        "pos":          (x, y) | None,
        "velocity":     (vx, vy),
        "acceleration": (ax, ay),
        "confidence":   float,
    }
"""

import os
import time

import cv2
import numpy as np

try:
    import onnxruntime as ort
except ImportError:
    ort = None
    print("[NNBallTracker] WARNING: onnxruntime not installed. "
          "pip install onnxruntime-gpu  (or onnxruntime for CPU)")


class NNBallTracker:
    """YOLO-ONNX ball detector with velocity/acceleration physics."""

    # ── Tunables ──────────────────────────────────────────────────────
    INPUT_SIZE = 640          # Model input resolution
    CONF_THRESH = 0.35        # Min YOLO confidence to accept a detection
    MAX_HOLD_FRAMES = 12      # Hold last pos when detection briefly drops
    FORGET_FRAMES = 60        # Full reset after ~2 s @ 30 fps
    # ─────────────────────────────────────────────────────────────────

    def __init__(self, model_path: str | None = None):
        if model_path is None:
            model_path = os.path.join(
                os.path.dirname(__file__), "..", "models", "ball_detector.onnx")

        self.session = None
        self.input_name = None
        self.output_names = None

        if ort is not None and os.path.exists(model_path):
            available = ort.get_available_providers()
            providers = []
            # Prefer DirectML (Windows GPU via DirectX 12, no CUDA needed)
            if "DmlExecutionProvider" in available:
                providers.append("DmlExecutionProvider")
            # Then try CUDA if available
            if "CUDAExecutionProvider" in available:
                providers.append("CUDAExecutionProvider")
            providers.append("CPUExecutionProvider")

            self.session = ort.InferenceSession(model_path, providers=providers)
            self.input_name = self.session.get_inputs()[0].name
            self.output_names = [o.name for o in self.session.get_outputs()]
            active = self.session.get_providers()
            print(f"[NNBallTracker] Loaded {model_path}")
            print(f"[NNBallTracker] Providers: {active}")
        else:
            reason = "onnxruntime missing" if ort is None else f"model not found at {model_path}"
            print(f"[NNBallTracker] WARNING: running without model ({reason})")
            print("[NNBallTracker] All detections will return None until a model is provided.")

        # State
        self.prev_pos = None
        self.prev_vel = (0, 0)
        self.prev_time = None
        self.velocity = (0, 0)
        self.acceleration = (0, 0)
        self.missing_frames = 0
        self.confidence = 0.0

        # Frame differencing (feeds the CNN vision branch)
        self.prev_gray = None
        self.MOTION_THRESH = 20

        # Frame dims (updated each frame)
        self.frame_h = 0
        self.frame_w = 0

    # ── Preprocessing ────────────────────────────────────────────────

    def _preprocess(self, frame: np.ndarray) -> tuple[np.ndarray, float, float]:
        """Resize + pad to INPUT_SIZE×INPUT_SIZE, return (blob, scale, pad_offset).

        Uses letterbox padding to preserve aspect ratio.
        """
        h, w = frame.shape[:2]
        scale = min(self.INPUT_SIZE / w, self.INPUT_SIZE / h)
        new_w = int(w * scale)
        new_h = int(h * scale)

        resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

        # Pad to square
        canvas = np.full((self.INPUT_SIZE, self.INPUT_SIZE, 3), 114, dtype=np.uint8)
        pad_x = (self.INPUT_SIZE - new_w) // 2
        pad_y = (self.INPUT_SIZE - new_h) // 2
        canvas[pad_y:pad_y + new_h, pad_x:pad_x + new_w] = resized

        # HWC BGR → CHW RGB float32 [0,1]
        blob = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        blob = blob.transpose(2, 0, 1)  # CHW
        blob = np.expand_dims(blob, 0)   # NCHW

        return blob, scale, pad_x, pad_y

    # ── Postprocessing ───────────────────────────────────────────────

    def _postprocess(self, output: np.ndarray, scale: float,
                     pad_x: int, pad_y: int) -> list[dict]:
        """Parse YOLO output into list of {pos, conf, bbox}.

        YOLOv8 ONNX output shape: [1, 5, N] where 5 = [cx, cy, w, h, conf]
        for single-class models, or [1, 4+num_classes, N].
        """
        # output shape could be [1, 5, N] or [1, N, 5+]
        preds = output[0]  # remove batch dim

        # Transpose if needed: we want [N, 5+]
        if preds.shape[0] < preds.shape[1]:
            preds = preds.T  # [5, N] → [N, 5]

        detections = []
        for det in preds:
            if len(det) == 5:
                cx, cy, w, h, conf = det
            elif len(det) > 5:
                # Multi-class: [cx, cy, w, h, cls0_conf, cls1_conf, ...]
                cx, cy, w, h = det[:4]
                conf = float(np.max(det[4:]))
            else:
                continue

            if conf < self.CONF_THRESH:
                continue

            # Map back to original frame coords
            orig_cx = (cx - pad_x) / scale
            orig_cy = (cy - pad_y) / scale

            detections.append({
                "pos": (int(round(orig_cx)), int(round(orig_cy))),
                "conf": float(conf),
                "bbox_w": w / scale,
                "bbox_h": h / scale,
            })

        # Sort by confidence descending
        detections.sort(key=lambda d: d["conf"], reverse=True)
        return detections

    # ── Main detection ───────────────────────────────────────────────

    def detect_ball(self, frame: np.ndarray):
        """Run YOLO inference. Returns (center, radius, debug_info)."""
        if frame is None or self.session is None:
            return None, None, {}

        blob, scale, pad_x, pad_y = self._preprocess(frame)
        outputs = self.session.run(self.output_names, {self.input_name: blob})
        detections = self._postprocess(outputs[0], scale, pad_x, pad_y)

        debug_info = {"detections": detections}

        if detections:
            best = detections[0]
            center = best["pos"]
            # Approximate radius from bbox
            radius = int(max(best["bbox_w"], best["bbox_h"]) / 2)
            radius = max(radius, 4)
            self.confidence = best["conf"]
            debug_info["all_detections"] = len(detections)
            return center, radius, debug_info

        self.confidence = max(0.0, self.confidence - 0.12)
        return None, None, debug_info

    # ── Frame-level update (public API, matches BallTracker) ─────────

    def update(self, frame: np.ndarray):
        """Process a new frame. Returns (isolated_img, stats, debug_info)."""
        if frame is None:
            empty = np.zeros((100, 100, 3), dtype=np.uint8)
            return empty, {
                "pos": None, "velocity": (0, 0),
                "acceleration": (0, 0), "confidence": 0.0
            }, {}

        current_time = time.time()
        self.frame_h, self.frame_w = frame.shape[:2]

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
            self.velocity = (0, 0)
            self.acceleration = (0, 0)
            self.prev_vel = (0, 0)
            self.confidence = 0.0

        # ---- Frame differencing (feeds CNN vision branch) ----
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Handle resolution changes
        if self.prev_gray is not None and self.prev_gray.shape != gray.shape:
            self.prev_gray = None

        if self.prev_gray is not None:
            diff = cv2.absdiff(self.prev_gray, gray)
            _, thresh = cv2.threshold(
                diff, self.MOTION_THRESH, 255, cv2.THRESH_BINARY)
            # Morphological cleanup
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)
            debug_info["diff"] = diff
            debug_info["thresh"] = thresh
        self.prev_gray = gray

        # Render isolated ball image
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
