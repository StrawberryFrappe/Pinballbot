"""Automated data collection for ball-detection model training.

Captures game frames and uses the existing BallTracker to generate
noisy YOLO-format bounding-box labels.  You then review/correct
the labels with review_annotations.py before training.

Usage:
    python tools/collect_data.py --exe-path "H:\\p\\pinball.exe" --count 300

Output structure:
    data/ball_dataset/
        images/train/   ← saved PNG frames
        labels/train/   ← YOLO .txt files  (class cx cy w h)
"""

import argparse
import os
import sys
import time

import cv2
import numpy as np
from PIL import Image
from mss import mss

# Allow imports from project root
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from image_recog import screen_capture, image_processing
from image_recog.ball_tracking import BallTracker

# ── Paths ─────────────────────────────────────────────────────────────
_DATA_ROOT = os.path.join(os.path.dirname(__file__), "..", "data", "ball_dataset")
_IMG_DIR = os.path.join(_DATA_ROOT, "images", "train")
_LBL_DIR = os.path.join(_DATA_ROOT, "labels", "train")

# ── YOLO label helpers ────────────────────────────────────────────────
BALL_CLASS_ID = 0
# Fixed bounding-box size in pixels (ball is ~12-16 px diameter)
BBOX_HALF = 14  # → 28×28 box around center


def _save_yolo_label(path: str, cx: float, cy: float,
                     bw: float, bh: float) -> None:
    """Write a single YOLO label line: <class> <cx> <cy> <w> <h>."""
    with open(path, "w") as f:
        f.write(f"{BALL_CLASS_ID} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n")


def _save_empty_label(path: str) -> None:
    """Write an empty label file (no ball visible)."""
    with open(path, "w") as f:
        pass  # empty file = no objects


# ── Main ──────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Collect training data for ball detector")
    parser.add_argument("--exe-path", default=r"H:\\p\\pinball.exe",
                        help="Path to the pinball executable")
    parser.add_argument("--count", type=int, default=300,
                        help="Number of frames to capture")
    parser.add_argument("--interval", type=int, default=3,
                        help="Capture every Nth frame (skip fast duplicates)")
    parser.add_argument("--conf-min", type=float, default=0.3,
                        help="Min tracker confidence to save a label "
                             "(below this → empty label)")
    args = parser.parse_args()

    # Ensure output dirs exist
    os.makedirs(_IMG_DIR, exist_ok=True)
    os.makedirs(_LBL_DIR, exist_ok=True)

    # Find game window
    windows = screen_capture.find_windows_by_exe(args.exe_path)
    if not windows:
        print("No windows found. Is the game running?")
        return
    hwnd = screen_capture.choose_window(windows)
    if hwnd is None:
        print("No window chosen; exiting")
        return

    tracker = BallTracker()
    saved = 0
    frame_idx = 0

    print(f"\n=== DATA COLLECTION ===")
    print(f"Target: {args.count} frames → {_IMG_DIR}")
    print(f"Capturing every {args.interval} frame(s), min conf {args.conf_min}")
    print(f"Press Q in the preview window to stop early.\n")

    cv2.namedWindow("Collect Preview", cv2.WINDOW_NORMAL)

    try:
        with mss() as sct:
            while saved < args.count:
                left, top, width, height = screen_capture.grab_window_rect(hwnd)
                if width <= 0 or height <= 0:
                    time.sleep(0.1)
                    continue

                monitor = {"left": left, "top": top,
                           "width": width, "height": height}
                sct_img = sct.grab(monitor)
                img = Image.frombytes("RGB", sct_img.size, sct_img.rgb)
                bgr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)

                game_region, _, _ = image_processing.isolate_ui_and_game(bgr)
                _, ball_stats, debug_info = tracker.update(game_region)

                frame_idx += 1
                if frame_idx % args.interval != 0:
                    continue

                # ── Save frame ──
                gh, gw = game_region.shape[:2]
                fname = f"frame_{saved:05d}"
                img_path = os.path.join(_IMG_DIR, f"{fname}.png")
                lbl_path = os.path.join(_LBL_DIR, f"{fname}.txt")

                cv2.imwrite(img_path, game_region)

                pos = ball_stats.get("pos")
                conf = ball_stats.get("confidence", 0.0)

                if pos is not None and conf >= args.conf_min:
                    # Normalized YOLO coordinates
                    cx = pos[0] / gw
                    cy = pos[1] / gh
                    bw = (BBOX_HALF * 2) / gw
                    bh = (BBOX_HALF * 2) / gh
                    _save_yolo_label(lbl_path, cx, cy, bw, bh)
                    status = f"LABEL cx={cx:.3f} cy={cy:.3f} conf={conf:.2f}"
                else:
                    _save_empty_label(lbl_path)
                    status = "EMPTY (no ball / low conf)"

                saved += 1

                # Show preview with box overlay
                preview = game_region.copy()
                if pos is not None and conf >= args.conf_min:
                    x1 = max(0, pos[0] - BBOX_HALF)
                    y1 = max(0, pos[1] - BBOX_HALF)
                    x2 = min(gw, pos[0] + BBOX_HALF)
                    y2 = min(gh, pos[1] + BBOX_HALF)
                    cv2.rectangle(preview, (int(x1), int(y1)),
                                  (int(x2), int(y2)), (0, 255, 0), 2)
                cv2.putText(preview, f"{saved}/{args.count}  {status}",
                            (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                            (0, 255, 255), 1)
                cv2.imshow("Collect Preview", preview)

                if saved % 50 == 0:
                    print(f"  [{saved}/{args.count}] saved")

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    print("Stopped early by user")
                    break

    except KeyboardInterrupt:
        print("Interrupted")
    finally:
        cv2.destroyAllWindows()

    print(f"\nDone! Saved {saved} frames to {_IMG_DIR}")
    print(f"Labels in {_LBL_DIR}")
    print(f"Next step: python tools/review_annotations.py")


if __name__ == "__main__":
    main()
