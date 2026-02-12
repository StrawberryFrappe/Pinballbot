"""Simple OpenCV annotation reviewer / editor for YOLO labels.

Controls:
    -> / D      Next frame
    <- / A      Previous frame
    X          Confirm NO BALL on this frame (clears label)
    C          Click to set new ball center (draws 28x28 box)
    S          Save changes (auto-saves on exit too)
    Q / ESC    Quit

Usage:
    python tools/review_annotations.py
    python tools/review_annotations.py --data-dir data/ball_dataset
"""

import argparse
import glob
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

_DATA_ROOT = os.path.join(os.path.dirname(__file__), "..", "data", "ball_dataset")
BBOX_HALF = 14
BALL_CLASS_ID = 0

# Review states
UNREVIEWED = 0
REVIEWED = 1


def _load_label(lbl_path: str):
    """Return (cx, cy, bw, bh) normalized or None if empty/missing."""
    if not os.path.exists(lbl_path):
        return None
    with open(lbl_path) as f:
        line = f.readline().strip()
    if not line:
        return None
    parts = line.split()
    if len(parts) < 5:
        return None
    return float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])


def _save_label(lbl_path: str, label):
    """Save label tuple or empty file."""
    with open(lbl_path, "w") as f:
        if label is not None:
            cx, cy, bw, bh = label
            f.write(f"{BALL_CLASS_ID} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n")


class Reviewer:
    def __init__(self, data_dir: str):
        img_dir = os.path.join(data_dir, "images", "train")
        self.lbl_dir = os.path.join(data_dir, "labels", "train")

        self.images = sorted(glob.glob(os.path.join(img_dir, "*.png")))
        if not self.images:
            print(f"No images found in {img_dir}")
            sys.exit(1)

        # Load all labels into memory for editing
        self.labels = {}      # basename -> label tuple or None
        self.reviewed = {}    # basename -> bool (has user explicitly reviewed it)
        for img_path in self.images:
            base = os.path.splitext(os.path.basename(img_path))[0]
            lbl_path = os.path.join(self.lbl_dir, f"{base}.txt")
            self.labels[base] = _load_label(lbl_path)
            self.reviewed[base] = False

        self.idx = 0
        self.dirty = set()  # bases that were modified
        self.click_mode = False

        n_labeled = sum(1 for v in self.labels.values() if v is not None)
        n_empty = len(self.labels) - n_labeled
        print(f"Loaded {len(self.images)} images ({n_labeled} labeled, {n_empty} empty)")
        print("Controls:")
        print("  <-/-> or A/D  Navigate frames")
        print("  C             Click mode: click to place ball label")
        print("  X             Confirm NO BALL on this frame")
        print("  S             Save changes")
        print("  Q / ESC       Save and quit")

    def _current_base(self) -> str:
        return os.path.splitext(os.path.basename(self.images[self.idx]))[0]

    def _draw(self):
        img = cv2.imread(self.images[self.idx])
        h, w = img.shape[:2]
        base = self._current_base()
        label = self.labels.get(base)
        is_reviewed = self.reviewed.get(base, False)

        # Draw bounding box
        if label is not None:
            cx, cy, bw, bh = label
            px = int(cx * w)
            py = int(cy * h)
            pw = int(bw * w / 2)
            ph = int(bh * h / 2)
            cv2.rectangle(img, (px - pw, py - ph), (px + pw, py + ph),
                          (0, 255, 0), 2)
            cv2.circle(img, (px, py), 3, (0, 0, 255), -1)
            status = f"BALL ({cx:.3f}, {cy:.3f})"
            color = (0, 255, 0)
        else:
            if is_reviewed:
                status = "NO BALL [confirmed]"
                color = (255, 200, 0)  # cyan-ish = confirmed empty
            else:
                status = "NO LABEL  [X=confirm no ball | C=click to label]"
                color = (0, 0, 255)

        # HUD
        mod = " *" if base in self.dirty else ""
        mode_txt = " [CLICK MODE - click on ball]" if self.click_mode else ""

        # Count reviewed
        n_reviewed = sum(1 for v in self.reviewed.values() if v)

        cv2.putText(img, f"[{self.idx+1}/{len(self.images)}] {base}{mod}  reviewed: {n_reviewed}/{len(self.images)}",
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(img, f"{status}{mode_txt}", (10, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

        cv2.imshow("Review Annotations", img)
        return img

    def _on_mouse(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and self.click_mode:
            img = cv2.imread(self.images[self.idx])
            h, w = img.shape[:2]
            base = self._current_base()
            cx = x / w
            cy = y / h
            bw = (BBOX_HALF * 2) / w
            bh = (BBOX_HALF * 2) / h
            self.labels[base] = (cx, cy, bw, bh)
            self.reviewed[base] = True
            self.dirty.add(base)
            self.click_mode = False
            self._draw()

    def _clear_label(self):
        """Mark current frame as confirmed no-ball."""
        base = self._current_base()
        self.labels[base] = None
        self.reviewed[base] = True
        self.dirty.add(base)

    def save_all(self):
        """Write all modified labels back to disk."""
        for base in self.dirty:
            lbl_path = os.path.join(self.lbl_dir, f"{base}.txt")
            _save_label(lbl_path, self.labels[base])
        if self.dirty:
            print(f"Saved {len(self.dirty)} modified labels")
        self.dirty.clear()

    def run(self):
        cv2.namedWindow("Review Annotations", cv2.WINDOW_NORMAL)
        cv2.setMouseCallback("Review Annotations", self._on_mouse)
        self._draw()

        while True:
            key = cv2.waitKey(0) & 0xFF

            if key in (ord("q"), 27):  # Q or ESC
                break
            elif key in (ord("d"), 83, 3):  # D or ->
                self.idx = min(self.idx + 1, len(self.images) - 1)
                self.click_mode = False
            elif key in (ord("a"), 81, 2):  # A or <-
                self.idx = max(self.idx - 1, 0)
                self.click_mode = False
            elif key == ord("x"):  # X = confirm no ball
                self._clear_label()
            elif key in (0, 255):  # DELETE key (various systems)
                self._clear_label()
            elif key == ord("c"):
                self.click_mode = not self.click_mode
            elif key == ord("s"):
                self.save_all()

            self._draw()

        self.save_all()
        cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description="Review YOLO annotations")
    parser.add_argument("--data-dir", default=_DATA_ROOT,
                        help="Root of ball_dataset")
    args = parser.parse_args()

    reviewer = Reviewer(args.data_dir)
    reviewer.run()


if __name__ == "__main__":
    main()
