"""Capture digit templates from the running Space Cadet pinball game.

Captures the UI region, isolates the score box, segments individual digits,
and lets you label them. Templates are saved to data/digit_templates/.

Usage:
    python tools/capture_digits.py
    - Press SPACE to capture current score digits
    - Type the score you see (e.g. "273250") and press ENTER
    - Templates for each digit are saved/overwritten
    - Press Q to quit
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import cv2
import numpy as np
from PIL import Image
from mss import mss

from image_recog import screen_capture, image_processing

TEMPLATE_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "digit_templates")
TEMPLATE_H = 24  # Normalized template height
TEMPLATE_W = 16  # Normalized template width


def get_score_region(ui_region: np.ndarray) -> np.ndarray | None:
    """Extract just the score digit area from the UI region.
    
    Uses proportional coordinates based on the fixed Space Cadet UI layout.
    The score display sits in a bordered box in the upper portion of the
    UI region (after the 25% top crop applied by isolate_ui_and_game).
    """
    h, w = ui_region.shape[:2]
    
    # Score box proportions (measured from captured UI region):
    # - Top:   ~28% of UI height (below BALL text area)
    # - Bottom: ~40% of UI height
    # - Left (skip player number): ~20% of UI width
    # - Right:  ~95% of UI width
    y1 = int(h * 0.28)
    y2 = int(h * 0.40)
    x1 = int(w * 0.20)
    x2 = int(w * 0.95)
    
    # Safety check
    if y2 <= y1 or x2 <= x1:
        return None
    
    roi = ui_region[y1:y2, x1:x2]
    
    # Add inner padding to skip the score box border (grey frame)
    rh, rw = roi.shape[:2]
    pad_y = max(2, int(rh * 0.15))
    pad_x_left = max(2, int(rw * 0.03))
    pad_x_right = max(2, int(rw * 0.08))  # More padding on right (border thicker)
    return roi[pad_y:rh-pad_y, pad_x_left:rw-pad_x_right]


def segment_digits(score_roi: np.ndarray, min_digit_w=4):
    """Segment individual digits using vertical projection profiling.
    
    Sums bright pixels per column and splits at gaps (columns with no
    bright pixels). Works much better than contour detection for the
    LED dot-matrix font where characters touch.
    
    Returns list of (x, y, w, h) bounding boxes sorted left-to-right.
    """
    gray = score_roi if len(score_roi.shape) == 2 else cv2.cvtColor(score_roi, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, 120, 255, cv2.THRESH_BINARY)
    
    # Dilate to connect the dot-matrix pixels within each digit.
    # The LED font uses tiny dots with 1px gaps — dilation fills those gaps
    # while preserving the wider gaps between separate digits.
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    binary = cv2.dilate(binary, kernel, iterations=1)
    
    h, w = binary.shape[:2]
    
    # Vertical projection: sum bright pixels in each column
    col_sums = np.sum(binary, axis=0) / 255  # count of bright pixels per column
    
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
    # We use a loop to allow a blob to be split multiple times (e.g. 3 digits merged)
    final_boxes = []
    
    # Use a list as a queue
    queue = list(initial_boxes)
    
    while queue:
        x, width = queue.pop(0)
        
        # A standard digit is roughly 10-14px wide.
        # If a blob is significantly wider (e.g. > 18px), it might be 
        # two (or more) digits touching.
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
                # We use argmin which returns the first occurrence
                min_idx_rel = np.argmin(middle_region)
                min_idx = min_idx_rel + padding
                
                # If the connection is thin (e.g. <= 6 pixels vertically), separate them.
                if min_val <= 6:
                    split_x = x + min_idx
                    w1 = min_idx
                    w2 = width - min_idx
                    
                    if w1 >= min_digit_w and w2 >= min_digit_w:
                        # print(f"Splitting merged digit at x={split_x} (val={min_val})")
                        # Add split parts back to the FRONT of the queue to re-check them
                        # We add right part first, then left part, so left pops first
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


def extract_digit_image(score_roi: np.ndarray, box: tuple) -> np.ndarray:
    """Extract and normalize a digit image from a bounding box."""
    x, y, w, h = box
    gray = score_roi if len(score_roi.shape) == 2 else cv2.cvtColor(score_roi, cv2.COLOR_BGR2GRAY)
    digit = gray[y:y+h, x:x+w]
    _, digit_bin = cv2.threshold(digit, 120, 255, cv2.THRESH_BINARY)
    # Resize to standard template size
    resized = cv2.resize(digit_bin, (TEMPLATE_W, TEMPLATE_H), interpolation=cv2.INTER_AREA)
    return resized


def main():
    exe_path = r"H:\\p\\pinball.exe"
    windows = screen_capture.find_windows_by_exe(exe_path)
    if not windows:
        print("No pinball window found! Start the game first.")
        return
    hwnd = screen_capture.choose_window(windows)

    os.makedirs(TEMPLATE_DIR, exist_ok=True)
    
    print("\n=== DIGIT TEMPLATE CAPTURE ===")
    print("1. Play the game until you see a score")
    print("2. Press SPACE in the OpenCV window to capture")
    print("3. Type the score you see in the terminal and press ENTER")
    print("4. Press Q to quit\n")
    
    cv2.namedWindow("UI Region", cv2.WINDOW_NORMAL)
    cv2.namedWindow("Score Region", cv2.WINDOW_NORMAL)
    
    captured_digits = {str(i): None for i in range(10)}
    
    with mss() as sct:
        while True:
            left, top, width, height = screen_capture.grab_window_rect(hwnd)
            if width <= 0 or height <= 0:
                continue
            
            monitor = {"left": left, "top": top, "width": width, "height": height}
            sct_img = sct.grab(monitor)
            img = Image.frombytes("RGB", sct_img.size, sct_img.rgb)
            bgr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
            
            _, ui_region, _ = image_processing.isolate_ui_and_game(bgr)
            
            # Get score region using fixed proportions
            score_roi = get_score_region(ui_region)
            
            display = ui_region.copy()
            score_display = None
            
            if score_roi is not None:
                # Draw the score region on UI overview
                h, w = ui_region.shape[:2]
                y1, y2 = int(h * 0.28), int(h * 0.40)
                x1, x2 = int(w * 0.20), int(w * 0.95)
                cv2.rectangle(display, (x1, y1), (x2, y2), (0, 255, 0), 2)
                
                digit_boxes = segment_digits(score_roi)
                
                # Draw digit boxes on zoomed view
                score_display = score_roi.copy()
                if len(score_display.shape) == 2:
                    score_display = cv2.cvtColor(score_display, cv2.COLOR_GRAY2BGR)
                for i, (dx, dy, dw, dh) in enumerate(digit_boxes):
                    cv2.rectangle(score_display, (dx, dy), (dx+dw, dy+dh), (0, 255, 0), 1)
                    cv2.putText(score_display, str(i), (dx, dy-2),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.3, (0, 255, 0), 1)
            
            cv2.imshow("UI Region", display)
            if score_display is not None:
                cv2.imshow("Score Region", cv2.resize(score_display, None, fx=4, fy=4,
                                                      interpolation=cv2.INTER_NEAREST))
            
            key = cv2.waitKey(30) & 0xFF
            
            if key == ord('q'):
                break
            elif key == ord(' ') and score_roi is not None:
                digit_boxes = segment_digits(score_roi)
                
                print(f"\nFound {len(digit_boxes)} digits in score region")
                score_str = input("Type the score you see: ").strip()
                
                if len(digit_boxes) != len(score_str):
                    print(f"Mismatch: found {len(digit_boxes)} segments but you typed {len(score_str)} chars")
                    print("Try again — make sure you type only the score digits")
                    continue
                
                for digit_char, box in zip(score_str, digit_boxes):
                    if digit_char.isdigit():
                        digit_img = extract_digit_image(score_roi, box)
                        path = os.path.join(TEMPLATE_DIR, f"{digit_char}.png")
                        cv2.imwrite(path, digit_img)
                        captured_digits[digit_char] = digit_img
                        print(f"  Saved template for '{digit_char}' → {path}")
                
                # Show which digits we have
                have = [d for d, img in captured_digits.items() if img is not None]
                missing = [d for d, img in captured_digits.items() if img is None]
                print(f"  Have: {', '.join(have)}")
                if missing:
                    print(f"  Missing: {', '.join(missing)}")
                else:
                    print("  ✓ All digits captured!")
    
    cv2.destroyAllWindows()
    print("\nDone. Templates saved to", TEMPLATE_DIR)


if __name__ == "__main__":
    main()
