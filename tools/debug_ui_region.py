"""Quick diagnostic: captures a single frame and saves the UI region for inspection."""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import cv2
import numpy as np
from PIL import Image
from mss import mss

from image_recog import screen_capture, image_processing


def main():
    exe_path = r"H:\\p\\pinball.exe"
    windows = screen_capture.find_windows_by_exe(exe_path)
    if not windows:
        print("No pinball window found!")
        return
    hwnd = screen_capture.choose_window(windows)

    with mss() as sct:
        left, top, width, height = screen_capture.grab_window_rect(hwnd)
        monitor = {"left": left, "top": top, "width": width, "height": height}
        sct_img = sct.grab(monitor)
        img = Image.frombytes("RGB", sct_img.size, sct_img.rgb)
        bgr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)

    game_region, ui_region, div_x = image_processing.isolate_ui_and_game(bgr)

    out_dir = os.path.join(os.path.dirname(__file__), "..", "data", "debug_ui")
    os.makedirs(out_dir, exist_ok=True)

    cv2.imwrite(os.path.join(out_dir, "full_capture.png"), bgr)
    cv2.imwrite(os.path.join(out_dir, "ui_region.png"), ui_region)
    cv2.imwrite(os.path.join(out_dir, "game_region.png"), game_region)

    # Also save preprocessed versions
    gray = cv2.cvtColor(ui_region, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, 140, 255, cv2.THRESH_BINARY)
    cv2.imwrite(os.path.join(out_dir, "ui_gray.png"), gray)
    cv2.imwrite(os.path.join(out_dir, "ui_binary.png"), binary)

    # Try different thresholds
    for thresh_val in [100, 120, 140, 160, 180, 200]:
        _, t = cv2.threshold(gray, thresh_val, 255, cv2.THRESH_BINARY)
        cv2.imwrite(os.path.join(out_dir, f"ui_thresh_{thresh_val}.png"), t)

    print(f"Full capture: {bgr.shape}")
    print(f"UI region: {ui_region.shape}")
    print(f"Game region: {game_region.shape}")
    print(f"Divider X: {div_x}")
    print(f"\nSaved to {out_dir}")


if __name__ == "__main__":
    main()
