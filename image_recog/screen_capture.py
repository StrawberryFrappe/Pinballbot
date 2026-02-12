"""Screen-capture utilities for pinball window.

Used by main.py to find and read the target game window.
"""

import os

import psutil
import win32gui
import win32process


def find_windows_by_exe(exe_path):
    """Return list of visible HWNDs belonging to the given executable."""
    exe_path = os.path.normcase(os.path.abspath(exe_path))
    matches = []

    def _enum(hwnd, _):
        if not win32gui.IsWindowVisible(hwnd):
            return
        try:
            _, pid = win32process.GetWindowThreadProcessId(hwnd)
            proc = psutil.Process(pid)
            proc_exe = os.path.normcase(proc.exe())
            if (proc_exe == exe_path
                    or proc_exe.startswith(exe_path + os.sep)
                    or os.path.dirname(proc_exe) == exe_path):
                matches.append(hwnd)
        except Exception:
            return

    win32gui.EnumWindows(_enum, None)
    return matches


def grab_window_rect(hwnd):
    """Get the screen coordinates of the client area (content only)."""
    try:
        client_rect = win32gui.GetClientRect(hwnd)  # (0, 0, width, height)
        pt = win32gui.ClientToScreen(hwnd, (0, 0))
        return pt[0], pt[1], client_rect[2], client_rect[3]
    except Exception:
        return 0, 0, 0, 0


def choose_window(windows):
    """Pick the first visible window, printing a list if more than one."""
    if not windows:
        return None
    if len(windows) == 1:
        return windows[0]
    for i, hwnd in enumerate(windows, 1):
        title = win32gui.GetWindowText(hwnd)
        print(f"  {i}: hwnd={hwnd} title='{title}'")
    return windows[0]
