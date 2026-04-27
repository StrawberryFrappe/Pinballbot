"""Platform-agnostic screen-capture utilities.

Supports Windows (via Win32/pygetwindow) and Linux (via X11/pygetwindow).
Uses mss for fast cross-platform frame grabbing.
"""

import os
import pygetwindow as gw
from typing import List, Tuple, Optional

# Fallback for Windows-specific metrics if needed
if os.name == 'nt':
    import win32gui
    import win32process
    import psutil


def find_windows_by_title(title_query: str) -> List[gw.Window]:
    """Find all windows whose title contains the query string (case-insensitive)."""
    matches = []
    all_windows = gw.getAllWindows()
    for w in all_windows:
        if title_query.lower() in w.title.lower():
            matches.append(w)
    return matches


def find_windows_by_exe(exe_path: str) -> List[int]:
    """Windows-only: Find windows by executable path. 
    Returns HWNDs for backward compatibility.
    """
    if os.name != 'nt':
        return []
        
    exe_path = os.path.normcase(os.path.abspath(exe_path))
    matches = []

    def _enum(hwnd, _):
        if not win32gui.IsWindowVisible(hwnd):
            return
        try:
            import win32process
            import psutil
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


def grab_window_rect(window_obj) -> Tuple[int, int, int, int]:
    """Get screen coordinates of a window (left, top, width, height).
    
    Supports both pygetwindow objects and Windows HWNDs.
    """
    # If it's an HWND (Windows int)
    if isinstance(window_obj, int) and os.name == 'nt':
        try:
            import win32gui
            client_rect = win32gui.GetClientRect(window_obj)
            pt = win32gui.ClientToScreen(window_obj, (0, 0))
            return pt[0], pt[1], client_rect[2], client_rect[3]
        except Exception:
            return 0, 0, 0, 0
            
    # If it's a pygetwindow Window object
    try:
        return window_obj.left, window_obj.top, window_obj.width, window_obj.height
    except Exception:
        return 0, 0, 0, 0


def choose_window(windows: List):
    """Pick the first window from a list of matches."""
    if not windows:
        return None
    if len(windows) == 1:
        return windows[0]
        
    print(f"[ScreenCapture] Found {len(windows)} matching windows:")
    for i, w in enumerate(windows, 1):
        title = w.title if hasattr(w, 'title') else "Unknown"
        print(f"  {i}: {title}")
        
    return windows[0]
