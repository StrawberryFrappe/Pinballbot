# Pinball Window Capture

Requirements:

- Python 3.8+
- Install packages:

```powershell
python -m pip install mss numpy psutil pywin32 pillow
```

Quick run (Windows):

```powershell
cd image_recog
python main.py --exe-path "H:\\p\\pinball.exe" --save-dir . --interval 0.05
```

Notes:
- The script finds top-level windows whose process executable matches the given path.
- It writes the most-recent frame to `latest_frame.png` in `--save-dir` and prints FPS.
- Stop with Ctrl+C.
