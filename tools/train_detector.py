"""Train a YOLOv8-nano ball detector and export to ONNX.

Usage:
    python tools/train_detector.py --epochs 100
    python tools/train_detector.py --epochs 200 --imgsz 416

Output:
    models/ball_detector.onnx   (for NNBallTracker inference)
    runs/detect/ball_*/         (YOLOv8 training artifacts)
"""

import argparse
import os
import shutil
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

_PROJECT_ROOT = os.path.join(os.path.dirname(__file__), "..")
_DATASET_YAML = os.path.join(_PROJECT_ROOT, "data", "ball_dataset", "dataset.yaml")
_MODELS_DIR = os.path.join(_PROJECT_ROOT, "models")


def main():
    parser = argparse.ArgumentParser(description="Train YOLOv8 ball detector")
    parser.add_argument("--epochs", type=int, default=100,
                        help="Number of training epochs")
    parser.add_argument("--imgsz", type=int, default=640,
                        help="Input image size for training")
    parser.add_argument("--batch", type=int, default=16,
                        help="Batch size")
    parser.add_argument("--base-model", default="yolov8n.pt",
                        help="Base YOLO model to fine-tune")
    parser.add_argument("--device", default=None,
                        help="Device: 'cuda', 'cpu', or None for auto")
    args = parser.parse_args()

    # Verify dataset exists
    img_dir = os.path.join(_PROJECT_ROOT, "data", "ball_dataset", "images", "train")
    n_images = len([f for f in os.listdir(img_dir) if f.endswith(".png")]) if os.path.isdir(img_dir) else 0
    if n_images == 0:
        print("No training images found!")
        print(f"Run: python tools/collect_data.py --count 200")
        return

    print(f"Found {n_images} training images")
    print(f"Training YOLOv8-nano for {args.epochs} epochs @ {args.imgsz}px")

    from ultralytics import YOLO

    # Load base model
    model = YOLO(args.base_model)

    # Train
    train_kwargs = dict(
        data=os.path.abspath(_DATASET_YAML),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        name="ball_detector",
        project=os.path.join(_PROJECT_ROOT, "runs", "detect"),
        exist_ok=True,
        verbose=True,
        patience=20,       # early stopping
        save=True,
        plots=True,
        workers=0,           # avoid multiprocess issues on Windows
        pin_memory=False,    # fix CUDA "resource already mapped" on low-VRAM GPUs
    )
    if args.device:
        train_kwargs["device"] = args.device

    try:
        results = model.train(**train_kwargs)
    except RuntimeError as e:
        print(f"\nWARNING: Training interrupted: {e}")
        print("Attempting to recover saved weights...")

    # Export best weights to ONNX
    os.makedirs(_MODELS_DIR, exist_ok=True)

    best_pt = os.path.join(
        _PROJECT_ROOT, "runs", "detect", "ball_detector", "weights", "best.pt")
    if not os.path.exists(best_pt):
        print(f"WARNING: best.pt not found at {best_pt}")
        print("Attempting to use last.pt instead...")
        best_pt = os.path.join(
            _PROJECT_ROOT, "runs", "detect", "ball_detector", "weights", "last.pt")

    if os.path.exists(best_pt):
        print(f"\nExporting {best_pt} to ONNX...")
        best_model = YOLO(best_pt)
        onnx_path = best_model.export(format="onnx", imgsz=args.imgsz)

        # Copy ONNX to models/
        dest = os.path.join(_MODELS_DIR, "ball_detector.onnx")
        shutil.copy2(onnx_path, dest)
        print(f"\n✓ ONNX model saved to {dest}")
        print(f"  Size: {os.path.getsize(dest) / 1024 / 1024:.1f} MB")
    else:
        print("ERROR: Could not find trained weights!")

    print("\nDone! Next step: python main.py --tracker nn --mode watch")


if __name__ == "__main__":
    main()
