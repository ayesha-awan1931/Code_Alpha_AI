"""
CodeAlpha AI Internship — Task 4: Object Detection & Tracking
==============================================================
Pipeline
  • Input   : webcam (default) or any video file
  • Detect  : YOLOv8 (ultralytics) — state-of-the-art, easy API
  • Track   : built-in ByteTrack / BotSort tracker inside ultralytics
             (no separate SORT install needed)
  • Display : OpenCV window with bounding boxes, class labels, track IDs,
              confidence scores, FPS counter, and per-class counts.

Install dependencies:
    pip install ultralytics opencv-python

Usage:
    # Webcam (camera 0)
    python object_detection_tracking.py

    # Specific webcam index
    python object_detection_tracking.py --source 1

    # Video file
    python object_detection_tracking.py --source path/to/video.mp4

    # Different model size (n / s / m / l / x)
    python object_detection_tracking.py --model yolov8s.pt

    # Save output video
    python object_detection_tracking.py --save output.mp4

    # Use CPU only
    python object_detection_tracking.py --device cpu

Keyboard controls (when window is focused):
    Q / ESC  — quit
    P        — pause / resume
    S        — screenshot
"""

import argparse
import time
import os
import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

# ── ultralytics (YOLOv8) ──────────────────────────────────────────────────────
try:
    from ultralytics import YOLO
except ImportError:
    raise SystemExit(
        "ultralytics not installed.\nRun:  pip install ultralytics"
    )


# ─────────────────────────────────────────────────────────────────────────────
#  Colour palette — one colour per class ID (auto-generated, consistent)
# ─────────────────────────────────────────────────────────────────────────────
def _colour_for(class_id: int) -> tuple[int, int, int]:
    """Return a consistent BGR colour for a given class index."""
    rng = np.random.RandomState(class_id * 37 + 13)
    return tuple(int(c) for c in rng.randint(80, 255, size=3))


# ─────────────────────────────────────────────────────────────────────────────
#  Drawing helpers
# ─────────────────────────────────────────────────────────────────────────────
def draw_box(frame, x1, y1, x2, y2, label: str, colour: tuple,
             track_id: int | None = None, conf: float | None = None):
    """Draw a bounding box with a styled label on *frame* (in-place)."""
    cv2.rectangle(frame, (x1, y1), (x2, y2), colour, 2)

    parts = []
    if track_id is not None:
        parts.append(f"#{track_id}")
    parts.append(label)
    if conf is not None:
        parts.append(f"{conf:.0%}")
    text = " ".join(parts)

    (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
    # label background
    cv2.rectangle(frame,
                  (x1, y1 - th - baseline - 6),
                  (x1 + tw + 6, y1),
                  colour, -1)
    cv2.putText(frame, text,
                (x1 + 3, y1 - baseline - 2),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (0, 0, 0), 1, cv2.LINE_AA)


def draw_hud(frame, fps: float, paused: bool,
             counts: dict[str, int], frame_num: int):
    """Overlay FPS, frame count, pause state, and class counts."""
    h, w = frame.shape[:2]
    overlay = frame.copy()

    # semi-transparent top bar
    cv2.rectangle(overlay, (0, 0), (w, 44), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)

    status = "⏸ PAUSED" if paused else f"▶ {fps:.1f} FPS"
    cv2.putText(frame, status,
                (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                (80, 255, 80) if not paused else (80, 80, 255), 2, cv2.LINE_AA)
    cv2.putText(frame, f"Frame {frame_num}",
                (w - 160, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (180, 180, 180), 1, cv2.LINE_AA)

    # class count side panel
    if counts:
        y_off = 60
        for cls_name, cnt in sorted(counts.items(), key=lambda x: -x[1])[:10]:
            cv2.putText(frame, f"{cls_name}: {cnt}",
                        (10, y_off), cv2.FONT_HERSHEY_SIMPLEX, 0.52,
                        (230, 230, 80), 1, cv2.LINE_AA)
            y_off += 22


# ─────────────────────────────────────────────────────────────────────────────
#  Main detection + tracking loop
# ─────────────────────────────────────────────────────────────────────────────
def run(source, model_name: str, device: str,
        conf_thresh: float, iou_thresh: float,
        save_path: str | None, show: bool):

    print(f"\n🎯  CodeAlpha — Object Detection & Tracking")
    print(f"   Model  : {model_name}")
    print(f"   Source : {source}")
    print(f"   Device : {device}")
    print("=" * 50)

    # ── load model ────────────────────────────────────────────────────────────
    print("  Loading YOLOv8 …")
    model = YOLO(model_name)
    print(f"  Classes available: {len(model.names)}")

    # ── open video ────────────────────────────────────────────────────────────
    try:
        src = int(source)          # webcam index
    except ValueError:
        src = source               # file path

    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise SystemExit(f"❌  Cannot open source: {source}")

    fps_in  = cap.get(cv2.CAP_PROP_FPS) or 30
    width   = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height  = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"  Resolution : {width}×{height}  |  Source FPS : {fps_in:.1f}")

    # ── optional video writer ─────────────────────────────────────────────────
    writer = None
    if save_path:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(save_path, fourcc, fps_in, (width, height))
        print(f"  Saving to  : {save_path}")

    # ── colour cache ──────────────────────────────────────────────────────────
    colour_cache: dict[int, tuple] = {}

    # ── state ─────────────────────────────────────────────────────────────────
    frame_num = 0
    paused    = False
    fps_disp  = 0.0
    t_prev    = time.perf_counter()

    print("\n  Press Q / ESC to quit | P to pause | S for screenshot\n")

    while True:
        if not paused:
            ret, frame = cap.read()
            if not ret:
                print("  ✅  End of stream.")
                break
            frame_num += 1

            # ── YOLO tracking ─────────────────────────────────────────────────
            results = model.track(
                frame,
                persist=True,
                conf=conf_thresh,
                iou=iou_thresh,
                device=device,
                verbose=False,
                tracker="bytetrack.yaml",   # built-in ByteTrack
            )

            counts: dict[str, int] = {}

            if results and results[0].boxes is not None:
                boxes = results[0].boxes
                for box in boxes:
                    xyxy  = box.xyxy[0].cpu().numpy().astype(int)
                    cls_id = int(box.cls[0])
                    conf  = float(box.conf[0])
                    tid   = int(box.id[0]) if box.id is not None else None
                    label = model.names.get(cls_id, str(cls_id))

                    if cls_id not in colour_cache:
                        colour_cache[cls_id] = _colour_for(cls_id)
                    colour = colour_cache[cls_id]

                    x1, y1, x2, y2 = xyxy
                    draw_box(frame, x1, y1, x2, y2,
                             label, colour, tid, conf)
                    counts[label] = counts.get(label, 0) + 1

            # ── FPS ───────────────────────────────────────────────────────────
            t_now    = time.perf_counter()
            fps_disp = 1.0 / max(t_now - t_prev, 1e-6)
            t_prev   = t_now

            draw_hud(frame, fps_disp, paused, counts, frame_num)

            if writer:
                writer.write(frame)

        # ── display ───────────────────────────────────────────────────────────
        if show:
            cv2.imshow("CodeAlpha — Object Detection & Tracking", frame)

        # ── keyboard ─────────────────────────────────────────────────────────
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), ord("Q"), 27):      # Q or ESC
            print("  Quitting …")
            break
        elif key in (ord("p"), ord("P")):
            paused = not paused
            print("  Paused" if paused else "  Resumed")
        elif key in (ord("s"), ord("S")):
            ts   = datetime.now().strftime("%Y%m%d_%H%M%S")
            name = f"screenshot_{ts}.jpg"
            cv2.imwrite(name, frame)
            print(f"  📸 Screenshot saved: {name}")

    # ── cleanup ───────────────────────────────────────────────────────────────
    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()
    print("  Done.")


# ─────────────────────────────────────────────────────────────────────────────
#  CLI
# ─────────────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="CodeAlpha Task 4 — Real-time Object Detection & Tracking")
    parser.add_argument("--source", default="0",
                        help="Source: 0=webcam, or path to video file")
    parser.add_argument("--model",  default="yolov8n.pt",
                        help="YOLOv8 model (yolov8n/s/m/l/x.pt)")
    parser.add_argument("--device", default="cpu",
                        help="Device: 'cpu', '0', '0,1', 'mps'")
    parser.add_argument("--conf",   type=float, default=0.40,
                        help="Confidence threshold (default 0.40)")
    parser.add_argument("--iou",    type=float, default=0.45,
                        help="NMS IoU threshold (default 0.45)")
    parser.add_argument("--save",   default=None,
                        help="Output video path (e.g. output.mp4)")
    parser.add_argument("--no_show", action="store_true",
                        help="Suppress display window (headless mode)")
    args = parser.parse_args()

    run(
        source      = args.source,
        model_name  = args.model,
        device      = args.device,
        conf_thresh = args.conf,
        iou_thresh  = args.iou,
        save_path   = args.save,
        show        = not args.no_show,
    )


if __name__ == "__main__":
    main()
