"""
Object Detection & Localization from Video
==========================================
Uses YOLOv8 (ultralytics) + OpenCV to detect and localize objects in real-time.

Usage:
    python detector.py                        # Use webcam (default)
    python detector.py --source video.mp4    # Use a video file
    python detector.py --source 0            # Explicitly use webcam index 0
    python detector.py --source video.mp4 --save  # Save output video
    python detector.py --model yolov8m.pt   # Use a larger/different model
"""

import argparse
import time
import cv2
from ultralytics import YOLO
from utils import (
    draw_detections,
    draw_stats_panel,
    draw_legend,
    generate_color_palette,
)


# ──────────────────────────────────────────────
# CLI Arguments
# ──────────────────────────────────────────────
def parse_args():
    parser = argparse.ArgumentParser(
        description="YOLOv8 Object Detection & Localization from Video"
    )
    parser.add_argument(
        "--source",
        default="0",
        help="Video source: webcam index (0) or path to a video file",
    )
    parser.add_argument(
        "--model",
        default="yolov8n.pt",
        help="YOLO model weights file (e.g. yolov8n.pt, yolov8m.pt)",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.45,
        help="Minimum confidence threshold (0.0 – 1.0)",
    )
    parser.add_argument(
        "--save",
        action="store_true",
        help="Save the annotated output as a video file",
    )
    parser.add_argument(
        "--output",
        default="output.mp4",
        help="Output video filename (used with --save)",
    )
    parser.add_argument(
        "--classes",
        nargs="+",
        type=int,
        default=None,
        help="Filter specific COCO class IDs (e.g. --classes 0 2 15 for person, car, cat)",
    )
    return parser.parse_args()


# ──────────────────────────────────────────────
# Main Detection Loop
# ──────────────────────────────────────────────
def main():
    args = parse_args()

    # ── Load model ──────────────────────────────
    print(f"\n[INFO] Loading model: {args.model}")
    model = YOLO(args.model)
    class_names = model.names  # Dict {id: class_name}
    colors = generate_color_palette(len(class_names))
    print(f"[INFO] Model loaded. Detected {len(class_names)} classes.")

    # ── Open video source ────────────────────────
    source = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        print(f"[ERROR] Cannot open source: {args.source}")
        return

    fps_in  = cap.get(cv2.CAP_PROP_FPS) or 30
    w       = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h       = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"[INFO] Source resolution: {w}x{h} @ {fps_in:.1f} FPS")

    # ── Output video writer ──────────────────────
    writer = None
    if args.save:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(args.output, fourcc, fps_in, (w, h))
        print(f"[INFO] Saving output to: {args.output}")

    # ── FPS tracking ─────────────────────────────
    prev_time   = time.time()
    frame_count = 0
    fps_display = 0.0

    print("\n[INFO] Starting detection. Press 'Q' to quit, 'P' to pause.\n")

    paused = False

    while True:
        if not paused:
            ret, frame = cap.read()
            if not ret:
                print("[INFO] End of video stream.")
                break

            frame_count += 1

            # ── Run inference ──────────────────────
            results = model(
                frame,
                conf=args.conf,
                classes=args.classes,
                verbose=False,
            )[0]  # single-frame result

            # ── Parse detections ───────────────────
            detections = []
            for box in results.boxes:
                cls_id  = int(box.cls[0])
                conf    = float(box.conf[0])
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                label   = class_names.get(cls_id, f"cls_{cls_id}")
                color   = colors[cls_id % len(colors)]
                detections.append({
                    "cls_id": cls_id,
                    "label":  label,
                    "conf":   conf,
                    "bbox":   (x1, y1, x2, y2),
                    "color":  color,
                })

            # ── FPS calculation ────────────────────
            now      = time.time()
            elapsed  = now - prev_time
            prev_time = now
            fps_display = 1.0 / elapsed if elapsed > 0 else fps_display

            # ── Draw everything ────────────────────
            annotated = frame.copy()
            draw_detections(annotated, detections)
            draw_stats_panel(
                annotated,
                fps=fps_display,
                frame_num=frame_count,
                num_objects=len(detections),
                model_name=args.model,
                conf_thresh=args.conf,
            )
            draw_legend(annotated, detections, class_names, colors)

            if writer:
                writer.write(annotated)

        # ── Display ────────────────────────────────
        cv2.imshow("Object Detection & Localization", annotated if not paused else annotated)
        key = cv2.waitKey(1) & 0xFF

        if key == ord("q") or key == 27:   # Q or ESC → quit
            break
        elif key == ord("p"):              # P → toggle pause
            paused = not paused
            print(f"[INFO] {'Paused' if paused else 'Resumed'}")

    # ── Cleanup ────────────────────────────────────
    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()
    print(f"\n[INFO] Done. Total frames processed: {frame_count}")


if __name__ == "__main__":
    main()
