"""
Drawing Utilities for Object Detection Visualization
"""

import colorsys
import cv2
import numpy as np


# ──────────────────────────────────────────────────────────────────
# Color Palette
# ──────────────────────────────────────────────────────────────────

def generate_color_palette(n: int) -> list[tuple[int, int, int]]:
    """
    Generate `n` visually distinct BGR colors using HSV color space.
    """
    colors = []
    for i in range(n):
        hue = i / n
        r, g, b = colorsys.hsv_to_rgb(hue, 0.85, 0.95)
        colors.append((int(b * 255), int(g * 255), int(r * 255)))  # BGR
    return colors


# ──────────────────────────────────────────────────────────────────
# Bounding Boxes & Labels
# ──────────────────────────────────────────────────────────────────

def draw_detections(frame: np.ndarray, detections: list[dict]) -> None:
    """
    Draw bounding boxes and labels for each detection on `frame` (in-place).
    Each detection dict: {label, conf, bbox: (x1,y1,x2,y2), color: (B,G,R)}
    """
    for det in detections:
        x1, y1, x2, y2 = det["bbox"]
        color           = det["color"]
        label           = det["label"]
        conf            = det["conf"]
        text            = f"{label}  {conf:.0%}"

        # ── Filled bounding box with transparency ──────────────
        overlay = frame.copy()
        cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)
        cv2.addWeighted(overlay, 0.08, frame, 0.92, 0, frame)

        # ── Bounding box border ────────────────────────────────
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        # ── Corner accents (makes it look premium) ─────────────
        _draw_corner_marks(frame, x1, y1, x2, y2, color, length=16, thickness=3)

        # ── Label background pill ──────────────────────────────
        font       = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.55
        thickness  = 1
        (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)

        pad   = 6
        lx1   = x1
        ly1   = max(y1 - th - pad * 2, 0)
        lx2   = x1 + tw + pad * 2
        ly2   = max(y1, th + pad * 2)

        cv2.rectangle(frame, (lx1, ly1), (lx2, ly2), color, -1)
        cv2.putText(
            frame, text,
            (lx1 + pad, ly2 - pad),
            font, font_scale, (255, 255, 255), thickness, cv2.LINE_AA,
        )

        # ── Center cross-hair ──────────────────────────────────
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        cv2.drawMarker(
            frame, (cx, cy), color,
            markerType=cv2.MARKER_CROSS,
            markerSize=12, thickness=1, line_type=cv2.LINE_AA,
        )


def _draw_corner_marks(frame, x1, y1, x2, y2, color, length=14, thickness=3):
    """Draw L-shaped corner accents at the four corners of a bounding box."""
    pts = [
        # TL
        [(x1, y1 + length), (x1, y1), (x1 + length, y1)],
        # TR
        [(x2 - length, y1), (x2, y1), (x2, y1 + length)],
        # BL
        [(x1, y2 - length), (x1, y2), (x1 + length, y2)],
        # BR
        [(x2 - length, y2), (x2, y2), (x2, y2 - length)],
    ]
    for trio in pts:
        cv2.polylines(frame, [np.array(trio)], False, color, thickness, cv2.LINE_AA)


# ──────────────────────────────────────────────────────────────────
# Stats HUD Panel (top-left)
# ──────────────────────────────────────────────────────────────────

def draw_stats_panel(
    frame: np.ndarray,
    fps: float,
    frame_num: int,
    num_objects: int,
    model_name: str,
    conf_thresh: float,
) -> None:
    """Overlay a dark semi-transparent stats panel in the top-left corner."""
    lines = [
        f"Model     : {model_name}",
        f"Conf Thr  : {conf_thresh:.0%}",
        f"FPS       : {fps:5.1f}",
        f"Frame #   : {frame_num}",
        f"Objects   : {num_objects}",
    ]

    font       = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.52
    thickness  = 1
    pad        = 10
    line_h     = 22

    panel_w = 260
    panel_h = pad * 2 + len(lines) * line_h + 4

    # Dark background
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (panel_w, panel_h), (15, 15, 15), -1)
    cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)

    # Accent top bar
    cv2.rectangle(frame, (0, 0), (panel_w, 3), (0, 200, 120), -1)

    for i, line in enumerate(lines):
        y = pad + i * line_h + line_h
        key_end = line.index(":") + 1
        # Draw key in grey
        cv2.putText(frame, line[:key_end], (pad, y),
                    font, font_scale, (150, 150, 150), thickness, cv2.LINE_AA)
        # Draw value in white
        cv2.putText(frame, line[key_end:], (pad + key_end * 7, y),
                    font, font_scale, (230, 230, 230), thickness, cv2.LINE_AA)


# ──────────────────────────────────────────────────────────────────
# Legend Panel (bottom-left)
# ──────────────────────────────────────────────────────────────────

def draw_legend(
    frame: np.ndarray,
    detections: list[dict],
    class_names: dict,
    colors: list[tuple],
    max_items: int = 10,
) -> None:
    """
    Draw a compact legend of currently detected classes in the bottom-left.
    """
    detected_classes = {}
    for det in detections:
        cid = det["cls_id"]
        detected_classes[cid] = detected_classes.get(cid, 0) + 1

    if not detected_classes:
        return

    items = sorted(detected_classes.items(), key=lambda x: -x[1])[:max_items]

    font       = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.48
    thickness  = 1
    pad        = 8
    line_h     = 20
    swatch_w   = 14

    panel_w = 200
    panel_h = pad * 2 + len(items) * line_h + 6
    h       = frame.shape[0]

    y_start = h - panel_h - 6
    x_start = 6

    overlay = frame.copy()
    cv2.rectangle(overlay, (x_start, y_start), (x_start + panel_w, y_start + panel_h),
                  (15, 15, 15), -1)
    cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)

    for i, (cid, count) in enumerate(items):
        y  = y_start + pad + i * line_h + line_h - 4
        cx = x_start + pad
        color = colors[cid % len(colors)]
        label = class_names.get(cid, f"cls_{cid}")

        cv2.rectangle(frame, (cx, y - swatch_w + 3), (cx + swatch_w, y + 3), color, -1)
        cv2.putText(frame, f"{label} x{count}",
                    (cx + swatch_w + 6, y),
                    font, font_scale, (220, 220, 220), thickness, cv2.LINE_AA)
