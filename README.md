# 🎯 Object Detection & Localization from Video

A clean, real-time object detection and localization program using **YOLOv8** and **OpenCV**.

## Features
- 📹 Works with **webcam** or any **video file**
- 🟦 Draws bounding boxes with corner accents, class labels, and confidence scores
- 📊 Live HUD: FPS, frame counter, detection count
- 🗂️ Class legend showing currently detected objects
- 💾 Optional output video saving
- 🔍 Filter by specific object classes

## Setup

```bash
pip install -r requirements.txt
```

## Usage

| Command | Description |
|---------|-------------|
| `python detector.py` | Webcam (default) |
| `python detector.py --source video.mp4` | Process a video file |
| `python detector.py --source 0` | Webcam index 0 explicitly |
| `python detector.py --source video.mp4 --save` | Save annotated output |
| `python detector.py --conf 0.6` | Set confidence threshold |
| `python detector.py --model yolov8m.pt` | Use a larger model |
| `python detector.py --classes 0 2 15` | Detect only person, car, cat |

## Hotkeys

| Key | Action |
|-----|--------|
| `Q` / `ESC` | Quit |
| `P` | Pause / Resume |

## Models

YOLOv8 models download automatically on first run:

| Model | Size | Speed | Accuracy |
|-------|------|-------|----------|
| `yolov8n.pt` | ~6 MB | ⚡ Fastest | Good |
| `yolov8s.pt` | ~22 MB | Fast | Better |
| `yolov8m.pt` | ~50 MB | Medium | Great |
| `yolov8l.pt` | ~84 MB | Slow | Excellent |
| `yolov8x.pt` | ~131 MB | Slowest | Best |

## COCO Classes (80 objects)

Detects: person, bicycle, car, motorcycle, airplane, bus, train, truck, boat,
traffic light, stop sign, cat, dog, horse, elephant, bear, zebra, and 60+ more!
