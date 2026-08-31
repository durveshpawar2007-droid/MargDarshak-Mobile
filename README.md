# 👁️ NetraVoice (नेत्रVoice)
> **Offline Edge-AI Spatial Navigation & Audio Radar Engine for the Visually Impaired**

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-1.16+-orange.svg)](https://onnxruntime.ai/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Tests: Pytest](https://img.shields.io/badge/tests-17%20passed-brightgreen.svg)](tests/)

---

## 📌 Overview

**NetraVoice** is a real-time, low-latency, fully offline Edge-AI spatial awareness and navigation engine designed to empower visually impaired individuals. Operating completely on-device without requiring internet connectivity or cloud infrastructure, NetraVoice converts live camera feeds into spatial stereo radar audio and urgent regional voice alerts.

By combining lightweight **YOLOv8n ONNX** object detection with geometric spatial corridor mapping and equal-power stereo sound synthesis, NetraVoice enables intuitive obstacle detection, corridor steering, and emergency collision avoidance.

---

## ⚡ Core Features

- 🛰️ **100% Offline Edge Intelligence**: High-speed ONNX Runtime CPU inference with zero cloud dependency and strict privacy preservation.
- 🎧 **Equal-Power Stereo Audio Radar**: 
  - Obstacles are dynamically localized in 3D audio space.
  - Obstacles on the left pan to the left ear; obstacles on the right pan to the right ear.
  - Pulse frequency and beep intervals dynamically increase as obstacles approach.
- 📐 **Tri-Zone Corridor Steering & Spatial Mapping**:
  - Segmented Field of View (FOV): **Left Zone**, **Center Path**, and **Right Zone**.
  - Distinguishes **Overhead Hazards** (e.g., branches, signs at 880 Hz) from **Ground Hazards** (e.g., curbs, tripping hazards at 440 Hz).
- 🚨 **Instant Regional Emergency Halts**:
  - Automatically triggers priority voice interventions when collision is imminent in the direct walking path (< 1.0m).
  - Native multi-language alerts:
    - **Marathi (मराठी)**: *"थांबा!"*
    - **Hindi (हिन्दी)**: *"रुको!"*
    - **English**: *"Stop!"*
- 🖥️ **Live Spatial HUD (Heads-Up Display)**: Real-time visual overlay displaying detected bounding boxes, safety zones, distance estimations, latency (ms), and FPS.

---

## 🏗️ System Architecture

```mermaid
graph LR
    A[Camera Feed / Webcam] --> B[Frame Preprocessing 640x640]
    B --> C[YOLOv8n ONNX Engine]
    C --> D[NMS Postprocessing & Bounding Boxes]
    D --> E[SpatialMapper]
    E -->|Azimuth / Distance / Pitch| F[AudioCoordinator]
    E -->|Center Hazard < 1.0m| G[Emergency TTS Halt]
    F --> H[Stereo Headphones / Earbuds]
    G --> H
    D --> I[Real-time HUD Visualizer]
```

### Module Breakdown

| Module | Description |
|---|---|
| [`main.py`](file:///main.py) | Application entrypoint, CLI arguments, ONNX inference loop, and HUD visualizer. |
| [`engine/spatial_mapper.py`](file:///engine/spatial_mapper.py) | Coordinate normalization, corridor segmentation, ground/overhead altitude classification, and distance calculation. |
| [`audio/sound_engine.py`](file:///audio/sound_engine.py) | Non-blocking thread-safe stereo sine synthesizer (`sounddevice`) and regional TTS audio coordinator (`pyttsx3`). |
| [`models/`](file:///models/) | Directory for quantized and float32 ONNX model weights (`yolov8n.onnx`). |
| [`tests/`](file:///tests/) | Full Pytest automated test suite validating environment, pipeline, spatial mapping, and audio synthesis. |

---

## 🚀 Getting Started

### 1. Prerequisites

- Python 3.10 or higher
- Stereo headphones or earphones (recommended for spatial audio localization)
- USB Webcam, laptop camera, or mobile phone camera (via DroidCam/IP WebCam)

### 2. Installation

Clone the repository and install dependencies:

```bash
git clone https://github.com/durveshpawar2007-droid/NetraVoice.git
cd NetraVoice
python -m venv .venv

# On Windows:
.\.venv\Scripts\activate

# On Linux/macOS:
source .venv/bin/activate

pip install -r requirements.txt
```

### 3. Model Setup

Ensure `yolov8n.onnx` is placed in the `models/` directory:

```bash
# If exporting from Ultralytics:
yolo export model=yolov8n.pt format=onnx
# Place the resulting yolov8n.onnx inside models/
```

### 4. Running NetraVoice

Run with default webcam (ID 0) and Marathi voice alerts:
```bash
python main.py --camera 0 --lang mr
```

Run with Hindi or English voice alerts:
```bash
python main.py --camera 0 --lang hi
python main.py --camera 0 --lang en
```

Run in Mock / Synthetic test mode (without physical camera):
```bash
python main.py --mock
```

#### CLI Options
```text
options:
  -h, --help            Show this help message and exit
  --model MODEL         Path to YOLOv8n ONNX model (default: models/yolov8n.onnx)
  --camera CAMERA       Camera index or video file/stream URL (default: 0)
  --conf CONF           Confidence threshold for detections (default: 0.20)
  --nms NMS             NMS IoU threshold (default: 0.45)
  --lang {mr,hi,en}     Emergency halt language: mr (Marathi), hi (Hindi), en (English)
  --phone-cam           Enable optimizations for phone camera orientations
  --mock                Run on synthetic frames for testing without camera
```

---

## 🧪 Testing

Run the automated test suite with `pytest`:

```bash
pytest -v
```

Test coverage includes:
- ONNX model loading and tensor I/O shape verification
- Real-time equal-power stereo audio panning mathematical properties
- Spatial mapping corridor classification, distance estimation, and emergency stop triggers
- Full mock-frame pipeline dry-run

---

## 📄 License

This project is licensed under the [MIT License](LICENSE).
