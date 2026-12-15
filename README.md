# 🧭 MargDarshak AI (मार्गदर्शक)

> **"Guiding stride, not halting steps"** — Offline Edge-AI Spatial Navigation & Psychoacoustic Audio Co-Pilot for the Visually Impaired

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![YOLOv8n](https://img.shields.io/badge/YOLOv8n-Edge%20Vision-green)
![License](https://img.shields.io/badge/License-MIT-brightgreen)
![Status](https://img.shields.io/badge/Stage-Algorithm%20PoC%20%28iQOO%20Builders%20Cup%29-orange)

> **iQOO Builders Cup Note:** This repository contains the validated Python/OpenCV algorithm Proof-of-Concept (monocular metric corridor mapping + `<5ms` stereo psychoacoustic synthesis) ahead of our native Android APK port (`CameraX` + `INT8 ONNX/TFLite NPU` + Android Spatial Audio).

---

## 📌 Overview

**MargDarshak AI** is a real-time, low-latency, fully offline Edge-AI spatial awareness co-pilot designed to empower visually impaired pedestrians. Operating completely on-device without requiring internet connectivity or cloud infrastructure, MargDarshak converts live monocular camera feeds into real-world metric corridor estimates (`X, Z` in meters) and quiet-by-default directional stereo audio cues.

By combining lightweight **YOLOv8n** object detection with geometric spatial corridor mapping and equal-power ITD/IAD stereo sound synthesis, MargDarshak preserves natural environmental hearing when the path is clear and delivers instinctive directional nudges or emergency collision alerts only when needed.

---

## ⚡ Core Architecture & Features

* **100% Offline Edge Intelligence:** On-device inference with zero cloud latency and strict visual privacy preservation.
* **Metric 3-Zone Spatial Corridor Engine (`engine/spatial_mapper.py`):**
  * Translates 2D bounding boxes into real-world lateral offset (`X`) and depth (`Z`) using optical ground-plane projection blended with apparent bounding-box occupancy.
  * Evaluates **Left**, **Center**, and **Right** walking clearance in real time with temporal hysteresis to prevent audio flickering.
* **Quiet-by-Default Psychoacoustic Audio Engine (`audio/sound_engine.py`):**
  * **Path Clear (`0dB` Silence):** Complete silence on unobstructed paths so users retain full awareness of ambient street sounds (traffic, footsteps, voices).
  * **Directional Guidance (`STEER_LEFT` / `STEER_RIGHT`):** Synthesizes Interaural Time Difference (ITD) and Interaural Amplitude Difference (IAD) stereo chimes panning toward the open corridor.
  * **Emergency Brake (`STOP`):** Immediate, high-priority dual-frequency warning pulse when an obstacle enters the critical `< 0.85m` collision zone.

---

## 🚀 Quickstart (Algorithm PoC)

```bash
# 1. Clone the repository
git clone [https://github.com/durveshpawar2007-droid/MargDarshak-Mobile.git](https://github.com/durveshpawar2007-droid/MargDarshak-Mobile.git)
cd MargDarshak-Mobile

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run real-time spatial radar
python main.py
