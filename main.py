import os
import sys
import time
import argparse
from typing import Tuple, List, Dict, Any
import numpy as np
import cv2
import onnxruntime as ort

from audio.sound_engine import AudioCoordinator
from engine.spatial_mapper import SpatialMapper

# COCO 80 Class Names
COCO_CLASSES = [
    'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat', 'traffic light',
    'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird', 'cat', 'dog', 'horse', 'sheep', 'cow',
    'elephant', 'bear', 'zebra', 'giraffe', 'backpack', 'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee',
    'skis', 'snowboard', 'sports ball', 'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard',
    'tennis racket', 'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple',
    'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair', 'couch',
    'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop', 'mouse', 'remote', 'keyboard', 'cell phone',
    'microwave', 'oven', 'toaster', 'sink', 'refrigerator', 'book', 'clock', 'vase', 'scissors', 'teddy bear',
    'hair drier', 'toothbrush'
]


class NetraVoiceEngine:
    def __init__(
        self,
        model_path: str = "models/yolov8n.onnx",
        conf_thresh: float = 0.20,
        nms_thresh: float = 0.45,
        lang: str = "mr",
        is_phone_cam: bool = False
    ):
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"ONNX model file not found: {model_path}")
        
        self.session = ort.InferenceSession(model_path, providers=['CPUExecutionProvider'])
        self.input_name = self.session.get_inputs()[0].name
        self.conf_thresh = conf_thresh
        self.nms_thresh = nms_thresh
        self.lang = lang
        self.is_phone_cam = is_phone_cam
        
        self.spatial_mapper = SpatialMapper()
        self.audio_coordinator = AudioCoordinator()

    def preprocess(self, frame: np.ndarray) -> Tuple[np.ndarray, float, float]:
        """Preprocesses image frame for YOLOv8n ONNX input (640x640 float32 normalized)."""
        h, w = frame.shape[:2]
        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img_resized = cv2.resize(img_rgb, (640, 640))
        img_float = img_resized.astype(np.float32) / 255.0
        img_transposed = np.transpose(img_float, (2, 0, 1))
        input_tensor = np.expand_dims(img_transposed, axis=0)
        return input_tensor, w, h

    def postprocess(self, output: np.ndarray, orig_w: int, orig_h: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Decodes YOLOv8 ONNX output shape [1, 84, 8400] and applies NMS.
        Returns: (boxes [N, 4], confidences [N], class_ids [N])
        """
        predictions = np.squeeze(output[0])  # Shape [84, 8400]
        boxes_raw = predictions[:4, :]       # cx, cy, w, h
        scores_raw = predictions[4:, :]      # 80 class scores

        class_ids = np.argmax(scores_raw, axis=0)
        confidences = np.max(scores_raw, axis=0)

        mask = confidences > self.conf_thresh
        if not np.any(mask):
            return np.zeros((0, 4)), np.zeros(0), np.zeros(0)

        boxes_filtered = boxes_raw[:, mask]
        conf_filtered = confidences[mask]
        class_filtered = class_ids[mask]

        boxes_list = []
        for i in range(boxes_filtered.shape[1]):
            cx, cy, bw, bh = boxes_filtered[:, i]
            # Convert 640x640 scale coordinates to original image scale
            x1 = int((cx - bw / 2.0) * (orig_w / 640.0))
            y1 = int((cy - bh / 2.0) * (orig_h / 640.0))
            w_box = int(bw * (orig_w / 640.0))
            h_box = int(bh * (orig_h / 640.0))
            boxes_list.append([x1, y1, w_box, h_box])

        indices = cv2.dnn.NMSBoxes(boxes_list, conf_filtered.tolist(), self.conf_thresh, self.nms_thresh)

        if len(indices) == 0:
            return np.zeros((0, 4)), np.zeros(0), np.zeros(0)

        indices = np.array(indices).flatten()
        
        final_boxes = []
        final_confs = []
        final_classes = []

        for idx in indices:
            x, y, w_box, h_box = boxes_list[idx]
            x2 = max(0, x + w_box)
            y2 = max(0, y + h_box)
            x1 = max(0, x)
            y1 = max(0, y)
            final_boxes.append([x1, y1, x2, y2])
            final_confs.append(conf_filtered[idx])
            final_classes.append(class_filtered[idx])

        return np.array(final_boxes), np.array(final_confs), np.array(final_classes)

    def draw_hud(
        self,
        frame: np.ndarray,
        spatial_info: dict,
        fps: float,
        latency_ms: float
    ) -> np.ndarray:
        """Renders debug HUD overlay on frame."""
        h, w = frame.shape[:2]
        hud = frame.copy()

        # 1. Draw 3 Horizontal Zone Vertical Lines
        x_left = int(w * 0.35)
        x_right = int(w * 0.65)
        y_overhead = int(h * 0.40)

        cv2.line(hud, (x_left, 0), (x_left, h), (255, 255, 0), 2)
        cv2.line(hud, (x_right, 0), (x_right, h), (255, 255, 0), 2)
        cv2.line(hud, (0, y_overhead), (w, y_overhead), (255, 0, 255), 1)

        # Zone labels
        cv2.putText(hud, "LEFT", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        cv2.putText(hud, "CENTER", (x_left + 10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        cv2.putText(hud, "RIGHT", (x_right + 10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

        # 2. Draw Bounding Boxes and Distance Overlay
        for obs in spatial_info.get("obstacles", []):
            x1, y1, x2, y2 = [int(v) for v in obs["box"]]
            dist = obs["distance"]
            freq = obs["freq"]
            cls_id = obs["class_id"]
            label = COCO_CLASSES[cls_id] if cls_id < len(COCO_CLASSES) else "object"
            
            box_color = (0, 0, 255) if dist < 1.0 else (0, 255, 0)
            cv2.rectangle(hud, (x1, y1), (x2, y2), box_color, 2)
            caption = f"{label} | {dist:.1f}m | {freq}Hz"
            cv2.putText(hud, caption, (x1, max(20, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

        # 3. Navigation Status Variables
        target_pan = spatial_info.get("target_pan", 0.0)
        min_dist = spatial_info.get("min_distance", 3.5)
        emergency = spatial_info.get("emergency_stop", False)

        # Determine Panning Text
        if target_pan <= -0.3:
            pan_text = f"LEFT ({target_pan:+.2f})"
        elif target_pan >= 0.3:
            pan_text = f"RIGHT ({target_pan:+.2f})"
        else:
            pan_text = f"CENTER ({target_pan:+.2f})"

        # Status text box background
        cv2.rectangle(hud, (10, h - 120), (380, h - 10), (0, 0, 0), -1)
        cv2.rectangle(hud, (10, h - 120), (380, h - 10), (0, 255, 255), 1)

        lang_label = {"mr": "Marathi (Thamba)", "hi": "Hindi (Ruko)", "en": "English (Stop)"}.get(self.lang, self.lang)
        cv2.putText(hud, f"Audio Pan: {pan_text}", (20, h - 95), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
        cv2.putText(hud, f"Closest Obstacle: {min_dist:.2f} m", (20, h - 70), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
        cv2.putText(hud, f"Inference: {latency_ms:.1f} ms | FPS: {fps:.1f}", (20, h - 45), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)
        cv2.putText(hud, f"Lang Mode: {lang_label}", (20, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (150, 255, 150), 1)

        # Emergency Stop Banner
        if emergency:
            halt_word = self.audio_coordinator.REGIONAL_HALTS.get(self.lang, "STOP!")
            cv2.rectangle(hud, (w // 2 - 200, 50), (w // 2 + 200, 115), (0, 0, 255), -1)
            cv2.putText(hud, f"EMERGENCY: {halt_word.upper()}", (w // 2 - 170, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)

        return hud

    def run(self, mock: bool = False, max_frames: int = None):
        """Runs real-time video capture loop."""
        self.audio_coordinator.start_radar()
        print(f"[NetraVoice Engine] Started audio radar thread (Lang: {self.lang.upper()}).")

        if mock:
            cap = None
            print("[NetraVoice Engine] Running in MOCK frame mode.")
        else:
            cap = cv2.VideoCapture(0)
            if not cap.isOpened():
                print("[Warning] Could not open webcam device 0. Falling back to MOCK frame mode.")
                cap = None

        target_fps = 10.0
        frame_delay = 1.0 / target_fps
        frame_idx = 0
        last_speech_time = 0

        try:
            while True:
                start_time = time.time()

                if cap is not None and cap.isOpened():
                    ret, frame = cap.read()
                    if not ret:
                        print("[Warning] Failed to grab frame from camera.")
                        break
                    # Mirror ONLY if developing on laptop selfie webcam; keep raw for phone rear camera
                    if not self.is_phone_cam:
                        frame = cv2.flip(frame, 1)
                else:
                    frame = np.zeros((480, 640, 3), dtype=np.uint8)
                    cv2.rectangle(frame, (430, 150), (580, 420), (100, 100, 250), -1)
                    cv2.putText(frame, "Simulated Right Obstacle", (410, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

                orig_h, orig_w = frame.shape[:2]

                # Run ONNX inference
                input_tensor, w_scale, h_scale = self.preprocess(frame)
                outputs = self.session.run(None, {self.input_name: input_tensor})
                boxes, confs, classes = self.postprocess(output=outputs, orig_w=orig_w, orig_h=orig_h)

                latency_ms = (time.time() - start_time) * 1000.0

                # Process Spatial Mapping
                spatial_info = self.spatial_mapper.process_detections(boxes, confs, classes, orig_w, orig_h)
                
                # Update Audio Radar Panning & Pulse Frequency
                self.audio_coordinator.update_radar(
                    distance=spatial_info["min_distance"],
                    pan=spatial_info["target_pan"],
                    freq=spatial_info["target_freq"]
                )

                # Emergency Voice Alert (Instant regional halt, throttled to 2.5s)
                if spatial_info["emergency_stop"] and (time.time() - last_speech_time > 2.5):
                    self.audio_coordinator.trigger_emergency_halt(lang=self.lang)
                    last_speech_time = time.time()

                # Render HUD
                elapsed_s = time.time() - start_time
                fps = 1.0 / max(0.001, elapsed_s)
                hud_frame = self.draw_hud(frame, spatial_info, fps, latency_ms)

                if not mock:
                    cv2.imshow("NetraVoice Edge-AI HUD", hud_frame)
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord('q'):
                        print("[NetraVoice Engine] 'q' pressed. Shutting down gracefully.")
                        break
                    elif key == ord('m'):
                        self.lang = "mr"
                    elif key == ord('h'):
                        self.lang = "hi"
                    elif key == ord('e'):
                        self.lang = "en"

                frame_idx += 1
                if max_frames and frame_idx >= max_frames:
                    break

                process_time = time.time() - start_time
                sleep_needed = max(0.0, frame_delay - process_time)
                time.sleep(sleep_needed)

        finally:
            if cap is not None and cap.isOpened():
                cap.release()
            cv2.destroyAllWindows()
            self.audio_coordinator.stop_radar()
            print("[NetraVoice Engine] Shutdown complete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="NetraVoice Core Engine")
    parser.add_argument("--mock", action="store_true", help="Run with mock synthetic frame input")
    parser.add_argument("--max-frames", type=int, default=None, help="Maximum frames to run before auto-exit")
    parser.add_argument("--lang", type=str, default="mr", choices=["mr", "hi", "en"], help="Alert language (mr/hi/en)")
    parser.add_argument("--phone-cam", action="store_true", help="Set to true for phone rear camera (disables mirror flip)")
    args = parser.parse_args()

    engine = NetraVoiceEngine(lang=args.lang, is_phone_cam=args.phone_cam)
    engine.run(mock=args.mock, max_frames=args.max_frames)