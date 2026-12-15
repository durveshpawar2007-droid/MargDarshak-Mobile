import cv2
import time
import numpy as np
from ultralytics import YOLO

from audio.sound_engine import RealtimeSoundEngine
from engine.spatial_mapper import MetricSpatialMapper

def run_margdarshak():
    print("\n=======================================================")
    print("  MargDarshak | Calibrated Edge Spatial Co-Pilot      ")
    print("  Engine: High-Precision Metric Evasion Architecture   ")
    print("=======================================================\n")

    # 1. Initialize Laptop Webcam Stream (DirectShow backend for fast Windows startup)
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        # Fallback to default backend if DirectShow isn't supported
        cap = cv2.VideoCapture(0)

    # Lock resolution for deterministic optical calibration
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)

    if not cap.isOpened():
        print("[CRITICAL ERROR] Webcam feed unavailable.")
        return

    # 2. Load Model
    print("[INFO] Initializing YOLOv8n ONNX / Tensor core engine...")
    model = YOLO("yolov8n.pt")  # Highly optimized nano weights

    # 3. Initialize Metric Engines
    spatial_engine = MetricSpatialMapper(frame_w=640, frame_h=480, mount_height_m=1.35)
    sound_engine = RealtimeSoundEngine()

    fps_buffer = []
    prev_frame_time = time.time()

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            now = time.time()
            dt = now - prev_frame_time
            prev_frame_time = now
            fps = 1.0 / dt if dt > 0 else 30.0
            fps_buffer.append(fps)
            if len(fps_buffer) > 30:
                fps_buffer.pop(0)
            avg_fps = np.mean(fps_buffer)

            # --- A. INFERENCE PIPELINE ---
            # Classes of interest: People (0), Bicycles (1), Cars (2), Motorcycles (3), 
            # Backpacks (24), Umbrellas (25), Chairs (56), Sofas (57), potted plant (58)
            results = model.predict(
                source=frame,
                conf=0.35,
                verbose=False,
                device="cpu"  # Change to 0 if CUDA is configured on your laptop
            )[0]

            detections = []
            for box in results.boxes:
                xyxy = box.xyxy[0].cpu().numpy().tolist()
                conf = float(box.conf[0])
                cls = int(box.cls[0])
                detections.append(xyxy + [conf, cls])

            # --- B. METRIC SPATIAL ANALYSIS ---
            decision, telemetry = spatial_engine.evaluate_navigation(detections)

            # --- C. DETERMINISTIC AUDIO DISPATCH ---
            if decision == "CLEAR":
                # Invariant: Complete 0dB Silence on clear corridors
                status_color = (0, 255, 120)
                status_label = "PATH CLEAR | 0dB SILENCE PRESERVED"
            elif decision == "STEER_LEFT":
                sound_engine.trigger_left_guidance()
                status_color = (255, 185, 0)
                status_label = "<-- CORRIDOR CLEAR LEFT | STEER LEFT"
            elif decision == "STEER_RIGHT":
                sound_engine.trigger_right_guidance()
                status_color = (255, 185, 0)
                status_label = "CORRIDOR CLEAR RIGHT | STEER RIGHT -->"
            elif decision == "STOP":
                sound_engine.trigger_emergency_brake()
                status_color = (0, 0, 255)
                status_label = "[!] EMERGENCY: COLLISION THREAT -> STOP!"

            # --- D. HUD DIAGNOSTIC RENDERING ---
            h, w, _ = frame.shape
            
            # Draw perspective ground corridor guidelines
            corridor_px_w = int((spatial_engine.CORRIDOR_HALF_WIDTH * spatial_engine.fx) / 2.0)
            mid_x = w // 2
            
            cv2.line(frame, (mid_x - corridor_px_w, 0), (mid_x - corridor_px_w, h), (80, 80, 80), 1)
            cv2.line(frame, (mid_x + corridor_px_w, 0), (mid_x + corridor_px_w, h), (80, 80, 80), 1)

            # Render tracked obstacles with real metric distance tags
            for obj in telemetry["tracked_objects"]:
                X_m, Z_m, box_coords = obj
                bx1, by1, bx2, by2 = map(int, box_coords)
                
                # Tag color based on threat level
                box_color = (0, 0, 255) if Z_m < 0.85 else (0, 200, 255)
                cv2.rectangle(frame, (bx1, by1), (bx2, by2), box_color, 2)
                
                # Render exact metric distance tag (e.g., "Z: 1.4m | X: -0.2m")
                tag = f"Z:{Z_m:.2f}m | X:{X_m:+.2f}m"
                cv2.putText(frame, tag, (bx1, max(18, by1 - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)

            # Top Telemetry Bar
            cv2.rectangle(frame, (0, 0), (w, 42), (15, 23, 42), -1)
            cv2.putText(frame, f"STATUS: {status_label}", (18, 27),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.58, status_color, 2, cv2.LINE_AA)
            cv2.putText(frame, f"{avg_fps:.1f} FPS", (w - 100, 27),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 200), 1, cv2.LINE_AA)

            # Bottom Metric Telemetry
            cv2.rectangle(frame, (0, h - 30), (w, h), (15, 23, 42), -1)
            clearance_info = f"Left Clear: {telemetry['left_clearance']*100:.0f}% | Right Clear: {telemetry['right_clearance']*100:.0f}%"
            cv2.putText(frame, clearance_info, (18, h - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, (200, 200, 200), 1, cv2.LINE_AA)

            cv2.imshow("MargDarshak Real-Time Spatial Radar", frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    finally:
        cap.release()
        cv2.destroyAllWindows()
        sound_engine.stop()
        print("[INFO] Safety subsystems shutdown cleanly.")

if __name__ == "__main__":
    run_margdarshak()