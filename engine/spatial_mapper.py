import numpy as np
import time

class MetricSpatialMapper:
    """
    Translates 2D bounding boxes into real-world metric space (X_meters, Z_meters).
    Combines ground-plane optical trigonometry with apparent-scale proximity
    so both ground hazards and close-range chest/head obstacles trigger accurately.
    """
    def __init__(self, frame_w=640, frame_h=480, mount_height_m=1.35, camera_pitch_deg=8.0, hfov_deg=68.0):
        self.w = frame_w
        self.h = frame_h
        
        # Physical camera mounting parameters
        self.H_mount = mount_height_m  # Phone height in chest pouch (approx 1.35m)
        self.pitch = np.radians(camera_pitch_deg)  # Slight downward tilt
        
        # Intrinsic camera parameters approximation
        hfov_rad = np.radians(hfov_deg)
        self.fx = (self.w / 2.0) / np.tan(hfov_rad / 2.0)
        self.fy = self.fx  # Assuming square pixels
        self.cx = self.w / 2.0
        self.cy = self.h / 2.0
        
        # Safety corridor metric boundaries (in real meters from camera center axis)
        self.CORRIDOR_HALF_WIDTH = 0.42  # [-0.42m to +0.42m] is the critical walking track
        
        # Metric safety zones
        self.Z_CRITICAL_BRAKE = 0.85     # Under 0.85m -> Emergency Brake
        self.Z_EVASION_ZONE_MAX = 2.80   # 0.85m to 2.80m -> Active corridor guidance
        self.Z_FAR_THRESHOLD = 3.50      # Ignore objects beyond 3.5m (reduces false alarms)
        
        # Temporal state buffer for Hysteresis (prevents rapid audio flickering)
        self.state_history = []
        self.history_len = 5
        self.current_stable_decision = "CLEAR"
        self.last_state_change_time = time.time()

    def _estimate_metric_position(self, x1, y1, x2, y2):
        """
        Maps bounding box to metric coordinates (X, Z) using both ground-plane
        projection and apparent bounding-box occupancy for close/elevated hazards.
        """
        box_center_x = (x1 + x2) / 2.0
        box_bottom_y = y2
        box_w = max(10.0, x2 - x1)
        box_h = max(10.0, y2 - y1)
        
        # 1. Ground-plane distance calculation via optical trigonometry
        theta_y = np.arctan2((box_bottom_y - self.cy), self.fy) + self.pitch
        if theta_y > 0.05:
            Z_ground = self.H_mount / np.tan(theta_y)
        else:
            Z_ground = (self.fy * 0.75) / box_h

        # 2. Apparent-scale proximity (handles close-range & cropped upper-body hazards)
        area_ratio = (box_w * box_h) / float(self.w * self.h)
        # When an obstacle covers >= 32% of the FOV, it is within critical braking range (<0.85m)
        Z_scale = 0.48 / np.sqrt(max(area_ratio, 0.01))

        # Use the closer (more conservative) distance estimate for safety
        Z_metric = min(Z_ground, Z_scale)

        # Calculate lateral metric offset X (positive = right, negative = left)
        X_metric = ((box_center_x - self.cx) * Z_metric) / self.fx
        
        return float(X_metric), float(Z_metric)

    def evaluate_navigation(self, detections):
        """
        Evaluates detected bounding boxes.
        detections: list of [x1, y1, x2, y2, confidence, class_id]
        
        Returns:
            decision (str): 'CLEAR', 'STEER_LEFT', 'STEER_RIGHT', 'STOP'
            metrics (dict): Spatial metrics for visualization
        """
        center_hazards = []
        left_clearance = 1.0   # 1.0 = completely open, 0.0 = completely blocked
        right_clearance = 1.0
        imminent_collision = False

        tracked_objects = []

        for det in detections:
            x1, y1, x2, y2, conf = det[:5]
            if conf < 0.35:
                continue

            X, Z = self._estimate_metric_position(x1, y1, x2, y2)
            tracked_objects.append((X, Z, (x1, y1, x2, y2)))

            # Ignore noise beyond actionable walking range
            if Z > self.Z_FAR_THRESHOLD or Z <= 0.1:
                continue

            # Check for critical emergency brake zone
            if Z <= self.Z_CRITICAL_BRAKE:
                if abs(X) <= (self.CORRIDOR_HALF_WIDTH + 0.15):
                    imminent_collision = True

            # Classify into lateral spatial corridors
            if abs(X) <= self.CORRIDOR_HALF_WIDTH:
                center_hazards.append((X, Z))
            elif X < -self.CORRIDOR_HALF_WIDTH:
                proximity_weight = max(0.0, 1.0 - (Z / self.Z_EVASION_ZONE_MAX))
                left_clearance = max(0.0, left_clearance - proximity_weight)
            else:
                proximity_weight = max(0.0, 1.0 - (Z / self.Z_EVASION_ZONE_MAX))
                right_clearance = max(0.0, right_clearance - proximity_weight)

        # Raw Decision Formulation based on physical geometry
        raw_decision = "CLEAR"

        if imminent_collision:
            raw_decision = "STOP"
        elif len(center_hazards) > 0:
            nearest_z = min([h[1] for h in center_hazards])
            
            if nearest_z <= self.Z_CRITICAL_BRAKE:
                raw_decision = "STOP"
            elif nearest_z <= self.Z_EVASION_ZONE_MAX:
                if left_clearance > 0.45 and left_clearance >= right_clearance:
                    raw_decision = "STEER_LEFT"
                elif right_clearance > 0.45:
                    raw_decision = "STEER_RIGHT"
                else:
                    raw_decision = "STOP"
            else:
                raw_decision = "CLEAR"
        else:
            raw_decision = "CLEAR"

        # Temporal Hysteresis Filter (Stabilizes output across consecutive frames)
        self.state_history.append(raw_decision)
        if len(self.state_history) > self.history_len:
            self.state_history.pop(0)

        # Emergency "STOP" overrides hysteresis immediately (Zero-latency safety invariant)
        if raw_decision == "STOP":
            self.current_stable_decision = "STOP"
            self.last_state_change_time = time.time()
        else:
            most_frequent = max(set(self.state_history), key=self.state_history.count)
            if self.state_history.count(most_frequent) >= 3:
                self.current_stable_decision = most_frequent

        return self.current_stable_decision, {
            "tracked_objects": tracked_objects,
            "left_clearance": left_clearance,
            "right_clearance": right_clearance,
            "center_blocked": len(center_hazards) > 0
        }