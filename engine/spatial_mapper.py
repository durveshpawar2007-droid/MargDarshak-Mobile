import numpy as np
from typing import Dict, Any


class SpatialMapper:
    """
    Translates bounding box detections into stereo radar panning and emergency halt triggers.
    """
    def __init__(self, left_boundary: float = 0.35, right_boundary: float = 0.65, overhead_boundary: float = 0.40):
        self.left_boundary = left_boundary
        self.right_boundary = right_boundary
        self.overhead_boundary = overhead_boundary

    def process_detections(
        self,
        boxes: np.ndarray,
        confs: np.ndarray = None,
        classes: np.ndarray = None,
        frame_w: int = 640,
        frame_h: int = 480
    ) -> Dict[str, Any]:
        
        if boxes is None or len(boxes) == 0:
            return {
                "target_pan": 0.0,
                "min_distance": 3.5,
                "target_freq": 440,
                "emergency_stop": False,
                "obstacles": [],
                "zone_counts": {"left": 0, "center": 0, "right": 0}
            }

        obstacles = []
        left_obstacles = []
        center_obstacles = []
        right_obstacles = []

        for i, box in enumerate(boxes):
            x1, y1, x2, y2 = box
            
            # Normalize to 0.0 - 1.0
            if x2 > 1.0 or y2 > 1.0:
                norm_x1 = x1 / frame_w
                norm_y1 = y1 / frame_h
                norm_x2 = x2 / frame_w
                norm_y2 = y2 / frame_h
            else:
                norm_x1, norm_y1, norm_x2, norm_y2 = float(x1), float(y1), float(x2), float(y2)

            box_w = max(0.01, norm_x2 - norm_x1)
            box_h = max(0.01, norm_y2 - norm_y1)
            center_x = (norm_x1 + norm_x2) / 2.0
            center_y = (norm_y1 + norm_y2) / 2.0
            bottom_y = norm_y2
            area = box_w * box_h

            # Unified distance calculation based on vertical span and ground touch
            proximity = max(box_h, bottom_y * 0.75)
            dist = max(0.2, (1.0 - proximity) * 3.0)

            # Overhead vs Ground Pitch
            freq = 880 if center_y < self.overhead_boundary else 440

            obs_info = {
                "box": [x1, y1, x2, y2],
                "norm_box": [norm_x1, norm_y1, norm_x2, norm_y2],
                "center_x": center_x,
                "center_y": center_y,
                "area": area,
                "bottom_y": bottom_y,
                "distance": dist,
                "freq": freq,
                "class_id": int(classes[i]) if classes is not None and i < len(classes) else 0,
                "conf": float(confs[i]) if confs is not None and i < len(confs) else 1.0
            }
            obstacles.append(obs_info)

            # Assign zone based on horizontal center
            if center_x < self.left_boundary:
                left_obstacles.append(obs_info)
            elif center_x > self.right_boundary:
                right_obstacles.append(obs_info)
            else:
                center_obstacles.append(obs_info)

        # Select the closest obstacle in the entire field of view
        primary_obstacle = min(obstacles, key=lambda o: o["distance"])
        min_distance = primary_obstacle["distance"]
        target_freq = primary_obstacle["freq"]

        # Emergency Stop: Trigger ONLY if an obstacle is in the CENTER corridor AND close (<1.0m)
        emergency_stop = False
        if len(center_obstacles) > 0:
            closest_center = min(center_obstacles, key=lambda o: o["distance"])
            if closest_center["distance"] < 1.0 or closest_center["area"] > 0.25:
                emergency_stop = True

        # Stereo Panning Calculation:
        # Map center_x [0.0, 1.0] to target_pan [-1.0, 1.0]
        # (0.0 = 100% Left Ear, 0.5 = Center Both Ears, 1.0 = 100% Right Ear)
        target_pan = (primary_obstacle["center_x"] * 2.0) - 1.0
        target_pan = max(-1.0, min(1.0, float(target_pan)))

        return {
            "target_pan": target_pan,
            "min_distance": min_distance,
            "target_freq": target_freq,
            "emergency_stop": emergency_stop,
            "obstacles": obstacles,
            "zone_counts": {
                "left": len(left_obstacles),
                "center": len(center_obstacles),
                "right": len(right_obstacles)
            }
        }