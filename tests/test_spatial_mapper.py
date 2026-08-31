import numpy as np
import pytest
from engine.spatial_mapper import SpatialMapper


def test_spatial_mapper_empty_detections():
    mapper = SpatialMapper()
    res = mapper.process_detections(boxes=np.zeros((0, 4)))
    
    assert res["target_pan"] == 0.0
    assert res["min_distance"] == 3.5
    assert res["target_freq"] == 440
    assert res["emergency_stop"] is False
    assert len(res["obstacles"]) == 0
    assert res["zone_counts"] == {"left": 0, "center": 0, "right": 0}


def test_spatial_mapper_center_obstacle_direct_panning():
    mapper = SpatialMapper()
    # Box directly in center (x1=200, x2=440 -> center_x = 320 / 640 = 0.50)
    # Expected target_pan: (0.50 * 2.0) - 1.0 = 0.0 (Dead center)
    boxes = np.array([[200, 100, 440, 350]])
    res = mapper.process_detections(boxes, frame_w=640, frame_h=480)
    
    assert res["zone_counts"]["center"] == 1
    assert pytest.approx(res["target_pan"], abs=0.05) == 0.0
    assert res["min_distance"] > 0.0


def test_spatial_mapper_far_right_obstacle_panning():
    mapper = SpatialMapper()
    # Box on the far right (x1=500, x2=620 -> center_x = 560 / 640 = 0.875)
    # Expected target_pan: (0.875 * 2.0) - 1.0 = +0.75 (Right-panned)
    boxes = np.array([[500, 150, 620, 350]])
    res = mapper.process_detections(boxes, frame_w=640, frame_h=480)
    
    assert res["zone_counts"]["right"] == 1
    assert res["zone_counts"]["left"] == 0
    assert res["zone_counts"]["center"] == 0
    assert res["target_pan"] > 0.6  # High positive value for right ear


def test_spatial_mapper_far_left_obstacle_panning():
    mapper = SpatialMapper()
    # Box on the far left (x1=20, x2=140 -> center_x = 80 / 640 = 0.125)
    # Expected target_pan: (0.125 * 2.0) - 1.0 = -0.75 (Left-panned)
    boxes = np.array([[20, 150, 140, 350]])
    res = mapper.process_detections(boxes, frame_w=640, frame_h=480)
    
    assert res["zone_counts"]["left"] == 1
    assert res["target_pan"] < -0.6  # High negative value for left ear


def test_spatial_mapper_emergency_stop():
    mapper = SpatialMapper()
    # Large obstacle occupying the center corridor right at the ground/bottom (y2 = 460 / 480 = 0.958)
    boxes = np.array([[220, 50, 420, 460]])
    res = mapper.process_detections(boxes, frame_w=640, frame_h=480)
    
    assert res["emergency_stop"] is True
    assert res["min_distance"] < 1.0


def test_spatial_mapper_overhead_frequency():
    mapper = SpatialMapper()
    # Box in overhead zone (center_y = 95 / 480 = 0.198 < 0.40)
    boxes = np.array([[200, 10, 440, 180]])
    res = mapper.process_detections(boxes, frame_w=640, frame_h=480)
    
    assert res["target_freq"] == 880


def test_spatial_mapper_ground_level_frequency():
    mapper = SpatialMapper()
    # Box at ground level (center_y = 350 / 480 = 0.729 >= 0.40)
    boxes = np.array([[200, 250, 440, 450]])
    res = mapper.process_detections(boxes, frame_w=640, frame_h=480)
    
    assert res["target_freq"] == 440