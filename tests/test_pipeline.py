import numpy as np
import pytest
from main import NetraVoiceEngine


def test_netravoice_engine_pipeline():
    engine = NetraVoiceEngine(model_path="models/yolov8n.onnx")
    
    # Create a 640x480 synthetic test frame
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    
    # Preprocess
    input_tensor, orig_w, orig_h = engine.preprocess(frame)
    assert input_tensor.shape == (1, 3, 640, 640)
    assert orig_w == 640
    assert orig_h == 480

    # ONNX Run
    outputs = engine.session.run(None, {engine.input_name: input_tensor})
    assert len(outputs) > 0

    # Postprocess
    boxes, confs, classes = engine.postprocess(outputs, orig_w, orig_h)
    assert isinstance(boxes, np.ndarray)

    # Spatial Mapping
    spatial_info = engine.spatial_mapper.process_detections(boxes, confs, classes, orig_w, orig_h)
    assert "target_pan" in spatial_info
    assert "min_distance" in spatial_info

    # Draw HUD
    hud_frame = engine.draw_hud(frame, spatial_info, fps=5.0, latency_ms=25.0)
    assert hud_frame.shape == (480, 640, 3)
    assert isinstance(hud_frame, np.ndarray)


def test_engine_mock_run_frames():
    # Test dry-run execution for 3 frames in mock mode
    engine = NetraVoiceEngine(model_path="models/yolov8n.onnx")
    engine.run(mock=True, max_frames=3)
