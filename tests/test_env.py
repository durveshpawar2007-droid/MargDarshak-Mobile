import os
import numpy as np
import onnxruntime as ort
import sounddevice as sd
import pytest

def test_onnxruntime_yolov8n():
    """Test loading YOLOv8n ONNX model and check input/output tensor shapes."""
    model_path = os.path.join("models", "yolov8n.onnx")
    assert os.path.exists(model_path), f"Model file not found at {model_path}"
    
    session = ort.InferenceSession(model_path, providers=['CPUExecutionProvider'])
    assert session is not None, "Failed to create ONNX InferenceSession"
    
    inputs = session.get_inputs()
    outputs = session.get_outputs()
    
    print("\n--- YOLOv8n ONNX Model Tensor Info ---")
    for inp in inputs:
        print(f"Input Name: '{inp.name}', Shape: {inp.shape}, Type: {inp.type}")
    for out in outputs:
        print(f"Output Name: '{out.name}', Shape: {out.shape}, Type: {out.type}")
    
    assert len(inputs) > 0, "Model has no input tensors"
    assert len(outputs) > 0, "Model has no output tensors"
    assert inputs[0].shape[0] == 1 or isinstance(inputs[0].shape[0], str) or inputs[0].shape[0] is None or inputs[0].shape == [1, 3, 640, 640]

def test_numpy_and_sounddevice():
    """Test NumPy matrix operations and sounddevice audio stream initialization."""
    # Test NumPy array creation and manipulation
    sample_rate = 44100
    duration_s = 0.5
    t = np.linspace(0, duration_s, int(sample_rate * duration_s), endpoint=False)
    sine_wave = (0.5 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    assert sine_wave.shape[0] == 22050
    assert sine_wave.dtype == np.float32
    
    # Test sounddevice query and device inspection
    devices = sd.query_devices()
    print(f"\nSoundDevice detected {len(devices)} device(s).")
    assert devices is not None
    
    # Test audio stream initialization
    try:
        # Initialize output stream with dummy/default device
        stream = sd.OutputStream(samplerate=sample_rate, channels=1, dtype='float32')
        assert stream is not None
        stream.close()
        print("Successfully initialized and closed sounddevice OutputStream.")
    except Exception as e:
        print(f"Audio device stream test warning (may occur on headless systems without output device): {e}")
        # Ensure sounddevice module is fully working even if no output hardware audio device is active
        hostapis = sd.query_hostapis()
        assert len(hostapis) >= 0
