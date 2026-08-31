import numpy as np
import pytest
from audio.sound_engine import AudioCoordinator


def test_generate_stereo_beep_shape_and_type():
    coordinator = AudioCoordinator(sample_rate=44100)
    beep = coordinator.generate_stereo_beep(freq=440, duration_ms=60, pan=0.0)
    
    assert isinstance(beep, np.ndarray)
    assert beep.dtype == np.float32
    assert beep.ndim == 2
    assert beep.shape[1] == 2
    # 60ms at 44100Hz = 2646 samples
    assert beep.shape[0] == int(44100 * 0.06)


def test_equal_power_panning_left_center_right():
    coordinator = AudioCoordinator(sample_rate=44100)
    
    # Center (pan = 0.0) -> left gain = cos(pi/4) ≈ 0.707, right gain = sin(pi/4) ≈ 0.707
    beep_center = coordinator.generate_stereo_beep(freq=440, duration_ms=50, pan=0.0)
    max_left_c = np.max(np.abs(beep_center[:, 0]))
    max_right_c = np.max(np.abs(beep_center[:, 1]))
    assert pytest.approx(max_left_c, abs=0.05) == max_right_c

    # Full Left (pan = -1.0) -> left channel non-zero, right channel near zero
    beep_left = coordinator.generate_stereo_beep(freq=440, duration_ms=50, pan=-1.0)
    max_left_l = np.max(np.abs(beep_left[:, 0]))
    max_right_l = np.max(np.abs(beep_left[:, 1]))
    assert max_left_l > 0.1
    assert max_right_l < 1e-4

    # Full Right (pan = 1.0) -> right channel non-zero, left channel near zero
    beep_right = coordinator.generate_stereo_beep(freq=440, duration_ms=50, pan=1.0)
    max_left_r = np.max(np.abs(beep_right[:, 0]))
    max_right_r = np.max(np.abs(beep_right[:, 1]))
    assert max_right_r > 0.1
    assert max_left_r < 1e-4


def test_update_radar_parameters():
    coordinator = AudioCoordinator()
    coordinator.update_radar(distance=1.5, pan=-0.8, freq=880)
    
    assert coordinator.distance == 1.5
    assert coordinator.pan == -0.8
    assert coordinator.freq == 880


def test_update_radar_auto_remap_vision_coordinates():
    """Verify that stereo pan values map properly within [-1.0, 1.0]"""
    coordinator = AudioCoordinator()
    
    # Far right pan (0.8) -> should be +0.8 in stereo pan
    coordinator.update_radar(distance=2.0, pan=0.8, freq=440)
    assert pytest.approx(coordinator.pan, abs=0.01) == 0.8

    # Far left pan (-0.8) -> should be -0.8 in stereo pan
    coordinator.update_radar(distance=2.0, pan=-0.8, freq=440)
    assert pytest.approx(coordinator.pan, abs=0.01) == -0.8


def test_regional_halt_dictionary():
    """Ensure all core regional emergency triggers exist"""
    assert "mr" in AudioCoordinator.REGIONAL_HALTS
    assert "hi" in AudioCoordinator.REGIONAL_HALTS
    assert "en" in AudioCoordinator.REGIONAL_HALTS
    assert AudioCoordinator.REGIONAL_HALTS["mr"] == "थांबा!"
    assert AudioCoordinator.REGIONAL_HALTS["hi"] == "रुको!"
    assert AudioCoordinator.REGIONAL_HALTS["en"] == "Stop!"


def test_radar_lifecycle():
    """Verify background radar thread start and stop behavior"""
    coordinator = AudioCoordinator()
    assert not coordinator.is_running
    
    coordinator.start_radar()
    assert coordinator.is_running
    assert coordinator.radar_thread is not None
    assert coordinator.radar_thread.is_alive()
    
    coordinator.stop_radar()
    assert not coordinator.is_running