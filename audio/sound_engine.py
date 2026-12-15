import numpy as np
import sounddevice as sd
import queue
import threading
import time

class RealtimeSoundEngine:
    """
    Safety-Critical Psychoacoustic Audio Engine.
    Pre-computes waveforms to achieve <5ms trigger latency.
    Auto-matches the active Windows audio output device's native sample rate.
    """
    def __init__(self, sample_rate=None):
        # Auto-detect active output device's native sample rate (avoids 48kHz vs 44.1kHz PortAudio errors)
        try:
            default_out = sd.query_devices(kind='output')
            self.device_id = default_out['index']
            self.sample_rate = int(sample_rate or default_out['default_samplerate'])
            print(f"[AUDIO] Initialized on '{default_out['name']}' @ {self.sample_rate}Hz")
        except Exception as e:
            print(f"[AUDIO WARNING] Device query failed ({e}), falling back to 44100Hz")
            self.device_id = None
            self.sample_rate = 44100

        self.audio_queue = queue.Queue(maxsize=1)
        self.is_running = True
        
        # Pre-compute guidance chimes (stereo, 150ms duration)
        self.chime_left = self._synthesize_spatial_chime(pan=-0.95, base_freq=750.0)
        self.chime_right = self._synthesize_spatial_chime(pan=0.95, base_freq=750.0)
        
        # Pre-compute critical brake pulse (200ms)
        self.brake_pulse = self._synthesize_emergency_pulse(freq=920.0)
        
        self.cooldown_tracker = 0.0
        self.worker_thread = threading.Thread(target=self._audio_worker, daemon=True)
        self.worker_thread.start()

    def _synthesize_spatial_chime(self, pan, base_freq, duration=0.15):
        n_samples = int(self.sample_rate * duration)
        t = np.linspace(0, duration, n_samples, False, dtype=np.float32)
        
        envelope = 0.5 * (1.0 - np.cos(2.0 * np.pi * t / duration))
        signal = 0.7 * np.sin(2.0 * np.pi * base_freq * t) + 0.3 * np.sin(2.0 * np.pi * (base_freq * 2.0) * t)
        signal = signal * envelope * 0.65

        angle = (pan + 1.0) * (np.pi / 4.0)
        left_channel = signal * np.cos(angle)
        right_channel = signal * np.sin(angle)

        delay_samples = int(abs(pan) * 0.0006 * self.sample_rate)
        if pan < 0:
            right_channel = np.pad(right_channel, (delay_samples, 0))[:n_samples]
        elif pan > 0:
            left_channel = np.pad(left_channel, (delay_samples, 0))[:n_samples]

        return np.column_stack((left_channel, right_channel)).astype(np.float32)

    def _synthesize_emergency_pulse(self, freq=880.0, duration=0.22):
        n_samples = int(self.sample_rate * duration)
        t = np.linspace(0, duration, n_samples, False, dtype=np.float32)
        
        attack = int(self.sample_rate * 0.01)
        decay = int(self.sample_rate * 0.05)
        env = np.ones(n_samples, dtype=np.float32)
        env[:attack] = np.linspace(0, 1, attack)
        env[-decay:] = np.linspace(1, 0, decay)
        
        signal = 0.5 * np.sin(2.0 * np.pi * freq * t) + 0.5 * np.sin(2.0 * np.pi * (freq * 1.33) * t)
        signal = np.clip(signal * 1.4, -0.95, 0.95) * env * 0.85
        
        return np.column_stack((signal, signal)).astype(np.float32)

    def trigger_left_guidance(self):
        self._dispatch(self.chime_left, min_interval=0.38)

    def trigger_right_guidance(self):
        self._dispatch(self.chime_right, min_interval=0.38)

    def trigger_emergency_brake(self):
        self._dispatch(self.brake_pulse, min_interval=0.22, priority=True)

    def _dispatch(self, audio_data, min_interval=0.3, priority=False):
        now = time.time()
        if not priority and (now - self.cooldown_tracker < min_interval):
            return
        
        self.cooldown_tracker = now
        try:
            if priority:
                try:
                    self.audio_queue.get_nowait()
                except queue.Empty:
                    pass
            self.audio_queue.put_nowait(audio_data)
        except queue.Full:
            pass

    def _audio_worker(self):
        while self.is_running:
            try:
                audio_buffer = self.audio_queue.get(timeout=0.05)
                sd.play(audio_buffer, samplerate=self.sample_rate, device=self.device_id, blocking=True)
            except queue.Empty:
                continue
            except Exception as e:
                print(f"[AUDIO ERROR] {e}")
                time.sleep(0.1)

    def stop(self):
        self.is_running = False
        if self.worker_thread.is_alive():
            self.worker_thread.join(timeout=0.2)