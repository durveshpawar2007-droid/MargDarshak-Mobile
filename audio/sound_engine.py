import time
import math
import threading
import numpy as np
import sounddevice as sd
import pyttsx3


class AudioCoordinator:
    """
    Coordinates spatialized stereo audio radar beeps and instant regional
    voice alerts for visually impaired obstacle avoidance.
    """

    REGIONAL_HALTS = {
        "mr": "थांबा!",    # Marathi
        "hi": "रुको!",      # Hindi
        "en": "Stop!",      # English
    }

    def __init__(self, sample_rate: int = 44100):
        self.sample_rate = sample_rate
        self.distance = 2.0
        self.pan = 0.0          # -1.0 (Full Left) to +1.0 (Full Right)
        self.freq = 440
        self.is_running = False
        self.is_paused = False
        self.is_speaking = False
        
        self.state_lock = threading.Lock()
        self.radar_thread = None

    def generate_stereo_beep(self, freq: int, duration_ms: int = 50, pan: float = 0.0) -> np.ndarray:
        """Synthesizes float32 sine wave with cosine/sine stereo panning."""
        duration_s = duration_ms / 1000.0
        num_samples = int(self.sample_rate * duration_s)
        if num_samples <= 0:
            return np.zeros((0, 2), dtype=np.float32)

        t = np.linspace(0, duration_s, num_samples, endpoint=False)
        sine = 0.35 * np.sin(2 * np.pi * freq * t)

        # Smooth envelope to avoid audio pops
        fade_len = min(int(self.sample_rate * 0.005), num_samples // 2)
        if fade_len > 0:
            fade_in = np.linspace(0, 1, fade_len)
            fade_out = np.linspace(1, 0, fade_len)
            sine[:fade_len] *= fade_in
            sine[-fade_len:] *= fade_out

        # Map pan [-1.0, 1.0] -> angle [0, pi/2]
        pan_clamped = max(-1.0, min(1.0, float(pan)))
        theta = (pan_clamped + 1.0) * (np.pi / 4.0)
        gain_l = float(math.cos(theta))
        gain_r = float(math.sin(theta))

        stereo = np.zeros((num_samples, 2), dtype=np.float32)
        stereo[:, 0] = sine * gain_l
        stereo[:, 1] = sine * gain_r

        return stereo

    def update_radar(self, distance: float, pan: float, freq: int = 440):
        with self.state_lock:
            self.distance = max(0.1, float(distance))
            self.pan = max(-1.0, min(1.0, float(pan)))
            self.freq = int(freq)

    def start_radar(self):
        if self.is_running:
            return
        self.is_running = True
        self.radar_thread = threading.Thread(target=self._radar_loop, daemon=True)
        self.radar_thread.start()

    def stop_radar(self):
        self.is_running = False
        if self.radar_thread and self.radar_thread.is_alive():
            self.radar_thread.join(timeout=0.5)

    def _radar_loop(self):
        """Continuous non-blocking audio radar loop."""
        while self.is_running:
            with self.state_lock:
                dist = self.distance
                pan = self.pan
                freq = self.freq
                speaking = self.is_speaking

            # Beep rate: closer = faster beeps
            interval = max(0.08, min(0.45, dist * 0.15))

            if not speaking:
                duration_ms = 45
                beep = self.generate_stereo_beep(freq, duration_ms, pan)
                try:
                    sd.play(beep, samplerate=self.sample_rate, blocking=True)
                except Exception:
                    pass

            time.sleep(interval)

    # --- Robust Voice Alert Execution ---

    def trigger_emergency_halt(self, lang: str = "mr"):
        word = self.REGIONAL_HALTS.get(lang, "Stop!")
        self.speak_alert(word)

    def speak_alert(self, text: str):
        """Fires voice in an isolated thread without stalling the radar loop."""
        if self.is_speaking:
            return

        def _worker():
            self.is_speaking = True
            try:
                engine = pyttsx3.init()
                engine.setProperty('rate', 195)
                engine.say(text)
                engine.runAndWait()
                engine.stop()
                del engine
            except Exception as e:
                print(f"[Voice Alert Fallback]: {text} ({e})")
            finally:
                time.sleep(0.1)
                self.is_speaking = False

        t = threading.Thread(target=_worker, daemon=True)
        t.start()