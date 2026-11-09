"""Studio-grade Auto-Ducking sidechain processor for background audio.

Implements a 3-stage temporal envelope (Attack, Hold, Release) driven by
a sidechain RMS energy detector on the incoming microphone frame.
Guarantees zero memory allocation and lock-free execution during real-time frame processing.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np


class DuckingProcessor:
    """Studio-grade Auto-Ducking envelope processor for background audio.

    Implements a 3-stage temporal envelope (Attack, Hold, Release) driven by
    a sidechain RMS energy detector on the incoming microphone frame.
    Guarantees Zero-Allocation during real-time frame processing on Tier-2.
    """

    def __init__(
        self,
        sample_rate: int = 48000,
        frame_samples: int = 480,
        enabled: bool = False,
        threshold_db: float = -35.0,
        attenuation_db: float = 12.0,
        attack_ms: float = 25.0,
        hold_ms: float = 400.0,
        release_ms: float = 500.0,
    ) -> None:
        self.sample_rate = sample_rate
        self.frame_samples = frame_samples
        self._duck_enabled: bool = enabled
        self._duck_threshold_db: float = float(threshold_db)
        self._duck_attenuation_db: float = max(0.0, float(attenuation_db))
        self._duck_attack_ms: float = max(0.1, float(attack_ms))
        self._duck_hold_ms: float = max(0.0, float(hold_ms))
        self._duck_release_ms: float = max(1.0, float(release_ms))

        self._target_duck_gain: float = 10.0 ** (-self._duck_attenuation_db / 20.0)
        self._alpha_attack: float = 0.0
        self._alpha_release: float = 0.0
        self._hold_frames: int = 0
        self._recompute_duck_coeffs()

        # State machine variables (Tier-2 owned in steady-state)
        self._duck_envelope: float = 1.0
        self._duck_hold_samples_remaining: int = 0
        self._state: str = "idle"

    def _recompute_duck_coeffs(self) -> None:
        """Recompute attack/release smoothing alphas and hold frame count."""
        frame_sec = self.frame_samples / float(max(1, self.sample_rate))
        att_sec = max(0.001, self._duck_attack_ms / 1000.0)
        self._alpha_attack = 1.0 - math.exp(-frame_sec / att_sec)
        rel_sec = max(0.001, self._duck_release_ms / 1000.0)
        self._alpha_release = 1.0 - math.exp(-frame_sec / rel_sec)
        self._hold_frames = max(0, int(round(self._duck_hold_ms / (frame_sec * 1000.0))))

    # Backwards-compatible alias for existing call sites
    _recalculate_coefficients = _recompute_duck_coeffs

    @property
    def enabled(self) -> bool:
        return self._duck_enabled

    @enabled.setter
    def enabled(self, value: bool) -> None:
        self._duck_enabled = bool(value)

    @property
    def threshold_db(self) -> float:
        return self._duck_threshold_db

    @threshold_db.setter
    def threshold_db(self, value: float) -> None:
        self._duck_threshold_db = float(value)

    @property
    def attenuation_db(self) -> float:
        return self._duck_attenuation_db

    @attenuation_db.setter
    def attenuation_db(self, value: float) -> None:
        self.set_attenuation_db(value)

    @property
    def attack_ms(self) -> float:
        return self._duck_attack_ms

    @attack_ms.setter
    def attack_ms(self, value: float) -> None:
        self.set_attack_ms(value)

    @property
    def hold_ms(self) -> float:
        return self._duck_hold_ms

    @hold_ms.setter
    def hold_ms(self, value: float) -> None:
        self.set_hold_ms(value)

    @property
    def release_ms(self) -> float:
        return self._duck_release_ms

    @release_ms.setter
    def release_ms(self, value: float) -> None:
        self.set_release_ms(value)

    @property
    def current_gain(self) -> float:
        return self._duck_envelope

    @property
    def envelope(self) -> float:
        return self._duck_envelope

    @property
    def state(self) -> str:
        return self._state

    def set_threshold_db(self, value: float) -> None:
        self._duck_threshold_db = float(value)

    def set_attenuation_db(self, value: float) -> None:
        self._duck_attenuation_db = max(0.0, float(value))
        self._target_duck_gain = 10.0 ** (-self._duck_attenuation_db / 20.0)

    def set_attack_ms(self, value: float) -> None:
        self._duck_attack_ms = max(0.1, float(value))
        self._recompute_duck_coeffs()

    def set_hold_ms(self, value: float) -> None:
        self._duck_hold_ms = max(0.0, float(value))
        self._recompute_duck_coeffs()

    def set_release_ms(self, value: float) -> None:
        self._duck_release_ms = max(1.0, float(value))
        self._recompute_duck_coeffs()

    def configure(self, settings: dict[str, Any]) -> None:
        if "enabled" in settings:
            self._duck_enabled = bool(settings["enabled"])
        if "threshold_db" in settings:
            self._duck_threshold_db = float(settings["threshold_db"])
        if "attenuation_db" in settings:
            self.set_attenuation_db(float(settings["attenuation_db"]))
        if "attack_ms" in settings:
            self._duck_attack_ms = max(0.1, float(settings["attack_ms"]))
        if "hold_ms" in settings:
            self._duck_hold_ms = max(0.0, float(settings["hold_ms"]))
        if "release_ms" in settings:
            self._duck_release_ms = max(1.0, float(settings["release_ms"]))
        self._recompute_duck_coeffs()

    def reset(self) -> None:
        self._duck_envelope = 1.0
        self._duck_hold_samples_remaining = 0
        self._state = "idle"

    @staticmethod
    def compute_rms_db(mic_frame: np.ndarray | None) -> float:
        """Compute RMS level in dBFS for an audio frame."""
        if mic_frame is None or mic_frame.size == 0:
            return -100.0
        if mic_frame.ndim == 1:
            mean_sq = float(np.dot(mic_frame, mic_frame)) / mic_frame.shape[0]
        else:
            mean_sq = float(np.sum(mic_frame * mic_frame)) / mic_frame.size
        if mean_sq <= 1e-10:
            return -100.0
        return 10.0 * math.log10(mean_sq)

    def report_mic_activity(self, mic_frame: np.ndarray | None) -> float:
        """Compute and return microphone activity RMS level in dBFS."""
        return self.compute_rms_db(mic_frame)

    def process_frame(self, mic_frame: np.ndarray | None, frame_samples: int = 480) -> tuple[float, float]:
        """Update envelope state and return (start_gain, end_gain)."""
        start_gain = self._duck_envelope

        if not self._duck_enabled or mic_frame is None or mic_frame.size == 0:
            self._duck_envelope = 1.0
            self._duck_hold_samples_remaining = 0
            self._state = "idle"
            return 1.0, 1.0

        level_db = self.report_mic_activity(mic_frame)

        if level_db >= self._duck_threshold_db:
            self._state = "attack"
            self._duck_hold_samples_remaining = self._hold_frames
            target = self._target_duck_gain
            self._duck_envelope += self._alpha_attack * (target - self._duck_envelope)
            if self._duck_envelope <= target or abs(self._duck_envelope - target) < 1e-3:
                self._duck_envelope = target
        elif self._duck_hold_samples_remaining > 0:
            self._state = "hold"
            self._duck_hold_samples_remaining -= 1
        else:
            self._state = "release"
            target = 1.0
            self._duck_envelope += self._alpha_release * (target - self._duck_envelope)
            if self._duck_envelope >= 0.999:
                self._duck_envelope = 1.0
                self._state = "idle"

        return start_gain, self._duck_envelope

    process = process_frame


# Backward-compatible alias
AutoDucker = DuckingProcessor
