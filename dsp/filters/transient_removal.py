"""Fast peak-to-RMS transient suppressor for mechanical impacts."""
from __future__ import annotations

import math
import numpy as np
from dsp.base_filter import PreallocatedFrameFilter


class TransientRemoval(PreallocatedFrameFilter):
    def __init__(self, frame_samples, channels, sample_rate, settings) -> None:
        super().__init__(frame_samples, channels, settings["enabled"])
        self.sample_rate = sample_rate
        self._rms_squared = np.zeros(channels, dtype=np.float32)
        self._gain = np.ones(channels, dtype=np.float32)
        self._configure(settings)

    def _configure(self, settings) -> None:
        self.attack_ms, self.release_ms, self.threshold_ratio, self.rms_window_ms, self.max_attenuation_db = (settings["attack_ms"], settings["release_ms"], settings["threshold_ratio"], settings["rms_window_ms"], settings["max_attenuation_db"])
        self._attack = math.exp(-1.0 / max(1.0, self.attack_ms * self.sample_rate / 1000.0))
        self._release = math.exp(-1.0 / max(1.0, self.release_ms * self.sample_rate / 1000.0))
        self._rms_response = math.exp(-1.0 / max(1.0, self.rms_window_ms * self.sample_rate / 1000.0))
        self._minimum_gain = 10.0 ** (-self.max_attenuation_db / 20.0)

    def on_config_changed(self, path, value) -> None:
        if path == "":
            if isinstance(value, dict) and "dsp" in value and "transient_removal" in value["dsp"]:
                tr = value["dsp"]["transient_removal"]
                self.enabled = tr.get("enabled", self.enabled)
                self._configure(tr)
            return
        if path == "dsp.transient_removal.enabled": self.enabled = value; return
        if path.startswith("dsp.transient_removal."):
            settings = {key: getattr(self, key) for key in ("attack_ms", "release_ms", "threshold_ratio", "rms_window_ms", "max_attenuation_db")}
            settings[path.rsplit(".", 1)[1]] = value; self._configure(settings)

    def process(self, frame, far_end_ref=None):
        matrix, mono = self._matrix(frame)
        if not self.enabled:
            np.copyto(self._output, matrix); return self._result(mono), 0.0
        for index in range(self.frame_samples):
            for channel in range(self.channels):
                sample = matrix[index, channel]
                self._rms_squared[channel] = self._rms_response * self._rms_squared[channel] + (1.0 - self._rms_response) * sample * sample
                rms = math.sqrt(max(0.0, float(self._rms_squared[channel])))
                desired = max(self._minimum_gain, min(1.0, self.threshold_ratio * rms / abs(sample))) if abs(sample) > 1e-8 else 1.0
                coefficient = self._attack if desired < self._gain[channel] else self._release
                self._gain[channel] = desired + coefficient * (self._gain[channel] - desired)
                self._output[index, channel] = sample * self._gain[channel]
        return self._result(mono), 0.0
