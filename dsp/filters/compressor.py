"""RMS compressor with independent per-channel detector and gain states."""
from __future__ import annotations

import math
import numpy as np
from dsp.base_filter import PreallocatedFrameFilter


class Compressor(PreallocatedFrameFilter):
    def __init__(self, frame_samples, channels, sample_rate, settings) -> None:
        super().__init__(frame_samples, channels, settings["enabled"])
        self.sample_rate = sample_rate
        self._rms_squared = np.zeros(channels, dtype=np.float32)
        self._gain = np.ones(channels, dtype=np.float32)
        self._configure(settings)

    def _configure(self, settings) -> None:
        self.threshold_db = float(settings["threshold_db"])
        self.ratio = max(1.0, float(settings["ratio"]))
        self.knee_width_db = max(0.1, float(settings["knee_width_db"]))
        self.makeup_gain_db = float(settings["makeup_gain_db"])
        self.attack_ms = float(settings["attack_ms"])
        self.release_ms = float(settings["release_ms"])
        self.rms_window_ms = float(settings["rms_window_ms"])

        self._threshold = 10.0 ** (self.threshold_db / 20.0)
        self._attack = math.exp(-1.0 / max(1.0, self.attack_ms * self.sample_rate / 1000.0))
        self._release = math.exp(-1.0 / max(1.0, self.release_ms * self.sample_rate / 1000.0))
        self._compression_slope = 1.0 - 1.0 / self.ratio
        self._knee_half = self.knee_width_db * 0.5
        self._makeup_gain = 10.0 ** (self.makeup_gain_db / 20.0)
        self._rms_response = math.exp(-1.0 / max(1.0, self.rms_window_ms * self.sample_rate / 1000.0))

    def on_config_changed(self, path, value) -> None:
        if path == "":
            if isinstance(value, dict) and "dsp" in value and "compressor" in value["dsp"]:
                comp = value["dsp"]["compressor"]
                self.enabled = comp.get("enabled", self.enabled)
                self._configure(comp)
            return
        if path == "dsp.compressor.enabled": self.enabled = value; return
        if path.startswith("dsp.compressor."):
            settings = {key: getattr(self, key) for key in ("threshold_db", "ratio", "knee_width_db", "makeup_gain_db", "attack_ms", "release_ms", "rms_window_ms")}
            settings[path.rsplit(".", 1)[1]] = value
            self._configure(settings)

    def process(self, frame, far_end_ref=None):
        matrix, mono = self._matrix(frame)
        if not self.enabled:
            np.copyto(self._output, matrix); return self._result(mono), 0.0
        for index in range(self.frame_samples):
            for channel in range(self.channels):
                sample = matrix[index, channel]
                self._rms_squared[channel] = self._rms_response * self._rms_squared[channel] + (1.0 - self._rms_response) * sample * sample
                level = math.sqrt(max(0.0, float(self._rms_squared[channel])))
                level_db = 20.0 * math.log10(max(level, 1e-12))
                over_db = level_db - self.threshold_db
                if over_db <= -self._knee_half:
                    reduction_db = 0.0
                elif over_db >= self._knee_half:
                    reduction_db = over_db * self._compression_slope
                else:
                    knee_position = over_db + self._knee_half
                    reduction_db = (knee_position * knee_position / (2.0 * self.knee_width_db)) * self._compression_slope
                desired = self._makeup_gain * (10.0 ** (-reduction_db / 20.0))
                coefficient = self._attack if desired < self._gain[channel] else self._release
                self._gain[channel] = desired + coefficient * (self._gain[channel] - desired)
                self._output[index, channel] = sample * self._gain[channel]
        return self._result(mono), 0.0
