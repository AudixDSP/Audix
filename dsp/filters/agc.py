"""Slow RMS automatic gain control."""
from __future__ import annotations

import math
import numpy as np
from dsp.base_filter import PreallocatedFrameFilter


class AutoGainControl(PreallocatedFrameFilter):
    def __init__(self, frame_samples, channels, sample_rate, settings) -> None:
        super().__init__(frame_samples, channels, settings["enabled"])
        self.sample_rate = sample_rate
        self._rms_squared = np.zeros(channels, dtype=np.float32)
        self._gain = np.ones(channels, dtype=np.float32)
        self._configure(settings)

    def _configure(self, settings) -> None:
        self.target_db, self.max_gain_db, self.window_ms = (settings["target_db"], settings["max_gain_db"], settings["window_ms"])
        self._target = 10.0 ** (self.target_db / 20.0)
        self._max_gain = 10.0 ** (self.max_gain_db / 20.0)
        self._response = math.exp(-1.0 / max(1.0, self.window_ms * self.sample_rate / 1000.0))

    def on_config_changed(self, path, value) -> None:
        if path == "":
            if isinstance(value, dict) and "dsp" in value and "agc" in value["dsp"]:
                agc = value["dsp"]["agc"]
                self.enabled = agc.get("enabled", self.enabled)
                self._configure(agc)
            return
        if path == "dsp.agc.enabled": self.enabled = value; return
        if path.startswith("dsp.agc."):
            settings = {key: getattr(self, key) for key in ("target_db", "max_gain_db", "window_ms")}
            settings[path.rsplit(".", 1)[1]] = value
            self._configure(settings)

    def process(self, frame, far_end_ref=None):
        matrix, mono = self._matrix(frame)
        if not self.enabled:
            np.copyto(self._output, matrix); return self._result(mono), 0.0
        for index in range(self.frame_samples):
            for channel in range(self.channels):
                sample = matrix[index, channel]
                self._rms_squared[channel] = self._response * self._rms_squared[channel] + (1.0 - self._response) * sample * sample
                level = math.sqrt(max(0.0, float(self._rms_squared[channel])))
                desired = min(self._max_gain, self._target / level) if level > 1e-8 else self._max_gain
                self._gain[channel] = desired + self._response * (self._gain[channel] - desired)
                self._output[index, channel] = sample * self._gain[channel]
        return self._result(mono), 0.0
