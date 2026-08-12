"""Slow RMS automatic gain control."""
from __future__ import annotations

import math
import numpy as np
from numba import njit
from dsp.base_filter import PreallocatedFrameFilter


@njit(fastmath=True, cache=True)
def _agc_frame(matrix, output, rms_squared, gain, target, max_gain, response):
    rows = matrix.shape[0]
    channels = matrix.shape[1]
    for index in range(rows):
        for channel in range(channels):
            sample = matrix[index, channel]
            rms_squared[channel] = response * rms_squared[channel] + (1.0 - response) * sample * sample
            level = math.sqrt(max(0.0, rms_squared[channel]))
            if level > 1e-8:
                desired = target / level
                if desired > max_gain:
                    desired = max_gain
            else:
                desired = max_gain
            gain[channel] = desired + response * (gain[channel] - desired)
            output[index, channel] = sample * gain[channel]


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
        _agc_frame(
            matrix,
            self._output,
            self._rms_squared,
            self._gain,
            np.float32(self._target),
            np.float32(self._max_gain),
            np.float32(self._response),
        )
        return self._result(mono), 0.0
