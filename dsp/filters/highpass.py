"""Stateful RBJ high-pass biquad with independent channel histories."""
from __future__ import annotations

import math
import numpy as np
from numba import njit

from dsp.base_filter import PreallocatedFrameFilter


@njit(fastmath=True, cache=True)
def _highpass_frame(matrix, output, z1, z2, b0, b1, b2, a1, a2):
    rows = matrix.shape[0]
    channels = matrix.shape[1]
    for index in range(rows):
        for channel in range(channels):
            sample = matrix[index, channel]
            output_sample = b0 * sample + z1[channel]
            z1[channel] = b1 * sample - a1 * output_sample + z2[channel]
            z2[channel] = b2 * sample - a2 * output_sample
            output[index, channel] = output_sample


class HighPassFilter(PreallocatedFrameFilter):
    def __init__(self, frame_samples, channels, sample_rate, settings) -> None:
        super().__init__(frame_samples, channels, settings["enabled"])
        self.sample_rate = sample_rate
        self._z1 = np.zeros(channels, dtype=np.float32)
        self._z2 = np.zeros(channels, dtype=np.float32)
        self._set_coefficients(settings["cutoff_hz"], settings["q"])

    def _set_coefficients(self, cutoff_hz: float, q: float) -> None:
        cutoff_hz = max(10.0, min(float(cutoff_hz), self.sample_rate * 0.49))
        q = max(0.1, min(float(q), 10.0))
        omega = 2.0 * math.pi * cutoff_hz / self.sample_rate
        alpha = math.sin(omega) / (2.0 * q)
        cosine = math.cos(omega)
        scale = 1.0 / (1.0 + alpha)
        self._b0, self._b1, self._b2 = ((1.0 + cosine) * 0.5 * scale, -(1.0 + cosine) * scale, (1.0 + cosine) * 0.5 * scale)
        self._a1, self._a2 = -2.0 * cosine * scale, (1.0 - alpha) * scale
        self.cutoff_hz, self.q = cutoff_hz, q

    def on_config_changed(self, path: str, value) -> None:
        if path == "":
            if isinstance(value, dict) and "dsp" in value and "highpass" in value["dsp"]:
                hp = value["dsp"]["highpass"]
                self.enabled = hp.get("enabled", self.enabled)
                self._set_coefficients(hp.get("cutoff_hz", self.cutoff_hz), hp.get("q", self.q))
            return
        if path == "dsp.highpass.enabled": self.enabled = value
        elif path == "dsp.highpass.cutoff_hz": self._set_coefficients(value, self.q)
        elif path == "dsp.highpass.q": self._set_coefficients(self.cutoff_hz, value)

    def process(self, frame, far_end_ref=None):
        matrix, mono = self._matrix(frame)
        if not self.enabled:
            np.copyto(self._output, matrix)
            return self._result(mono), 0.0
        _highpass_frame(
            matrix,
            self._output,
            self._z1,
            self._z2,
            np.float32(self._b0),
            np.float32(self._b1),
            np.float32(self._b2),
            np.float32(self._a1),
            np.float32(self._a2),
        )
        return self._result(mono), 0.0

    def reset_state(self) -> None:
        self._z1.fill(0.0)
        self._z2.fill(0.0)
