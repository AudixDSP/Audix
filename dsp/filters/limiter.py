"""Preallocated soft-knee output limiter."""
from __future__ import annotations

import math
import numpy as np
from numba import njit

from dsp.base_filter import PreallocatedFrameFilter


@njit(fastmath=True, cache=True)
def _limiter_frame(matrix, output, gain, threshold, release):
    rows = matrix.shape[0]
    channels = matrix.shape[1]
    for index in range(rows):
        for channel in range(channels):
            sample = matrix[index, channel]
            magnitude = abs(sample)
            if magnitude <= threshold or threshold >= 1.0:
                target = 1.0
            else:
                knee = threshold + (1.0 - threshold) * math.tanh((magnitude - threshold) / (1.0 - threshold))
                target = knee / magnitude
            if target < gain[channel]:
                gain[channel] = target
            else:
                gain[channel] = target + release * (gain[channel] - target)
            output[index, channel] = sample * gain[channel]


class SoftLimiter(PreallocatedFrameFilter):
    def __init__(self, frame_samples, channels, sample_rate, settings) -> None:
        super().__init__(frame_samples, channels, settings["enabled"])
        self.sample_rate = sample_rate
        self._gain = np.ones(channels, dtype=np.float32)
        self._set_threshold(settings["threshold"])
        self._set_release(settings["release_ms"])

    def _set_threshold(self, threshold: float) -> None:
        self.threshold = max(0.01, min(float(threshold), 0.999))

    def _set_release(self, release_ms: float) -> None:
        self.release_ms = float(release_ms)
        self._release = math.exp(-1.0 / max(1.0, self.release_ms * self.sample_rate / 1000.0))

    def on_config_changed(self, path: str, value) -> None:
        if path == "":
            if isinstance(value, dict) and "dsp" in value and "limiter" in value["dsp"]:
                lim = value["dsp"]["limiter"]
                self.enabled = lim.get("enabled", self.enabled)
                self._set_threshold(lim.get("threshold", self.threshold))
                self._set_release(lim.get("release_ms", self.release_ms))
            return
        if path == "dsp.limiter.enabled":
            self.enabled = value
        elif path == "dsp.limiter.threshold":
            self._set_threshold(value)
        elif path == "dsp.limiter.release_ms":
            self._set_release(value)

    def process(self, frame, far_end_ref=None):
        matrix, mono = self._matrix(frame)
        if not self.enabled:
            np.copyto(self._output, matrix)
            return self._result(mono), 0.0
        _limiter_frame(
            matrix,
            self._output,
            self._gain,
            np.float32(self.threshold),
            np.float32(self._release),
        )
        return self._result(mono), 0.0

    def reset_state(self) -> None:
        self._gain.fill(1.0)
