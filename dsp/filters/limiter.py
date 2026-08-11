"""Preallocated soft-knee output limiter."""
from __future__ import annotations

import math
import numpy as np

from dsp.base_filter import PreallocatedFrameFilter


class SoftLimiter(PreallocatedFrameFilter):
    def __init__(self, frame_samples, channels, sample_rate, settings) -> None:
        super().__init__(frame_samples, channels, settings["enabled"])
        self.sample_rate = sample_rate
        self._gain = np.ones(channels, dtype=np.float32)
        self._set_threshold(settings["threshold"])
        self._set_release(settings["release_ms"])

    def _set_threshold(self, threshold: float) -> None:
        if not 0.0 < threshold <= 1.0:
            raise ValueError("limiter.threshold must be in (0, 1].")
        self.threshold = threshold

    def _set_release(self, release_ms: float) -> None:
        self.release_ms = release_ms
        self._release = math.exp(-1.0 / max(1.0, release_ms * self.sample_rate / 1000.0))

    def on_config_changed(self, path, value) -> None:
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
        for index in range(self.frame_samples):
            for channel in range(self.channels):
                sample = matrix[index, channel]
                magnitude = abs(sample)
                if magnitude <= self.threshold or self.threshold >= 1.0:
                    target = 1.0
                else:
                    knee = self.threshold + (1.0 - self.threshold) * math.tanh(
                        (magnitude - self.threshold) / (1.0 - self.threshold)
                    )
                    target = knee / magnitude
                self._gain[channel] = target if target < self._gain[channel] else target + self._release * (self._gain[channel] - target)
                self._output[index, channel] = sample * self._gain[channel]
        return self._result(mono), 0.0
