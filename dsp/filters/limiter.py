"""Preallocated soft-knee output limiter."""
from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np
from numba import njit

from dsp.base_filter import PreallocatedFrameFilter


@dataclass(frozen=True)
class LimiterParams:
    enabled: bool
    threshold: float
    release_ms: float
    release: float


def _create_limiter_params(enabled: bool, raw_threshold: float, release_ms: float, sample_rate: int) -> LimiterParams:
    threshold = max(0.01, min(float(raw_threshold), 0.999))
    release_ms = float(release_ms)
    release = math.exp(-1.0 / max(1.0, release_ms * sample_rate / 1000.0))

    return LimiterParams(
        enabled=enabled,
        threshold=threshold,
        release_ms=release_ms,
        release=release,
    )


@njit(fastmath=True, cache=True)
def _limiter_frame(matrix, output, gain, threshold, release):
    rows = matrix.shape[0]
    channels = matrix.shape[1]
    for index in range(rows):
        for channel in range(channels):
            sample = matrix[index, channel]
            magnitude = abs(sample)
            if magnitude <= threshold:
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
        super().__init__(frame_samples, channels)
        self.sample_rate = sample_rate
        self._gain = np.ones(channels, dtype=np.float32)
        self._params = _create_limiter_params(settings["enabled"], settings["threshold"], settings["release_ms"], sample_rate)
        if self.enabled:
            self.trigger_prepare()

    @property
    def enabled(self) -> bool:
        return self._params.enabled

    def configure(self, path: str, value) -> None:
        params = self._params
        enabled = params.enabled
        threshold = params.threshold
        release_ms = params.release_ms

        if path == "":
            if isinstance(value, dict) and "dsp" in value and "limiter" in value["dsp"]:
                lim = value["dsp"]["limiter"]
                enabled = lim.get("enabled", enabled)
                threshold = lim.get("threshold", threshold)
                release_ms = lim.get("release_ms", release_ms)
        elif path == "dsp.limiter.enabled":
            enabled = value
        elif path == "dsp.limiter.threshold":
            threshold = value
        elif path == "dsp.limiter.release_ms":
            release_ms = value
        else:
            return

        new_params = _create_limiter_params(enabled, threshold, release_ms, self.sample_rate)
        if new_params.enabled != params.enabled:
            if new_params.enabled:
                self._reset_pending = True
        if new_params.enabled and not self.is_ready:
            self.trigger_prepare()
        self._params = new_params

    def _prepare(self) -> None:
        """Compile Numba JIT kernel ahead of time with zeroed buffers."""
        dummy = np.zeros((self.frame_samples, self.channels), dtype=np.float32)
        _limiter_frame(
            dummy,
            self._output,
            self._gain,
            np.float32(self._params.threshold),
            np.float32(self._params.release),
        )
        self.reset()

    def process(self, frame, far_end_ref=None):
        if self._reset_pending and self.is_ready:
            self._reset_pending = False
            self.reset()
        params = self._params
        matrix, mono = self._matrix(frame)
        if not params.enabled or not self.is_ready:
            np.copyto(self._output, matrix)
            return self._result(mono, sanitize=False), 0.0
        _limiter_frame(
            matrix,
            self._output,
            self._gain,
            np.float32(params.threshold),
            np.float32(params.release),
        )
        return self._result(mono), 0.0

    def reset(self) -> None:
        self._gain.fill(1.0)
