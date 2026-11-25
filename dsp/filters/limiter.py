"""Zero-latency soft-knee peak limiter for overload protection."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
from numba import njit

from dsp.numba_filter import NumbaFilter


@dataclass(frozen=True)
class LimiterParams:
    enabled: bool
    threshold: float
    release_ms: float
    release: float


def _create_limiter_params(enabled: bool, threshold: float, release_ms: float, sample_rate: int) -> LimiterParams:
    threshold = max(0.1, min(float(threshold), 1.0))
    release_ms = max(1.0, float(release_ms))
    release = math.exp(-1.0 / max(1.0, release_ms * sample_rate / 1000.0))
    return LimiterParams(
        enabled=enabled,
        threshold=threshold,
        release_ms=release_ms,
        release=release,
    )


@njit(cache=True, nogil=True)
def _limiter_frame(matrix, output, gain, threshold, release):
    rows = matrix.shape[0]
    channels = matrix.shape[1]
    for index in range(rows):
        for channel in range(channels):
            sample = matrix[index, channel]
            if not math.isfinite(sample):
                sample = 0.0
            if sample >= 0.0:
                sample_abs = sample
            else:
                sample_abs = -sample
            if sample_abs > threshold:
                desired = threshold / sample_abs
            else:
                desired = 1.0
            if desired < gain[channel]:
                gain[channel] = desired
            else:
                gain[channel] = desired + release * (gain[channel] - desired)
            output[index, channel] = sample * gain[channel]


class SoftLimiter(NumbaFilter):
    filter_key: str = "limiter"

    def _create_params(self, settings: dict[str, Any]) -> LimiterParams:
        return _create_limiter_params(
            self.enabled,
            float(settings["threshold"]),
            float(settings["release_ms"]),
            self.sample_rate,
        )

    def _allocate_state(self) -> None:
        self._gain = np.ones(self.channels, dtype=np.float32)

    def _reset_state(self) -> None:
        self._gain.fill(1.0)

    def _compile_kernel(self) -> None:
        scratch_in = np.zeros((self.frame_samples, self.channels), dtype=np.float32)
        scratch_out = np.zeros((self.frame_samples, self.channels), dtype=np.float32)
        scratch_gain = np.ones(self.channels, dtype=np.float32)
        _limiter_frame(
            scratch_in,
            scratch_out,
            scratch_gain,
            np.float32(self._params.threshold),
            np.float32(self._params.release),
        )

    def _process_active(self, rt: Any, frame: np.ndarray, far_end_ref: Optional[np.ndarray] = None) -> tuple[np.ndarray, Optional[float]]:
        params = self._params
        matrix, mono = self._matrix(frame)
        _limiter_frame(
            matrix,
            self._output,
            self._gain,
            np.float32(params.threshold),
            np.float32(params.release),
        )
        return self._result(mono), 0.0
