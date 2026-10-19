"""Zero-latency soft-knee peak limiter for overload protection."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Optional
import numpy as np
from numba import njit
from dsp.base_filter import PreallocatedFrameFilter

_COMPILED_KERNELS: set[tuple[str, int, int]] = set()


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


@njit(fastmath=True, cache=True, nogil=True)
def _limiter_frame(matrix, output, gain, threshold, release):
    rows = matrix.shape[0]
    channels = matrix.shape[1]
    for index in range(rows):
        for channel in range(channels):
            sample = matrix[index, channel]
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


class SoftLimiter(PreallocatedFrameFilter):
    filter_key: str = "limiter"
    is_prewarm: bool = False

    def __init__(self, frame_samples: int, channels: int, sample_rate: int, settings: dict) -> None:
        super().__init__(frame_samples, channels)
        self.sample_rate = sample_rate
        self._gain = np.ones(channels, dtype=np.float32)
        self.enabled = bool(settings.get("enabled", False))
        self._params = _create_limiter_params(
            self.enabled,
            settings.get("threshold", 0.9),
            settings.get("release_ms", 20.0),
            sample_rate,
        )
        if self.enabled:
            self.request_prepare()

    def _apply_parameters(self, params: dict[str, Any]) -> None:
        threshold = params.get("threshold", self._params.threshold)
        release_ms = params.get("release_ms", self._params.release_ms)
        self._params = _create_limiter_params(self.enabled, threshold, release_ms, self.sample_rate)

    def _build_runtime(self, gen: int) -> Any:
        """Compile Numba JIT kernel ahead of time on private scratch arrays."""
        key = ("limiter", self.frame_samples, self.channels)
        if key not in _COMPILED_KERNELS:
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
            _COMPILED_KERNELS.add(key)
        return True

    def _process_active(
        self, rt: Any, frame: np.ndarray, far_end_ref: Optional[np.ndarray] = None
    ) -> tuple[np.ndarray, Optional[float]]:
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

    def _handle_active_reset(self, rt: Any) -> None:
        self._gain.fill(1.0)

    def reset(self) -> None:
        super().reset()
        self._gain.fill(1.0)
