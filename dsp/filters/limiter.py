"""Zero-latency soft-knee peak limiter for overload protection."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from dsp.native_kernel_filter import NativeKernelFilter


@dataclass(frozen=True)
class LimiterParams:
    threshold: float
    release_ms: float
    release: float


def _create_limiter_params(threshold: float, release_ms: float, sample_rate: int) -> LimiterParams:
    threshold = max(0.1, min(float(threshold), 1.0))
    release_ms = max(1.0, float(release_ms))
    release = math.exp(-1.0 / max(1.0, release_ms * sample_rate / 1000.0))
    return LimiterParams(
        threshold=threshold,
        release_ms=release_ms,
        release=release,
    )


class SoftLimiter(NativeKernelFilter):
    filter_key: str = "limiter"

    def _create_params(self, settings: dict[str, Any]) -> LimiterParams:
        return _create_limiter_params(
            float(settings.get("threshold", 0.95)),
            float(settings.get("release_ms", 50.0)),
            self.sample_rate,
        )

    def _allocate_state(self) -> None:
        self._gain = np.ones(self.channels, dtype=np.float32)
        self._gain_ptr = self._gain.ctypes.data_as(self._FLOAT_PTR)

    def _reset_state(self) -> None:
        self._gain.fill(1.0)

    def _process_active(self, rt: Any, frame: np.ndarray, far_end_ref: np.ndarray | None = None) -> tuple[np.ndarray, float | None]:
        params = self._params
        matrix, mono = self._matrix(frame)
        rt.limiter_process(
            matrix.ctypes.data_as(self._FLOAT_PTR),
            self._output_ptr,
            self._gain_ptr,
            self.frame_samples,
            self.channels,
            params.threshold,
            params.release,
        )
        return self._result(mono), None
