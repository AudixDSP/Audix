"""Stateful RBJ high-pass biquad with independent channel histories."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from dsp.native_kernel_filter import NativeKernelFilter


@dataclass(frozen=True)
class HighPassParams:
    cutoff_hz: float
    q: float
    b0: float
    b1: float
    b2: float
    a1: float
    a2: float


def _create_highpass_params(cutoff_hz: float, q: float, sample_rate: int) -> HighPassParams:
    cutoff_hz = max(10.0, min(float(cutoff_hz), sample_rate * 0.49))
    q = max(0.1, min(float(q), 10.0))
    omega = 2.0 * math.pi * cutoff_hz / sample_rate
    alpha = math.sin(omega) / (2.0 * q)
    cosine = math.cos(omega)
    scale = 1.0 / (1.0 + alpha)
    b0, b1, b2 = ((1.0 + cosine) * 0.5 * scale, -(1.0 + cosine) * scale, (1.0 + cosine) * 0.5 * scale)
    a1, a2 = -2.0 * cosine * scale, (1.0 - alpha) * scale
    return HighPassParams(
        cutoff_hz=cutoff_hz,
        q=q,
        b0=b0,
        b1=b1,
        b2=b2,
        a1=a1,
        a2=a2,
    )


class HighPassFilter(NativeKernelFilter):
    filter_key: str = "highpass"

    def _create_params(self, settings: dict[str, Any]) -> HighPassParams:
        return _create_highpass_params(
            float(settings.get("cutoff_hz", 80.0)),
            float(settings.get("q", 0.707)),
            self.sample_rate,
        )

    def _allocate_state(self) -> None:
        self._z1 = np.zeros(self.channels, dtype=np.float32)
        self._z2 = np.zeros(self.channels, dtype=np.float32)
        self._z1_ptr = self._z1.ctypes.data_as(self._FLOAT_PTR)
        self._z2_ptr = self._z2.ctypes.data_as(self._FLOAT_PTR)

    def _reset_state(self) -> None:
        self._z1.fill(0.0)
        self._z2.fill(0.0)

    def _process_active(self, rt: Any, frame: np.ndarray, far_end_ref: np.ndarray | None = None) -> tuple[np.ndarray, float | None]:
        params = self._params
        matrix, mono = self._matrix(frame)
        rt.highpass_process(
            matrix.ctypes.data_as(self._FLOAT_PTR),
            self._output_ptr,
            self._z1_ptr,
            self._z2_ptr,
            self.frame_samples,
            self.channels,
            params.b0,
            params.b1,
            params.b2,
            params.a1,
            params.a2,
        )
        return self._result(mono), None
