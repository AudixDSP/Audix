"""Stateful RBJ high-pass biquad with independent channel histories."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
from numba import njit

from dsp.numba_filter import NumbaFilter


@dataclass(frozen=True)
class HighPassParams:
    enabled: bool
    cutoff_hz: float
    q: float
    b0: float
    b1: float
    b2: float
    a1: float
    a2: float


def _create_highpass_params(enabled: bool, cutoff_hz: float, q: float, sample_rate: int) -> HighPassParams:
    cutoff_hz = max(10.0, min(float(cutoff_hz), sample_rate * 0.49))
    q = max(0.1, min(float(q), 10.0))
    omega = 2.0 * math.pi * cutoff_hz / sample_rate
    alpha = math.sin(omega) / (2.0 * q)
    cosine = math.cos(omega)
    scale = 1.0 / (1.0 + alpha)
    b0, b1, b2 = ((1.0 + cosine) * 0.5 * scale, -(1.0 + cosine) * scale, (1.0 + cosine) * 0.5 * scale)
    a1, a2 = -2.0 * cosine * scale, (1.0 - alpha) * scale
    return HighPassParams(
        enabled=enabled,
        cutoff_hz=cutoff_hz,
        q=q,
        b0=b0,
        b1=b1,
        b2=b2,
        a1=a1,
        a2=a2,
    )


@njit(cache=True, nogil=True)
def _highpass_frame(matrix, output, z1, z2, b0, b1, b2, a1, a2):
    rows = matrix.shape[0]
    channels = matrix.shape[1]
    for index in range(rows):
        for channel in range(channels):
            sample = matrix[index, channel]
            if not math.isfinite(sample):
                sample = 0.0
            output_sample = b0 * sample + z1[channel]
            z1[channel] = b1 * sample - a1 * output_sample + z2[channel]
            z2[channel] = b2 * sample - a2 * output_sample
            output[index, channel] = output_sample


class HighPassFilter(NumbaFilter):
    filter_key: str = "highpass"

    def _create_params(self, settings: dict[str, Any]) -> HighPassParams:
        return _create_highpass_params(
            self.enabled,
            float(settings["cutoff_hz"]),
            float(settings["q"]),
            self.sample_rate,
        )

    def _allocate_state(self) -> None:
        self._z1 = np.zeros(self.channels, dtype=np.float32)
        self._z2 = np.zeros(self.channels, dtype=np.float32)

    def _reset_state(self) -> None:
        self._z1.fill(0.0)
        self._z2.fill(0.0)

    def _compile_kernel(self) -> None:
        scratch_in = np.zeros((self.frame_samples, self.channels), dtype=np.float32)
        scratch_out = np.zeros((self.frame_samples, self.channels), dtype=np.float32)
        scratch_z1 = np.zeros(self.channels, dtype=np.float32)
        scratch_z2 = np.zeros(self.channels, dtype=np.float32)
        _highpass_frame(
            scratch_in,
            scratch_out,
            scratch_z1,
            scratch_z2,
            np.float32(self._params.b0),
            np.float32(self._params.b1),
            np.float32(self._params.b2),
            np.float32(self._params.a1),
            np.float32(self._params.a2),
        )

    def _process_active(self, rt: Any, frame: np.ndarray, far_end_ref: Optional[np.ndarray] = None) -> tuple[np.ndarray, Optional[float]]:
        params = self._params
        matrix, mono = self._matrix(frame)
        _highpass_frame(
            matrix,
            self._output,
            self._z1,
            self._z2,
            np.float32(params.b0),
            np.float32(params.b1),
            np.float32(params.b2),
            np.float32(params.a1),
            np.float32(params.a2),
        )
        return self._result(mono), 0.0
