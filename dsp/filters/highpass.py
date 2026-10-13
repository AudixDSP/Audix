"""Stateful RBJ high-pass biquad with independent channel histories."""
from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np
from numba import njit

from dsp.base_filter import PreallocatedFrameFilter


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
        super().__init__(frame_samples, channels)
        self.sample_rate = sample_rate
        self._z1 = np.zeros(channels, dtype=np.float32)
        self._z2 = np.zeros(channels, dtype=np.float32)
        self._params = _create_highpass_params(
            settings["enabled"], settings["cutoff_hz"], settings["q"], sample_rate
        )
        if self.enabled:
            self.trigger_prepare()

    @property
    def enabled(self) -> bool:
        return self._params.enabled

    def configure(self, path: str, value) -> None:
        params = self._params
        enabled = params.enabled
        cutoff_hz = params.cutoff_hz
        q = params.q

        if path == "":
            if isinstance(value, dict) and "dsp" in value and "highpass" in value["dsp"]:
                hp = value["dsp"]["highpass"]
                enabled = hp.get("enabled", enabled)
                cutoff_hz = hp.get("cutoff_hz", cutoff_hz)
                q = hp.get("q", q)
        elif path == "dsp.highpass.enabled":
            enabled = value
        elif path == "dsp.highpass.cutoff_hz":
            cutoff_hz = value
        elif path == "dsp.highpass.q":
            q = value
        else:
            return

        new_params = _create_highpass_params(enabled, cutoff_hz, q, self.sample_rate)
        if new_params.enabled != params.enabled:
            if new_params.enabled:
                self._reset_pending = True
        if new_params.enabled and not self.is_ready:
            self.trigger_prepare()
        self._params = new_params

    def _prepare(self) -> None:
        """Compile Numba JIT kernel ahead of time with zeroed buffers."""
        dummy = np.zeros((self.frame_samples, self.channels), dtype=np.float32)
        _highpass_frame(
            dummy,
            self._output,
            self._z1,
            self._z2,
            np.float32(self._params.b0),
            np.float32(self._params.b1),
            np.float32(self._params.b2),
            np.float32(self._params.a1),
            np.float32(self._params.a2),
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

    def reset(self) -> None:
        self._z1.fill(0.0)
        self._z2.fill(0.0)
