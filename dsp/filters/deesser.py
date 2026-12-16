"""Frequency-selective dynamic de-esser with RBJ band-pass sidechain."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from dsp.native_kernel_filter import NativeKernelFilter


@dataclass(frozen=True)
class DeEsserParams:
    low_hz: float
    high_hz: float
    threshold_db: float
    ratio: float
    attack_ms: float
    release_ms: float
    b0: float
    b2: float
    a1: float
    a2: float
    threshold: float
    ratio_exponent: float
    attack: float
    release: float
    env_coeff: float


def _create_deesser_params(settings: dict[str, Any], sample_rate: int) -> DeEsserParams:
    low_hz = float(settings.get("low_hz", 5000.0))
    high_hz = float(settings.get("high_hz", 8000.0))
    threshold_db = float(settings.get("threshold_db", -15.0))
    ratio = float(settings.get("ratio", 4.0))
    attack_ms = float(settings.get("attack_ms", 1.0))
    release_ms = float(settings.get("release_ms", 20.0))

    safe_low = max(100.0, low_hz)
    safe_high = max(high_hz, safe_low + 10.0)
    center_hz = math.sqrt(safe_low * safe_high)
    center_hz = min(center_hz, sample_rate * 0.45)
    bandwidth_octaves = math.log2(safe_high / safe_low)

    omega = 2.0 * math.pi * center_hz / sample_rate
    sn = math.sin(omega)
    cs = math.cos(omega)
    alpha = sn * math.sinh(math.log(2.0) * 0.5 * bandwidth_octaves * omega / sn) if sn != 0.0 else 0.0

    b0 = alpha
    b2 = -alpha
    a0 = 1.0 + alpha
    a1 = -2.0 * cs
    a2 = 1.0 - alpha

    scale = 1.0 / a0 if a0 != 0.0 else 1.0
    b0_norm = b0 * scale
    b2_norm = b2 * scale
    a1_norm = a1 * scale
    a2_norm = a2 * scale

    threshold = 10.0 ** (threshold_db / 20.0)
    ratio_exponent = 1.0 - (1.0 / max(1.0, ratio))
    attack = math.exp(-1.0 / max(1.0, attack_ms * sample_rate / 1000.0))
    release = math.exp(-1.0 / max(1.0, release_ms * sample_rate / 1000.0))
    env_coeff = math.exp(-1.0 / max(1.0, 5.0 * sample_rate / 1000.0))

    return DeEsserParams(
        low_hz=low_hz,
        high_hz=high_hz,
        threshold_db=threshold_db,
        ratio=ratio,
        attack_ms=attack_ms,
        release_ms=release_ms,
        b0=b0_norm,
        b2=b2_norm,
        a1=a1_norm,
        a2=a2_norm,
        threshold=threshold,
        ratio_exponent=ratio_exponent,
        attack=attack,
        release=release,
        env_coeff=env_coeff,
    )


class DeEsser(NativeKernelFilter):
    filter_key: str = "deesser"

    def _create_params(self, settings: dict[str, Any]) -> DeEsserParams:
        return _create_deesser_params(settings, self.sample_rate)

    def _allocate_state(self) -> None:
        self._z1 = np.zeros(self.channels, dtype=np.float32)
        self._z2 = np.zeros(self.channels, dtype=np.float32)
        self._band_power = np.zeros(self.channels, dtype=np.float32)
        self._gain = np.ones(self.channels, dtype=np.float32)
        self._z1_ptr = self._z1.ctypes.data_as(self._FLOAT_PTR)
        self._z2_ptr = self._z2.ctypes.data_as(self._FLOAT_PTR)
        self._bp_ptr = self._band_power.ctypes.data_as(self._FLOAT_PTR)
        self._gain_ptr = self._gain.ctypes.data_as(self._FLOAT_PTR)

    def _reset_state(self) -> None:
        self._z1.fill(0.0)
        self._z2.fill(0.0)
        self._band_power.fill(0.0)
        self._gain.fill(1.0)

    def _process_active(self, rt: Any, frame: np.ndarray, far_end_ref: np.ndarray | None = None) -> tuple[np.ndarray, float | None]:
        params = self._params
        matrix, mono = self._matrix(frame)
        rt.deesser_process(
            matrix.ctypes.data_as(self._FLOAT_PTR),
            self._output_ptr,
            self._z1_ptr,
            self._z2_ptr,
            self._bp_ptr,
            self._gain_ptr,
            self.frame_samples,
            self.channels,
            params.b0,
            params.b2,
            params.a1,
            params.a2,
            params.threshold,
            params.ratio_exponent,
            params.attack,
            params.release,
            params.env_coeff,
        )
        return self._result(mono), None
