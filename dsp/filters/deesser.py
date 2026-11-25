"""Frequency-selective dynamic de-esser with RBJ band-pass sidechain."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
from numba import njit

from dsp.numba_filter import NumbaFilter


@dataclass(frozen=True)
class DeEsserParams:
    enabled: bool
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


def _create_deesser_params(enabled: bool, settings: dict, sample_rate: int) -> DeEsserParams:
    low_hz = float(settings["low_hz"])
    high_hz = float(settings["high_hz"])
    threshold_db = float(settings["threshold_db"])
    ratio = float(settings["ratio"])
    attack_ms = float(settings["attack_ms"])
    release_ms = float(settings["release_ms"])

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
        enabled=enabled,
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


@njit(cache=True, nogil=True)
def _deesser_frame(matrix, output, z1, z2, band_power, gain, b0, b2, a1, a2, threshold, ratio_exponent, attack, release, env_coeff):
    rows = matrix.shape[0]
    channels = matrix.shape[1]
    for index in range(rows):
        for channel in range(channels):
            sample = matrix[index, channel]
            if not math.isfinite(sample):
                sample = 0.0
            band_sample = b0 * sample + z1[channel]
            z1[channel] = -a1 * band_sample + z2[channel]
            z2[channel] = b2 * sample - a2 * band_sample

            band_power[channel] = env_coeff * band_power[channel] + (1.0 - env_coeff) * (band_sample * band_sample)
            level = math.sqrt(max(0.0, band_power[channel]))

            if level > threshold:
                desired = (threshold / level) ** ratio_exponent
            else:
                desired = 1.0

            coefficient = attack if desired < gain[channel] else release
            gain[channel] = desired + coefficient * (gain[channel] - desired)
            output[index, channel] = sample * gain[channel]


class DeEsser(NumbaFilter):
    filter_key: str = "deesser"

    def _create_params(self, settings: dict[str, Any]) -> DeEsserParams:
        return _create_deesser_params(self.enabled, settings, self.sample_rate)

    def _allocate_state(self) -> None:
        self._z1 = np.zeros(self.channels, dtype=np.float32)
        self._z2 = np.zeros(self.channels, dtype=np.float32)
        self._band_power = np.zeros(self.channels, dtype=np.float32)
        self._gain = np.ones(self.channels, dtype=np.float32)

    def _reset_state(self) -> None:
        self._z1.fill(0.0)
        self._z2.fill(0.0)
        self._band_power.fill(0.0)
        self._gain.fill(1.0)

    def _compile_kernel(self) -> None:
        scratch_in = np.zeros((self.frame_samples, self.channels), dtype=np.float32)
        scratch_out = np.zeros((self.frame_samples, self.channels), dtype=np.float32)
        scratch_z1 = np.zeros(self.channels, dtype=np.float32)
        scratch_z2 = np.zeros(self.channels, dtype=np.float32)
        scratch_bp = np.zeros(self.channels, dtype=np.float32)
        scratch_gain = np.ones(self.channels, dtype=np.float32)
        _deesser_frame(
            scratch_in,
            scratch_out,
            scratch_z1,
            scratch_z2,
            scratch_bp,
            scratch_gain,
            np.float32(self._params.b0),
            np.float32(self._params.b2),
            np.float32(self._params.a1),
            np.float32(self._params.a2),
            np.float32(self._params.threshold),
            np.float32(self._params.ratio_exponent),
            np.float32(self._params.attack),
            np.float32(self._params.release),
            np.float32(self._params.env_coeff),
        )

    def _process_active(self, rt: Any, frame: np.ndarray, far_end_ref: Optional[np.ndarray] = None) -> tuple[np.ndarray, Optional[float]]:
        params = self._params
        matrix, mono = self._matrix(frame)
        _deesser_frame(
            matrix,
            self._output,
            self._z1,
            self._z2,
            self._band_power,
            self._gain,
            np.float32(params.b0),
            np.float32(params.b2),
            np.float32(params.a1),
            np.float32(params.a2),
            np.float32(params.threshold),
            np.float32(params.ratio_exponent),
            np.float32(params.attack),
            np.float32(params.release),
            np.float32(params.env_coeff),
        )
        return self._result(mono), 0.0
