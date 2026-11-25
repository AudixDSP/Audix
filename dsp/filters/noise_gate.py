"""Stateful downward expander (noise gate) with hysteresis and hold times."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
from numba import njit

from dsp.numba_filter import NumbaFilter


@dataclass(frozen=True)
class NoiseGateParams:
    enabled: bool
    threshold_db: float
    floor_db: float
    attack_ms: float
    hold_ms: float
    release_ms: float
    threshold: float
    floor_gain: float
    attack: float
    release: float
    hold_samples: int
    rms_coeff: float


def _create_noise_gate_params(enabled: bool, settings: dict, sample_rate: int) -> NoiseGateParams:
    threshold_db = float(settings["threshold_db"])
    floor_db = float(settings["floor_db"])
    attack_ms = float(settings["attack_ms"])
    hold_ms = float(settings["hold_ms"])
    release_ms = float(settings["release_ms"])

    threshold = 10.0 ** (threshold_db / 20.0)
    floor_gain = 10.0 ** (floor_db / 20.0)
    attack = math.exp(-1.0 / max(1.0, attack_ms * sample_rate / 1000.0))
    release = math.exp(-1.0 / max(1.0, release_ms * sample_rate / 1000.0))
    hold_samples = int(hold_ms * sample_rate / 1000.0)
    rms_coeff = math.exp(-1.0 / max(1.0, 5.0 * sample_rate / 1000.0))

    return NoiseGateParams(
        enabled=enabled,
        threshold_db=threshold_db,
        floor_db=floor_db,
        attack_ms=attack_ms,
        hold_ms=hold_ms,
        release_ms=release_ms,
        threshold=threshold,
        floor_gain=floor_gain,
        attack=attack,
        release=release,
        hold_samples=hold_samples,
        rms_coeff=rms_coeff,
    )


@njit(cache=True, nogil=True)
def _noise_gate_frame(matrix, output, gain, hold, rms_squared, threshold, floor_gain, attack, release, hold_samples, rms_coeff):
    rows = matrix.shape[0]
    channels = matrix.shape[1]
    for index in range(rows):
        for channel in range(channels):
            sample = matrix[index, channel]
            if not math.isfinite(sample):
                sample = 0.0
            rms_squared[channel] = rms_coeff * rms_squared[channel] + (1.0 - rms_coeff) * (sample * sample)
            rms = math.sqrt(max(0.0, rms_squared[channel]))
            if rms >= threshold:
                hold[channel] = hold_samples
                target = 1.0
                coefficient = attack
            elif hold[channel] > 0:
                hold[channel] -= 1
                target = 1.0
                coefficient = attack
            else:
                target = floor_gain
                coefficient = release
            gain[channel] = target + coefficient * (gain[channel] - target)
            output[index, channel] = sample * gain[channel]


class SmartNoiseGate(NumbaFilter):
    filter_key: str = "noise_gate"

    def _create_params(self, settings: dict[str, Any]) -> NoiseGateParams:
        return _create_noise_gate_params(self.enabled, settings, self.sample_rate)

    def _allocate_state(self) -> None:
        self._gain = np.zeros(self.channels, dtype=np.float32)
        self._hold = np.zeros(self.channels, dtype=np.int32)
        self._rms_squared = np.zeros(self.channels, dtype=np.float32)

    def _reset_state(self) -> None:
        self._rms_squared.fill(0.0)
        self._gain.fill(self._params.floor_gain)
        self._hold.fill(0)

    def _compile_kernel(self) -> None:
        scratch_in = np.zeros((self.frame_samples, self.channels), dtype=np.float32)
        scratch_out = np.zeros((self.frame_samples, self.channels), dtype=np.float32)
        scratch_gain = np.zeros(self.channels, dtype=np.float32)
        scratch_gain.fill(self._params.floor_gain)
        scratch_hold = np.zeros(self.channels, dtype=np.int32)
        scratch_rms = np.zeros(self.channels, dtype=np.float32)
        _noise_gate_frame(
            scratch_in,
            scratch_out,
            scratch_gain,
            scratch_hold,
            scratch_rms,
            np.float32(self._params.threshold),
            np.float32(self._params.floor_gain),
            np.float32(self._params.attack),
            np.float32(self._params.release),
            np.int32(self._params.hold_samples),
            np.float32(self._params.rms_coeff),
        )

    def _process_active(self, rt: Any, frame: np.ndarray, far_end_ref: Optional[np.ndarray] = None) -> tuple[np.ndarray, Optional[float]]:
        params = self._params
        matrix, mono = self._matrix(frame)
        _noise_gate_frame(
            matrix,
            self._output,
            self._gain,
            self._hold,
            self._rms_squared,
            np.float32(params.threshold),
            np.float32(params.floor_gain),
            np.float32(params.attack),
            np.float32(params.release),
            np.int32(params.hold_samples),
            np.float32(params.rms_coeff),
        )
        return self._result(mono), 0.0
