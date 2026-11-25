"""Speech-optimized automatic gain control with noise floor freeze."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
from numba import njit

from dsp.numba_filter import NumbaFilter


@dataclass(frozen=True)
class AGCParams:
    enabled: bool
    target_db: float
    max_gain_db: float
    attack_ms: float
    release_ms: float
    target: float
    max_gain: float
    attack: float
    release: float
    freeze_floor_db: float
    freeze_floor: float
    rms_coeff: float


def _create_agc_params(enabled: bool, settings: dict, sample_rate: int) -> AGCParams:
    target_db = float(settings["target_db"])
    max_gain_db = float(settings["max_gain_db"])
    attack_ms = float(settings["attack_ms"])
    release_ms = float(settings["release_ms"])

    target = 10.0 ** (target_db / 20.0)
    max_gain = 10.0 ** (max_gain_db / 20.0)
    attack = math.exp(-1.0 / max(1.0, attack_ms * sample_rate / 1000.0))
    release = math.exp(-1.0 / max(1.0, release_ms * sample_rate / 1000.0))
    rms_coeff = math.exp(-1.0 / max(1.0, 50.0 * sample_rate / 1000.0))
    floor_db = float(settings.get("freeze_floor_db", settings.get("noise_gate_floor_db", -65.0)))
    freeze_floor = 10.0 ** (floor_db / 20.0)

    return AGCParams(
        enabled=enabled,
        target_db=target_db,
        max_gain_db=max_gain_db,
        attack_ms=attack_ms,
        release_ms=release_ms,
        target=target,
        max_gain=max_gain,
        attack=attack,
        release=release,
        freeze_floor_db=floor_db,
        freeze_floor=freeze_floor,
        rms_coeff=rms_coeff,
    )


@njit(cache=True, nogil=True)
def _agc_frame(matrix, output, rms_squared, gain, target, max_gain, attack, release, freeze_floor, rms_coeff):
    rows = matrix.shape[0]
    channels = matrix.shape[1]
    for index in range(rows):
        for channel in range(channels):
            sample = matrix[index, channel]
            if not math.isfinite(sample):
                sample = 0.0
            rms_squared[channel] = rms_coeff * rms_squared[channel] + (1.0 - rms_coeff) * (sample * sample)
            rms = math.sqrt(max(0.0, rms_squared[channel]))
            if rms > freeze_floor:
                desired = min(max_gain, target / max(rms, 1e-6))
            else:
                desired = gain[channel]
            gain_coefficient = attack if desired < gain[channel] else release
            gain[channel] = desired + gain_coefficient * (gain[channel] - desired)
            output[index, channel] = sample * gain[channel]


class AutoGainControl(NumbaFilter):
    filter_key: str = "agc"

    def _create_params(self, settings: dict[str, Any]) -> AGCParams:
        return _create_agc_params(self.enabled, settings, self.sample_rate)

    def _allocate_state(self) -> None:
        self._rms_squared = np.zeros(self.channels, dtype=np.float32)
        self._gain = np.ones(self.channels, dtype=np.float32)

    def _reset_state(self) -> None:
        self._rms_squared.fill(0.0)
        self._gain.fill(1.0)

    def _compile_kernel(self) -> None:
        scratch_in = np.zeros((self.frame_samples, self.channels), dtype=np.float32)
        scratch_out = np.zeros((self.frame_samples, self.channels), dtype=np.float32)
        scratch_rms = np.zeros(self.channels, dtype=np.float32)
        scratch_gain = np.ones(self.channels, dtype=np.float32)
        _agc_frame(
            scratch_in,
            scratch_out,
            scratch_rms,
            scratch_gain,
            np.float32(self._params.target),
            np.float32(self._params.max_gain),
            np.float32(self._params.attack),
            np.float32(self._params.release),
            np.float32(self._params.freeze_floor),
            np.float32(self._params.rms_coeff),
        )

    def _process_active(self, rt: Any, frame: np.ndarray, far_end_ref: Optional[np.ndarray] = None) -> tuple[np.ndarray, Optional[float]]:
        params = self._params
        matrix, mono = self._matrix(frame)
        _agc_frame(
            matrix,
            self._output,
            self._rms_squared,
            self._gain,
            np.float32(params.target),
            np.float32(params.max_gain),
            np.float32(params.attack),
            np.float32(params.release),
            np.float32(params.freeze_floor),
            np.float32(params.rms_coeff),
        )
        return self._result(mono), 0.0
