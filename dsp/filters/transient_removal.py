"""Dual-window RMS energy ratio transient suppressor (keyboard clatter filter)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from numba import njit

from dsp.numba_filter import NumbaFilter


@dataclass(frozen=True)
class TransientRemovalParams:
    attack_ms: float
    release_ms: float
    threshold_ratio: float
    rms_window_ms: float
    max_attenuation_db: float
    attack: float
    release: float
    rms_response: float
    minimum_gain: float


def _create_transient_removal_params(settings: dict[str, Any], sample_rate: int) -> TransientRemovalParams:
    attack_ms = float(settings.get("attack_ms", 1.0))
    release_ms = float(settings.get("release_ms", 50.0))
    threshold_ratio = float(settings.get("threshold_ratio", 3.0))
    rms_window_ms = float(settings.get("rms_window_ms", 50.0))
    max_attenuation_db = float(settings.get("max_attenuation_db", 18.0))

    attack = math.exp(-1.0 / max(1.0, attack_ms * sample_rate / 1000.0))
    release = math.exp(-1.0 / max(1.0, release_ms * sample_rate / 1000.0))
    rms_response = math.exp(-1.0 / max(1.0, rms_window_ms * sample_rate / 1000.0))
    minimum_gain = 10.0 ** (-abs(max_attenuation_db) / 20.0)

    return TransientRemovalParams(
        attack_ms=attack_ms,
        release_ms=release_ms,
        threshold_ratio=threshold_ratio,
        rms_window_ms=rms_window_ms,
        max_attenuation_db=max_attenuation_db,
        attack=attack,
        release=release,
        rms_response=rms_response,
        minimum_gain=minimum_gain,
    )


@njit(cache=True, nogil=True)
def _transient_removal_frame(matrix, output, rms_squared, gain, attack, release, rms_response, minimum_gain, threshold_ratio):
    rows = matrix.shape[0]
    channels = matrix.shape[1]
    for index in range(rows):
        for channel in range(channels):
            sample = matrix[index, channel]
            if not math.isfinite(sample):
                sample = 0.0
            rms = math.sqrt(max(rms_squared[channel], 1e-12))
            sample_abs = abs(sample)
            threshold_level = threshold_ratio * rms
            if sample_abs > threshold_level and sample_abs > 1e-4:
                desired = threshold_level / sample_abs
                if desired < minimum_gain:
                    desired = minimum_gain
                clamped_energy = threshold_level * threshold_level
                rms_squared[channel] = rms_response * rms_squared[channel] + (1.0 - rms_response) * clamped_energy
            else:
                desired = 1.0
                rms_squared[channel] = rms_response * rms_squared[channel] + (1.0 - rms_response) * (sample * sample)
            coefficient = attack if desired < gain[channel] else release
            gain[channel] = desired + coefficient * (gain[channel] - desired)
            output[index, channel] = sample * gain[channel]


class TransientRemoval(NumbaFilter):
    filter_key: str = "transient_removal"

    def _create_params(self, settings: dict[str, Any]) -> TransientRemovalParams:
        return _create_transient_removal_params(settings, self.sample_rate)

    def _allocate_state(self) -> None:
        self._rms_squared = np.zeros(self.channels, dtype=np.float32)
        self._gain = np.ones(self.channels, dtype=np.float32)

    def _reset_state(self) -> None:
        self._rms_squared.fill(0.0)
        self._gain.fill(1.0)

    def _compile_kernel(self) -> None:
        scratch_in, scratch_out, scratch_rms, scratch_gain = self._alloc_compile_scratch(0.0, 1.0)
        _transient_removal_frame(
            scratch_in,
            scratch_out,
            scratch_rms,
            scratch_gain,
            np.float32(self._params.attack),
            np.float32(self._params.release),
            np.float32(self._params.rms_response),
            np.float32(self._params.minimum_gain),
            np.float32(self._params.threshold_ratio),
        )

    def _process_active(self, rt: Any, frame: np.ndarray, far_end_ref: np.ndarray | None = None) -> tuple[np.ndarray, float | None]:
        params = self._params
        matrix, mono = self._matrix(frame)
        _transient_removal_frame(
            matrix,
            self._output,
            self._rms_squared,
            self._gain,
            np.float32(params.attack),
            np.float32(params.release),
            np.float32(params.rms_response),
            np.float32(params.minimum_gain),
            np.float32(params.threshold_ratio),
        )
        return self._result(mono), None
