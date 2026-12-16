"""Dual-window RMS energy ratio transient suppressor (keyboard clatter filter)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from dsp.native_kernel_filter import NativeKernelFilter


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


class TransientRemoval(NativeKernelFilter):
    filter_key: str = "transient_removal"

    def _create_params(self, settings: dict[str, Any]) -> TransientRemovalParams:
        return _create_transient_removal_params(settings, self.sample_rate)

    def _allocate_state(self) -> None:
        self._rms_squared = np.zeros(self.channels, dtype=np.float32)
        self._gain = np.ones(self.channels, dtype=np.float32)
        self._rms_ptr = self._rms_squared.ctypes.data_as(self._FLOAT_PTR)
        self._gain_ptr = self._gain.ctypes.data_as(self._FLOAT_PTR)

    def _reset_state(self) -> None:
        self._rms_squared.fill(0.0)
        self._gain.fill(1.0)

    def _process_active(self, rt: Any, frame: np.ndarray, far_end_ref: np.ndarray | None = None) -> tuple[np.ndarray, float | None]:
        params = self._params
        matrix, mono = self._matrix(frame)
        rt.transient_removal_process(
            matrix.ctypes.data_as(self._FLOAT_PTR),
            self._output_ptr,
            self._rms_ptr,
            self._gain_ptr,
            self.frame_samples,
            self.channels,
            params.attack,
            params.release,
            params.rms_response,
            params.minimum_gain,
            params.threshold_ratio,
        )
        return self._result(mono), None
