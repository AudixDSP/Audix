"""Speech-optimized automatic gain control with noise floor freeze."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from dsp.native_kernel_filter import NativeKernelFilter


@dataclass(frozen=True)
class AGCParams:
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


def _create_agc_params(settings: dict[str, Any], sample_rate: int) -> AGCParams:
    target_db = float(settings.get("target_db", -12.0))
    max_gain_db = float(settings.get("max_gain_db", 12.0))
    attack_ms = float(settings.get("attack_ms", 10.0))
    release_ms = float(settings.get("release_ms", 200.0))

    target = 10.0 ** (target_db / 20.0)
    max_gain = 10.0 ** (max_gain_db / 20.0)
    attack = math.exp(-1.0 / max(1.0, attack_ms * sample_rate / 1000.0))
    release = math.exp(-1.0 / max(1.0, release_ms * sample_rate / 1000.0))
    rms_coeff = math.exp(-1.0 / max(1.0, 50.0 * sample_rate / 1000.0))
    floor_db = float(settings.get("freeze_floor_db", -65.0))
    freeze_floor = 10.0 ** (floor_db / 20.0)

    return AGCParams(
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


class AutoGainControl(NativeKernelFilter):
    filter_key: str = "agc"

    def _create_params(self, settings: dict[str, Any]) -> AGCParams:
        return _create_agc_params(settings, self.sample_rate)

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
        rt.agc_process(
            matrix.ctypes.data_as(self._FLOAT_PTR),
            self._output_ptr,
            self._rms_ptr,
            self._gain_ptr,
            self.frame_samples,
            self.channels,
            params.target,
            params.max_gain,
            params.attack,
            params.release,
            params.freeze_floor,
            params.rms_coeff,
        )
        return self._result(mono), None
