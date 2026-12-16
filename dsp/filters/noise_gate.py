"""Stateful downward expander (noise gate) with hysteresis and hold times."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from dsp.native_kernel_filter import NativeKernelFilter


@dataclass(frozen=True)
class NoiseGateParams:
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


def _create_noise_gate_params(settings: dict[str, Any], sample_rate: int) -> NoiseGateParams:
    threshold_db = float(settings.get("threshold_db", -40.0))
    floor_db = float(settings.get("floor_db", -80.0))
    attack_ms = float(settings.get("attack_ms", 5.0))
    hold_ms = float(settings.get("hold_ms", 100.0))
    release_ms = float(settings.get("release_ms", 200.0))

    threshold = 10.0 ** (threshold_db / 20.0)
    floor_gain = 10.0 ** (floor_db / 20.0)
    attack = math.exp(-1.0 / max(1.0, attack_ms * sample_rate / 1000.0))
    release = math.exp(-1.0 / max(1.0, release_ms * sample_rate / 1000.0))
    hold_samples = int(hold_ms * sample_rate / 1000.0)
    rms_coeff = math.exp(-1.0 / max(1.0, 5.0 * sample_rate / 1000.0))

    return NoiseGateParams(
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


class SmartNoiseGate(NativeKernelFilter):
    filter_key: str = "noise_gate"

    def _create_params(self, settings: dict[str, Any]) -> NoiseGateParams:
        return _create_noise_gate_params(settings, self.sample_rate)

    def _allocate_state(self) -> None:
        self._gain = np.zeros(self.channels, dtype=np.float32)
        self._hold = np.zeros(self.channels, dtype=np.int32)
        self._rms_squared = np.zeros(self.channels, dtype=np.float32)
        self._gain_ptr = self._gain.ctypes.data_as(self._FLOAT_PTR)
        self._hold_ptr = self._hold.ctypes.data_as(self._INT32_PTR)
        self._rms_ptr = self._rms_squared.ctypes.data_as(self._FLOAT_PTR)

    def _reset_state(self) -> None:
        self._rms_squared.fill(0.0)
        self._gain.fill(self._params.floor_gain)
        self._hold.fill(0)

    def _process_active(self, rt: Any, frame: np.ndarray, far_end_ref: np.ndarray | None = None) -> tuple[np.ndarray, float | None]:
        params = self._params
        matrix, mono = self._matrix(frame)
        rt.noise_gate_process(
            matrix.ctypes.data_as(self._FLOAT_PTR),
            self._output_ptr,
            self._gain_ptr,
            self._hold_ptr,
            self._rms_ptr,
            self.frame_samples,
            self.channels,
            params.threshold,
            params.floor_gain,
            params.attack,
            params.release,
            params.hold_samples,
            params.rms_coeff,
        )
        return self._result(mono), None
