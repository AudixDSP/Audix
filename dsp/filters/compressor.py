"""Downward dynamic range compressor with soft knee and independent channels."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from dsp.native_kernel_filter import NativeKernelFilter


@dataclass(frozen=True)
class CompressorParams:
    threshold_db: float
    ratio: float
    knee_width_db: float
    makeup_gain_db: float
    attack_ms: float
    release_ms: float
    rms_window_ms: float
    attack: float
    release: float
    compression_slope: float
    knee_half: float
    makeup_gain: float
    rms_response: float


def _create_compressor_params(settings: dict[str, Any], sample_rate: int) -> CompressorParams:
    threshold_db = float(settings.get("threshold_db", -20.0))
    ratio = float(settings.get("ratio", 3.0))
    knee_width_db = float(settings.get("knee_width_db", 6.0))
    makeup_gain_db = float(settings.get("makeup_gain_db", 0.0))
    attack_ms = float(settings.get("attack_ms", 10.0))
    release_ms = float(settings.get("release_ms", 100.0))
    rms_window_ms = float(settings.get("rms_window_ms", 10.0))

    attack = math.exp(-1.0 / max(1.0, attack_ms * sample_rate / 1000.0))
    release = math.exp(-1.0 / max(1.0, release_ms * sample_rate / 1000.0))
    compression_slope = 1.0 - (1.0 / max(1.0, ratio))
    knee_width_db = max(0.0, knee_width_db)
    knee_half = knee_width_db * 0.5
    makeup_gain = 10.0 ** (makeup_gain_db / 20.0)
    rms_response = math.exp(-1.0 / max(1.0, rms_window_ms * sample_rate / 1000.0))

    return CompressorParams(
        threshold_db=threshold_db,
        ratio=ratio,
        knee_width_db=knee_width_db,
        makeup_gain_db=makeup_gain_db,
        attack_ms=attack_ms,
        release_ms=release_ms,
        rms_window_ms=rms_window_ms,
        attack=attack,
        release=release,
        compression_slope=compression_slope,
        knee_half=knee_half,
        makeup_gain=makeup_gain,
        rms_response=rms_response,
    )


class Compressor(NativeKernelFilter):
    filter_key: str = "compressor"

    def _create_params(self, settings: dict[str, Any]) -> CompressorParams:
        return _create_compressor_params(settings, self.sample_rate)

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
        rt.compressor_process(
            matrix.ctypes.data_as(self._FLOAT_PTR),
            self._output_ptr,
            self._rms_ptr,
            self._gain_ptr,
            self.frame_samples,
            self.channels,
            params.threshold_db,
            params.attack,
            params.release,
            params.compression_slope,
            params.knee_half,
            params.makeup_gain,
            params.rms_response,
            params.knee_width_db,
        )
        return self._result(mono), None
