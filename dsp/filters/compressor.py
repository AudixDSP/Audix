"""Downward dynamic range compressor with soft knee and independent channels."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
from numba import njit

from dsp.numba_filter import NumbaFilter


@dataclass(frozen=True)
class CompressorParams:
    enabled: bool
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


def _create_compressor_params(enabled: bool, settings: dict, sample_rate: int) -> CompressorParams:
    threshold_db = float(settings["threshold_db"])
    ratio = float(settings["ratio"])
    knee_width_db = float(settings["knee_width_db"])
    makeup_gain_db = float(settings["makeup_gain_db"])
    attack_ms = float(settings["attack_ms"])
    release_ms = float(settings["release_ms"])
    rms_window_ms = float(settings["rms_window_ms"])

    attack = math.exp(-1.0 / max(1.0, attack_ms * sample_rate / 1000.0))
    release = math.exp(-1.0 / max(1.0, release_ms * sample_rate / 1000.0))
    compression_slope = 1.0 - (1.0 / max(1.0, ratio))
    knee_width_db = max(0.0, knee_width_db)
    knee_half = knee_width_db * 0.5
    makeup_gain = 10.0 ** (makeup_gain_db / 20.0)
    rms_response = math.exp(-1.0 / max(1.0, rms_window_ms * sample_rate / 1000.0))

    return CompressorParams(
        enabled=enabled,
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


@njit(cache=True, nogil=True)
def _compressor_frame(matrix, output, rms_squared, gain, threshold, attack, release, compression_slope, knee_half, makeup_gain, rms_response, knee_width):
    rows = matrix.shape[0]
    channels = matrix.shape[1]
    for index in range(rows):
        for channel in range(channels):
            sample = matrix[index, channel]
            if not math.isfinite(sample):
                sample = 0.0
            rms_squared[channel] = rms_response * rms_squared[channel] + (1.0 - rms_response) * sample * sample
            level = math.sqrt(max(0.0, rms_squared[channel]))
            level_db = 20.0 * math.log10(max(level, 1e-12))
            over_db = level_db - threshold
            if over_db <= -knee_half:
                reduction_db = 0.0
            elif over_db >= knee_half:
                reduction_db = over_db * compression_slope
            else:
                knee_position = over_db + knee_half
                reduction_db = (knee_position * knee_position / (2.0 * knee_width)) * compression_slope
            desired = makeup_gain * (10.0 ** (-reduction_db / 20.0))
            coefficient = attack if desired < gain[channel] else release
            gain[channel] = desired + coefficient * (gain[channel] - desired)
            output[index, channel] = sample * gain[channel]


class Compressor(NumbaFilter):
    filter_key: str = "compressor"

    def _create_params(self, settings: dict[str, Any]) -> CompressorParams:
        return _create_compressor_params(self.enabled, settings, self.sample_rate)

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
        _compressor_frame(
            scratch_in,
            scratch_out,
            scratch_rms,
            scratch_gain,
            np.float32(self._params.threshold_db),
            np.float32(self._params.attack),
            np.float32(self._params.release),
            np.float32(self._params.compression_slope),
            np.float32(self._params.knee_half),
            np.float32(self._params.makeup_gain),
            np.float32(self._params.rms_response),
            np.float32(self._params.knee_width_db),
        )

    def _process_active(self, rt: Any, frame: np.ndarray, far_end_ref: Optional[np.ndarray] = None) -> tuple[np.ndarray, Optional[float]]:
        params = self._params
        matrix, mono = self._matrix(frame)
        _compressor_frame(
            matrix,
            self._output,
            self._rms_squared,
            self._gain,
            np.float32(params.threshold_db),
            np.float32(params.attack),
            np.float32(params.release),
            np.float32(params.compression_slope),
            np.float32(params.knee_half),
            np.float32(params.makeup_gain),
            np.float32(params.rms_response),
            np.float32(params.knee_width_db),
        )
        return self._result(mono), 0.0
