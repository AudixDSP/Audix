"""RMS compressor with independent per-channel detector and gain states."""
from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np
from numba import njit
from dsp.base_filter import PreallocatedFrameFilter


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
    ratio = max(1.0, float(settings["ratio"]))
    knee_width_db = max(0.1, float(settings["knee_width_db"]))
    makeup_gain_db = float(settings["makeup_gain_db"])
    attack_ms = float(settings["attack_ms"])
    release_ms = float(settings["release_ms"])
    rms_window_ms = float(settings["rms_window_ms"])

    attack = math.exp(-1.0 / max(1.0, attack_ms * sample_rate / 1000.0))
    release = math.exp(-1.0 / max(1.0, release_ms * sample_rate / 1000.0))
    compression_slope = 1.0 - 1.0 / ratio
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


@njit(fastmath=True, cache=True)
def _compressor_frame(matrix, output, rms_squared, gain, threshold, attack, release, compression_slope, knee_half, makeup_gain, rms_response, knee_width):
    rows = matrix.shape[0]
    channels = matrix.shape[1]
    for index in range(rows):
        for channel in range(channels):
            sample = matrix[index, channel]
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


class Compressor(PreallocatedFrameFilter):
    def __init__(self, frame_samples, channels, sample_rate, settings) -> None:
        super().__init__(frame_samples, channels)
        self.sample_rate = sample_rate
        self._rms_squared = np.zeros(channels, dtype=np.float32)
        self._gain = np.ones(channels, dtype=np.float32)
        self._params = _create_compressor_params(settings["enabled"], settings, sample_rate)
        if self.enabled:
            self.trigger_prepare()

    @property
    def enabled(self) -> bool:
        return self._params.enabled

    def configure(self, path, value) -> None:
        params = self._params
        enabled = params.enabled
        settings_dict = {
            "threshold_db": params.threshold_db,
            "ratio": params.ratio,
            "knee_width_db": params.knee_width_db,
            "makeup_gain_db": params.makeup_gain_db,
            "attack_ms": params.attack_ms,
            "release_ms": params.release_ms,
            "rms_window_ms": params.rms_window_ms,
        }

        if path == "":
            if isinstance(value, dict) and "dsp" in value and "compressor" in value["dsp"]:
                comp = value["dsp"]["compressor"]
                enabled = comp.get("enabled", enabled)
                for k in settings_dict:
                    if k in comp:
                        settings_dict[k] = comp[k]
        elif path == "dsp.compressor.enabled":
            enabled = value
        elif path.startswith("dsp.compressor."):
            key = path.rsplit(".", 1)[1]
            if key in settings_dict:
                settings_dict[key] = value
        else:
            return

        new_params = _create_compressor_params(enabled, settings_dict, self.sample_rate)
        if new_params.enabled != params.enabled:
            if new_params.enabled:
                self._reset_pending = True
        if new_params.enabled and not self.is_ready:
            self.trigger_prepare()
        self._params = new_params

    def _prepare(self) -> None:
        """Compile Numba JIT kernel ahead of time with zeroed buffers."""
        dummy = np.zeros((self.frame_samples, self.channels), dtype=np.float32)
        _compressor_frame(
            dummy,
            self._output,
            self._rms_squared,
            self._gain,
            np.float32(self._params.threshold_db),
            np.float32(self._params.attack),
            np.float32(self._params.release),
            np.float32(self._params.compression_slope),
            np.float32(self._params.knee_half),
            np.float32(self._params.makeup_gain),
            np.float32(self._params.rms_response),
            np.float32(self._params.knee_width_db),
        )
        self.reset()

    def process(self, frame, far_end_ref=None):
        if self._reset_pending and self.is_ready:
            self._reset_pending = False
            self.reset()
        params = self._params
        matrix, mono = self._matrix(frame)
        if not params.enabled or not self.is_ready:
            np.copyto(self._output, matrix)
            return self._result(mono, sanitize=False), 0.0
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

    def reset(self) -> None:
        self._rms_squared.fill(0.0)
        self._gain.fill(1.0)
