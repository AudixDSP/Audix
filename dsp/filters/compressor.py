"""RMS compressor with independent per-channel detector and gain states."""
from __future__ import annotations

import math
import numpy as np
from numba import njit
from dsp.base_filter import PreallocatedFrameFilter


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
        super().__init__(frame_samples, channels, settings["enabled"])
        self.sample_rate = sample_rate
        self._rms_squared = np.zeros(channels, dtype=np.float32)
        self._gain = np.ones(channels, dtype=np.float32)
        self._configure(settings)

    def _configure(self, settings) -> None:
        self.threshold_db = float(settings["threshold_db"])
        self.ratio = max(1.0, float(settings["ratio"]))
        self.knee_width_db = max(0.1, float(settings["knee_width_db"]))
        self.makeup_gain_db = float(settings["makeup_gain_db"])
        self.attack_ms = float(settings["attack_ms"])
        self.release_ms = float(settings["release_ms"])
        self.rms_window_ms = float(settings["rms_window_ms"])

        self._threshold = 10.0 ** (self.threshold_db / 20.0)
        self._attack = math.exp(-1.0 / max(1.0, self.attack_ms * self.sample_rate / 1000.0))
        self._release = math.exp(-1.0 / max(1.0, self.release_ms * self.sample_rate / 1000.0))
        self._compression_slope = 1.0 - 1.0 / self.ratio
        self._knee_half = self.knee_width_db * 0.5
        self._makeup_gain = 10.0 ** (self.makeup_gain_db / 20.0)
        self._rms_response = math.exp(-1.0 / max(1.0, self.rms_window_ms * self.sample_rate / 1000.0))

    def on_config_changed(self, path, value) -> None:
        if path == "":
            if isinstance(value, dict) and "dsp" in value and "compressor" in value["dsp"]:
                comp = value["dsp"]["compressor"]
                self.enabled = comp.get("enabled", self.enabled)
                self._configure(comp)
            return
        if path == "dsp.compressor.enabled": self.enabled = value; return
        if path.startswith("dsp.compressor."):
            settings = {key: getattr(self, key) for key in ("threshold_db", "ratio", "knee_width_db", "makeup_gain_db", "attack_ms", "release_ms", "rms_window_ms")}
            settings[path.rsplit(".", 1)[1]] = value
            self._configure(settings)

    def process(self, frame, far_end_ref=None):
        matrix, mono = self._matrix(frame)
        if not self.enabled:
            np.copyto(self._output, matrix); return self._result(mono), 0.0
        _compressor_frame(
            matrix,
            self._output,
            self._rms_squared,
            self._gain,
            np.float32(self._threshold),
            np.float32(self._attack),
            np.float32(self._release),
            np.float32(self._compression_slope),
            np.float32(self._knee_half),
            np.float32(self._makeup_gain),
            np.float32(self._rms_response),
            np.float32(self.knee_width_db),
        )
        return self._result(mono), 0.0

    def reset_state(self) -> None:
        self._rms_squared.fill(0.0)
        self._gain.fill(1.0)
