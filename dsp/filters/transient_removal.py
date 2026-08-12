"""Fast peak-to-RMS transient suppressor for mechanical impacts."""
from __future__ import annotations

import math
import numpy as np
from numba import njit
from dsp.base_filter import PreallocatedFrameFilter


@njit(fastmath=True, cache=True)
def _transient_removal_frame(matrix, output, rms_squared, gain, attack, release, rms_response, minimum_gain, threshold_ratio):
    rows = matrix.shape[0]
    channels = matrix.shape[1]
    for index in range(rows):
        for channel in range(channels):
            sample = matrix[index, channel]
            rms_squared[channel] = rms_response * rms_squared[channel] + (1.0 - rms_response) * sample * sample
            rms = math.sqrt(max(0.0, rms_squared[channel]))
            if sample >= 0.0:
                sample_abs = sample
            else:
                sample_abs = -sample
            if sample_abs > 1e-8:
                desired = threshold_ratio * rms / sample_abs
                if desired < minimum_gain:
                    desired = minimum_gain
                elif desired > 1.0:
                    desired = 1.0
            else:
                desired = 1.0
            coefficient = attack if desired < gain[channel] else release
            gain[channel] = desired + coefficient * (gain[channel] - desired)
            output[index, channel] = sample * gain[channel]


class TransientRemoval(PreallocatedFrameFilter):
    def __init__(self, frame_samples, channels, sample_rate, settings) -> None:
        super().__init__(frame_samples, channels, settings["enabled"])
        self.sample_rate = sample_rate
        self._rms_squared = np.zeros(channels, dtype=np.float32)
        self._gain = np.ones(channels, dtype=np.float32)
        self._configure(settings)

    def _configure(self, settings) -> None:
        self.attack_ms, self.release_ms, self.threshold_ratio, self.rms_window_ms, self.max_attenuation_db = (settings["attack_ms"], settings["release_ms"], settings["threshold_ratio"], settings["rms_window_ms"], settings["max_attenuation_db"])
        self._attack = math.exp(-1.0 / max(1.0, self.attack_ms * self.sample_rate / 1000.0))
        self._release = math.exp(-1.0 / max(1.0, self.release_ms * self.sample_rate / 1000.0))
        self._rms_response = math.exp(-1.0 / max(1.0, self.rms_window_ms * self.sample_rate / 1000.0))
        self._minimum_gain = 10.0 ** (-self.max_attenuation_db / 20.0)

    def on_config_changed(self, path, value) -> None:
        if path == "":
            if isinstance(value, dict) and "dsp" in value and "transient_removal" in value["dsp"]:
                tr = value["dsp"]["transient_removal"]
                self.enabled = tr.get("enabled", self.enabled)
                self._configure(tr)
            return
        if path == "dsp.transient_removal.enabled": self.enabled = value; return
        if path.startswith("dsp.transient_removal."):
            settings = {key: getattr(self, key) for key in ("attack_ms", "release_ms", "threshold_ratio", "rms_window_ms", "max_attenuation_db")}
            settings[path.rsplit(".", 1)[1]] = value; self._configure(settings)

    def process(self, frame, far_end_ref=None):
        matrix, mono = self._matrix(frame)
        if not self.enabled:
            np.copyto(self._output, matrix); return self._result(mono), 0.0
        _transient_removal_frame(
            matrix,
            self._output,
            self._rms_squared,
            self._gain,
            np.float32(self._attack),
            np.float32(self._release),
            np.float32(self._rms_response),
            np.float32(self._minimum_gain),
            np.float32(self.threshold_ratio),
        )
        return self._result(mono), 0.0

    def reset_state(self) -> None:
        self._rms_squared.fill(0.0)
        self._gain.fill(1.0)
