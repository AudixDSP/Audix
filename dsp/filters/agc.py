"""Slow RMS automatic gain control."""
from __future__ import annotations

import math
import numpy as np
from numba import njit
from dsp.base_filter import PreallocatedFrameFilter


@njit(fastmath=True, cache=True)
def _agc_frame(matrix, output, rms_squared, gain, target, max_gain, attack, release, freeze_floor):
    rows = matrix.shape[0]
    channels = matrix.shape[1]
    for index in range(rows):
        for channel in range(channels):
            sample = matrix[index, channel]
            power = sample * sample
            envelope_coefficient = attack if power > rms_squared[channel] else release
            rms_squared[channel] = envelope_coefficient * rms_squared[channel] + (1.0 - envelope_coefficient) * power
            level = math.sqrt(max(0.0, rms_squared[channel]))
            if level > 1e-8:
                desired = target / level
                if desired > max_gain:
                    desired = max_gain
            else:
                desired = max_gain
            if power < freeze_floor and desired > gain[channel]:
                desired = gain[channel]
            gain_coefficient = attack if desired < gain[channel] else release
            gain[channel] = desired + gain_coefficient * (gain[channel] - desired)
            output[index, channel] = sample * gain[channel]


class AutoGainControl(PreallocatedFrameFilter):
    def __init__(self, frame_samples, channels, sample_rate, settings) -> None:
        super().__init__(frame_samples, channels, settings["enabled"])
        self.sample_rate = sample_rate
        self._rms_squared = np.zeros(channels, dtype=np.float32)
        self._gain = np.ones(channels, dtype=np.float32)
        self._configure(settings)

    def _configure(self, settings) -> None:
        self.target_db = float(settings["target_db"])
        self.max_gain_db = float(settings["max_gain_db"])
        self.attack_ms = float(settings.get("attack_ms", settings.get("window_ms", 10.0)))
        self.release_ms = float(settings.get("release_ms", 200.0))
        self._noise_gate_floor_db = float(settings.get("noise_gate_floor_db", -80.0))
        self._target = 10.0 ** (self.target_db / 20.0)
        self._max_gain = 10.0 ** (self.max_gain_db / 20.0)
        self._attack = math.exp(-1.0 / max(1.0, self.attack_ms * self.sample_rate / 1000.0))
        self._release = math.exp(-1.0 / max(1.0, self.release_ms * self.sample_rate / 1000.0))
        self._freeze_floor = 10.0 ** (self._noise_gate_floor_db / 10.0)

    def on_config_changed(self, path, value) -> None:
        if path == "":
            if isinstance(value, dict) and "dsp" in value:
                agc = value["dsp"].get("agc", {})
                self.enabled = agc.get("enabled", self.enabled)
                self._configure({
                    "target_db": agc.get("target_db", self.target_db),
                    "max_gain_db": agc.get("max_gain_db", self.max_gain_db),
                    "attack_ms": agc.get("attack_ms", self.attack_ms),
                    "release_ms": agc.get("release_ms", self.release_ms),
                    "noise_gate_floor_db": value["dsp"].get("noise_gate", {}).get("floor_db", self._noise_gate_floor_db),
                })
            return
        if path == "dsp.agc.enabled":
            self.enabled = value
            return
        if path.startswith("dsp.agc."):
            settings = {
                "target_db": self.target_db,
                "max_gain_db": self.max_gain_db,
                "attack_ms": self.attack_ms,
                "release_ms": self.release_ms,
                "noise_gate_floor_db": self._noise_gate_floor_db,
            }
            settings[path.rsplit(".", 1)[1]] = value
            self._configure(settings)
            return
        if path == "dsp.noise_gate.floor_db":
            settings = {
                "target_db": self.target_db,
                "max_gain_db": self.max_gain_db,
                "attack_ms": self.attack_ms,
                "release_ms": self.release_ms,
                "noise_gate_floor_db": value,
            }
            self._configure(settings)

    def process(self, frame, far_end_ref=None):
        matrix, mono = self._matrix(frame)
        if not self.enabled:
            np.copyto(self._output, matrix); return self._result(mono), 0.0
        _agc_frame(
            matrix,
            self._output,
            self._rms_squared,
            self._gain,
            np.float32(self._target),
            np.float32(self._max_gain),
            np.float32(self._attack),
            np.float32(self._release),
            np.float32(self._freeze_floor),
        )
        return self._result(mono), 0.0

    def reset_state(self) -> None:
        self._rms_squared.fill(0.0)
        self._gain.fill(1.0)
