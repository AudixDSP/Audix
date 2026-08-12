"""Envelope noise gate with per-channel attack, hold, and release state."""
from __future__ import annotations

import math
import numpy as np
from numba import njit
from dsp.base_filter import PreallocatedFrameFilter


@njit(fastmath=True, cache=True)
def _noise_gate_frame(matrix, output, gain, hold, rms_squared, threshold, floor_gain, attack, release, hold_samples):
    rows = matrix.shape[0]
    channels = matrix.shape[1]
    for index in range(rows):
        for channel in range(channels):
            sample = matrix[index, channel]
            power = sample * sample
            detector_coefficient = attack if power > rms_squared[channel] else release
            rms_squared[channel] = power + detector_coefficient * (rms_squared[channel] - power)
            if math.sqrt(max(0.0, rms_squared[channel])) >= threshold:
                hold[channel] = hold_samples
                target = 1.0
                coefficient = attack
            elif hold[channel] > 0:
                hold[channel] -= 1
                target = 1.0
                coefficient = attack
            else:
                target = floor_gain
                coefficient = release
            gain[channel] = target + coefficient * (gain[channel] - target)
            output[index, channel] = sample * gain[channel]


class SmartNoiseGate(PreallocatedFrameFilter):
    def __init__(self, frame_samples, channels, sample_rate, settings) -> None:
        super().__init__(frame_samples, channels, settings["enabled"])
        self.sample_rate = sample_rate
        self._gain = np.zeros(channels, dtype=np.float32)
        self._hold = np.zeros(channels, dtype=np.int32)
        self._rms_squared = np.zeros(channels, dtype=np.float32)
        self._configure(settings)
        self._gain.fill(self._floor_gain)

    def _configure(self, settings) -> None:
        self.threshold_db, self.floor_db, self.attack_ms, self.hold_ms, self.release_ms = (settings["threshold_db"], settings["floor_db"], settings["attack_ms"], settings["hold_ms"], settings["release_ms"])
        self._threshold = 10.0 ** (self.threshold_db / 20.0)
        self._floor_gain = 10.0 ** (self.floor_db / 20.0)
        self._attack = math.exp(-1.0 / max(1.0, self.attack_ms * self.sample_rate / 1000.0))
        self._release = math.exp(-1.0 / max(1.0, self.release_ms * self.sample_rate / 1000.0))
        self._hold_samples = int(self.hold_ms * self.sample_rate / 1000.0)

    def on_config_changed(self, path, value) -> None:
        if path == "":
            if isinstance(value, dict) and "dsp" in value and "noise_gate" in value["dsp"]:
                ng = value["dsp"]["noise_gate"]
                self.enabled = ng.get("enabled", self.enabled)
                self._configure(ng)
            return
        if path == "dsp.noise_gate.enabled": self.enabled = value; return
        if path.startswith("dsp.noise_gate."):
            settings = {"threshold_db": self.threshold_db, "floor_db": self.floor_db, "attack_ms": self.attack_ms, "hold_ms": self.hold_ms, "release_ms": self.release_ms}
            settings[path.rsplit(".", 1)[1]] = value
            self._configure(settings)

    def process(self, frame, far_end_ref=None):
        matrix, mono = self._matrix(frame)
        if not self.enabled:
            np.copyto(self._output, matrix); return self._result(mono), 0.0
        _noise_gate_frame(
            matrix,
            self._output,
            self._gain,
            self._hold,
            self._rms_squared,
            np.float32(self._threshold),
            np.float32(self._floor_gain),
            np.float32(self._attack),
            np.float32(self._release),
            np.int32(self._hold_samples),
        )
        return self._result(mono), 0.0

    def reset_state(self) -> None:
        self._gain.fill(self._floor_gain)
        self._hold.fill(0)
        self._rms_squared.fill(0.0)
