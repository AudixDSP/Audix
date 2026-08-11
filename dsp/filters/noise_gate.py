"""Envelope noise gate with per-channel attack, hold, and release state."""
from __future__ import annotations

import math
import numpy as np
from dsp.base_filter import PreallocatedFrameFilter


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
        for index in range(self.frame_samples):
            for channel in range(self.channels):
                sample = matrix[index, channel]
                power = sample * sample
                detector_coefficient = self._attack if power > self._rms_squared[channel] else self._release
                self._rms_squared[channel] = power + detector_coefficient * (self._rms_squared[channel] - power)
                if math.sqrt(max(0.0, float(self._rms_squared[channel]))) >= self._threshold:
                    self._hold[channel] = self._hold_samples; target = 1.0; coefficient = self._attack
                elif self._hold[channel] > 0:
                    self._hold[channel] -= 1; target = 1.0; coefficient = self._attack
                else:
                    target = self._floor_gain; coefficient = self._release
                self._gain[channel] = target + coefficient * (self._gain[channel] - target)
                self._output[index, channel] = sample * self._gain[channel]
        return self._result(mono), 0.0
