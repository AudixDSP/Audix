"""Band-pass detector with fast gain reduction for sibilance."""
from __future__ import annotations

import math
import numpy as np
from dsp.base_filter import PreallocatedFrameFilter


class DeEsser(PreallocatedFrameFilter):
    def __init__(self, frame_samples, channels, sample_rate, settings) -> None:
        super().__init__(frame_samples, channels, settings["enabled"])
        self.sample_rate = sample_rate
        self._z1, self._z2 = np.zeros(channels, dtype=np.float32), np.zeros(channels, dtype=np.float32)
        self._band_power = np.zeros(channels, dtype=np.float32)
        self._gain = np.ones(channels, dtype=np.float32)
        self._configure(settings)

    def _configure(self, settings) -> None:
        self.low_hz = max(100.0, float(settings["low_hz"]))
        self.high_hz = max(self.low_hz + 10.0, float(settings["high_hz"]))
        self.threshold_db = float(settings["threshold_db"])
        self.ratio = max(1.01, float(settings["ratio"]))
        self.attack_ms = float(settings["attack_ms"])
        self.release_ms = float(settings["release_ms"])

        center = math.sqrt(self.low_hz * self.high_hz)
        q = center / (self.high_hz - self.low_hz)
        omega = 2.0 * math.pi * center / self.sample_rate
        alpha = math.sin(omega) / (2.0 * q)
        scale = 1.0 / (1.0 + alpha)
        self._b0, self._b2, self._a1, self._a2 = alpha * scale, -alpha * scale, -2.0 * math.cos(omega) * scale, (1.0 - alpha) * scale
        self._threshold = 10.0 ** (self.threshold_db / 20.0)
        self._ratio_exponent = 1.0 / self.ratio - 1.0
        self._attack = math.exp(-1.0 / max(1.0, self.attack_ms * self.sample_rate / 1000.0))
        self._release = math.exp(-1.0 / max(1.0, self.release_ms * self.sample_rate / 1000.0))

    def on_config_changed(self, path, value) -> None:
        if path == "":
            if isinstance(value, dict) and "dsp" in value and "deesser" in value["dsp"]:
                de = value["dsp"]["deesser"]
                self.enabled = de.get("enabled", self.enabled)
                self._configure(de)
            return
        if path == "dsp.deesser.enabled": self.enabled = value; return
        if path.startswith("dsp.deesser."):
            settings = {key: getattr(self, key) for key in ("low_hz", "high_hz", "threshold_db", "ratio", "attack_ms", "release_ms")}
            settings[path.rsplit(".", 1)[1]] = value; self._configure(settings)

    def process(self, frame, far_end_ref=None):
        matrix, mono = self._matrix(frame)
        if not self.enabled:
            np.copyto(self._output, matrix); return self._result(mono), 0.0
        for index in range(self.frame_samples):
            for channel in range(self.channels):
                sample = matrix[index, channel]; band = self._b0 * sample + self._z1[channel]
                self._z1[channel] = -self._a1 * band + self._z2[channel]; self._z2[channel] = self._b2 * sample - self._a2 * band
                power = band * band
                envelope_coefficient = self._attack if power > self._band_power[channel] else self._release
                self._band_power[channel] = power + envelope_coefficient * (self._band_power[channel] - power)
                level = math.sqrt(max(0.0, float(self._band_power[channel])))
                desired = (level / self._threshold) ** self._ratio_exponent if level > self._threshold else 1.0
                coefficient = self._attack if desired < self._gain[channel] else self._release
                self._gain[channel] = desired + coefficient * (self._gain[channel] - desired)
                self._output[index, channel] = sample * self._gain[channel]
        return self._result(mono), 0.0
