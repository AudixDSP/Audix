"""Band-pass detector with fast gain reduction for sibilance."""
from __future__ import annotations

import math
import numpy as np
from numba import njit
from dsp.base_filter import PreallocatedFrameFilter


@njit(fastmath=True, cache=True)
def _deesser_frame(matrix, output, z1, z2, band_power, gain, b0, b2, a1, a2, threshold, ratio_exponent, attack, release):
    rows = matrix.shape[0]
    channels = matrix.shape[1]
    for index in range(rows):
        for channel in range(channels):
            sample = matrix[index, channel]
            band = b0 * sample + z1[channel]
            z1[channel] = -a1 * band + z2[channel]
            z2[channel] = b2 * sample - a2 * band
            power = band * band
            envelope_coefficient = attack if power > band_power[channel] else release
            band_power[channel] = power + envelope_coefficient * (band_power[channel] - power)
            level = math.sqrt(max(0.0, band_power[channel]))
            if level > threshold:
                desired = pow(level / threshold, ratio_exponent)
            else:
                desired = 1.0
            coefficient = attack if desired < gain[channel] else release
            gain[channel] = desired + coefficient * (gain[channel] - desired)
            output[index, channel] = sample * gain[channel]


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
        _deesser_frame(
            matrix,
            self._output,
            self._z1,
            self._z2,
            self._band_power,
            self._gain,
            np.float32(self._b0),
            np.float32(self._b2),
            np.float32(self._a1),
            np.float32(self._a2),
            np.float32(self._threshold),
            np.float32(self._ratio_exponent),
            np.float32(self._attack),
            np.float32(self._release),
        )
        return self._result(mono), 0.0

    def reset_state(self) -> None:
        self._z1.fill(0.0)
        self._z2.fill(0.0)
        self._band_power.fill(0.0)
        self._gain.fill(1.0)
