"""Band-pass detector with fast gain reduction for sibilance."""
from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np
from numba import njit
from dsp.base_filter import PreallocatedFrameFilter


@dataclass(frozen=True)
class DeEsserParams:
    enabled: bool
    low_hz: float
    high_hz: float
    threshold_db: float
    ratio: float
    attack_ms: float
    release_ms: float
    b0: float
    b2: float
    a1: float
    a2: float
    threshold: float
    ratio_exponent: float
    attack: float
    release: float


def _create_deesser_params(enabled: bool, settings: dict, sample_rate: int) -> DeEsserParams:
    low_hz = max(100.0, float(settings["low_hz"]))
    high_hz = max(low_hz + 10.0, float(settings["high_hz"]))
    threshold_db = float(settings["threshold_db"])
    ratio = max(1.01, float(settings["ratio"]))
    attack_ms = float(settings["attack_ms"])
    release_ms = float(settings["release_ms"])

    center = math.sqrt(low_hz * high_hz)
    q = center / (high_hz - low_hz)
    omega = 2.0 * math.pi * center / sample_rate
    alpha = math.sin(omega) / (2.0 * q)
    scale = 1.0 / (1.0 + alpha)
    b0, b2, a1, a2 = alpha * scale, -alpha * scale, -2.0 * math.cos(omega) * scale, (1.0 - alpha) * scale
    threshold = 10.0 ** (threshold_db / 20.0)
    ratio_exponent = 1.0 / ratio - 1.0
    attack = math.exp(-1.0 / max(1.0, attack_ms * sample_rate / 1000.0))
    release = math.exp(-1.0 / max(1.0, release_ms * sample_rate / 1000.0))

    return DeEsserParams(
        enabled=enabled,
        low_hz=low_hz,
        high_hz=high_hz,
        threshold_db=threshold_db,
        ratio=ratio,
        attack_ms=attack_ms,
        release_ms=release_ms,
        b0=b0,
        b2=b2,
        a1=a1,
        a2=a2,
        threshold=threshold,
        ratio_exponent=ratio_exponent,
        attack=attack,
        release=release,
    )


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
        super().__init__(frame_samples, channels)
        self.sample_rate = sample_rate
        self._z1, self._z2 = np.zeros(channels, dtype=np.float32), np.zeros(channels, dtype=np.float32)
        self._band_power = np.zeros(channels, dtype=np.float32)
        self._gain = np.ones(channels, dtype=np.float32)
        self._params = _create_deesser_params(settings["enabled"], settings, sample_rate)
        if self.enabled:
            self.trigger_prepare()

    @property
    def enabled(self) -> bool:
        return self._params.enabled

    def configure(self, path, value) -> None:
        params = self._params
        enabled = params.enabled
        settings_dict = {
            "low_hz": params.low_hz,
            "high_hz": params.high_hz,
            "threshold_db": params.threshold_db,
            "ratio": params.ratio,
            "attack_ms": params.attack_ms,
            "release_ms": params.release_ms,
        }

        if path == "":
            if isinstance(value, dict) and "dsp" in value and "deesser" in value["dsp"]:
                de = value["dsp"]["deesser"]
                enabled = de.get("enabled", enabled)
                for k in settings_dict:
                    if k in de:
                        settings_dict[k] = de[k]
        elif path == "dsp.deesser.enabled":
            enabled = value
        elif path.startswith("dsp.deesser."):
            key = path.rsplit(".", 1)[1]
            if key in settings_dict:
                settings_dict[key] = value
        else:
            return

        new_params = _create_deesser_params(enabled, settings_dict, self.sample_rate)
        if new_params.enabled != params.enabled:
            if new_params.enabled:
                self._reset_pending = True
        if new_params.enabled and not self.is_ready:
            self.trigger_prepare()
        self._params = new_params

    def _prepare(self) -> None:
        """Compile Numba JIT kernel ahead of time with zeroed buffers."""
        dummy = np.zeros((self.frame_samples, self.channels), dtype=np.float32)
        _deesser_frame(
            dummy,
            self._output,
            self._z1,
            self._z2,
            self._band_power,
            self._gain,
            np.float32(self._params.b0),
            np.float32(self._params.b2),
            np.float32(self._params.a1),
            np.float32(self._params.a2),
            np.float32(self._params.threshold),
            np.float32(self._params.ratio_exponent),
            np.float32(self._params.attack),
            np.float32(self._params.release),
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
        _deesser_frame(
            matrix,
            self._output,
            self._z1,
            self._z2,
            self._band_power,
            self._gain,
            np.float32(params.b0),
            np.float32(params.b2),
            np.float32(params.a1),
            np.float32(params.a2),
            np.float32(params.threshold),
            np.float32(params.ratio_exponent),
            np.float32(params.attack),
            np.float32(params.release),
        )
        return self._result(mono), 0.0

    def reset(self) -> None:
        self._z1.fill(0.0)
        self._z2.fill(0.0)
        self._band_power.fill(0.0)
        self._gain.fill(1.0)
