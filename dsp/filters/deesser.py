"""Band-pass sidechain de-esser with RBJ BPF detection and wideband gain reduction."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Optional
import numpy as np
from numba import njit
from dsp.base_filter import PreallocatedFrameFilter

_COMPILED_KERNELS: set[tuple[str, int, int]] = set()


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
    low_hz = float(settings["low_hz"])
    high_hz = float(settings["high_hz"])
    threshold_db = float(settings["threshold_db"])
    ratio = float(settings["ratio"])
    attack_ms = float(settings["attack_ms"])
    release_ms = float(settings["release_ms"])

    center_hz = math.sqrt(max(10.0, low_hz) * max(10.0, high_hz))
    bandwidth_hz = max(10.0, high_hz - low_hz)
    q = max(0.1, center_hz / bandwidth_hz)

    omega = 2.0 * math.pi * center_hz / sample_rate
    alpha = math.sin(omega) / (2.0 * q)
    cosine = math.cos(omega)
    scale = 1.0 / (1.0 + alpha)

    b0 = alpha * scale
    b2 = -alpha * scale
    a1 = -2.0 * cosine * scale
    a2 = (1.0 - alpha) * scale

    threshold = 10.0 ** (threshold_db / 20.0)
    ratio_exponent = (1.0 / max(1.0, ratio)) - 1.0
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


@njit(fastmath=True, cache=True, nogil=True)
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
    filter_key: str = "deesser"
    is_prewarm: bool = False

    def __init__(self, frame_samples: int, channels: int, sample_rate: int, settings: dict) -> None:
        super().__init__(frame_samples, channels)
        self.sample_rate = sample_rate
        self._z1 = np.zeros(channels, dtype=np.float32)
        self._z2 = np.zeros(channels, dtype=np.float32)
        self._band_power = np.zeros(channels, dtype=np.float32)
        self._gain = np.ones(channels, dtype=np.float32)
        self.enabled = bool(settings.get("enabled", False))
        self._params = _create_deesser_params(self.enabled, settings, sample_rate)
        if self.enabled:
            self.request_prepare()

    def _apply_parameters(self, params: dict[str, Any]) -> None:
        settings_dict = {
            "low_hz": params.get("low_hz", self._params.low_hz),
            "high_hz": params.get("high_hz", self._params.high_hz),
            "threshold_db": params.get("threshold_db", self._params.threshold_db),
            "ratio": params.get("ratio", self._params.ratio),
            "attack_ms": params.get("attack_ms", self._params.attack_ms),
            "release_ms": params.get("release_ms", self._params.release_ms),
        }
        self._params = _create_deesser_params(self.enabled, settings_dict, self.sample_rate)

    def _build_runtime(self, gen: int) -> Any:
        """Compile Numba JIT kernel ahead of time on private scratch arrays."""
        key = ("deesser", self.frame_samples, self.channels)
        if key not in _COMPILED_KERNELS:
            scratch_in = np.zeros((self.frame_samples, self.channels), dtype=np.float32)
            scratch_out = np.zeros((self.frame_samples, self.channels), dtype=np.float32)
            scratch_z1 = np.zeros(self.channels, dtype=np.float32)
            scratch_z2 = np.zeros(self.channels, dtype=np.float32)
            scratch_bp = np.zeros(self.channels, dtype=np.float32)
            scratch_gain = np.ones(self.channels, dtype=np.float32)
            _deesser_frame(
                scratch_in,
                scratch_out,
                scratch_z1,
                scratch_z2,
                scratch_bp,
                scratch_gain,
                np.float32(self._params.b0),
                np.float32(self._params.b2),
                np.float32(self._params.a1),
                np.float32(self._params.a2),
                np.float32(self._params.threshold),
                np.float32(self._params.ratio_exponent),
                np.float32(self._params.attack),
                np.float32(self._params.release),
            )
            _COMPILED_KERNELS.add(key)
        return True

    def _process_active(
        self, rt: Any, frame: np.ndarray, far_end_ref: Optional[np.ndarray] = None
    ) -> tuple[np.ndarray, Optional[float]]:
        params = self._params
        matrix, mono = self._matrix(frame)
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

    def _handle_active_reset(self, rt: Any) -> None:
        self._z1.fill(0.0)
        self._z2.fill(0.0)
        self._band_power.fill(0.0)
        self._gain.fill(1.0)

    def reset(self) -> None:
        super().reset()
        self._z1.fill(0.0)
        self._z2.fill(0.0)
        self._band_power.fill(0.0)
        self._gain.fill(1.0)
