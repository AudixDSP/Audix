"""Stateful downward expander (noise gate) with hysteresis and hold times."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Optional
import numpy as np
from numba import njit
from dsp.base_filter import PreallocatedFrameFilter

_COMPILED_KERNELS: set[tuple[str, int, int]] = set()


@dataclass(frozen=True)
class NoiseGateParams:
    enabled: bool
    threshold_db: float
    floor_db: float
    attack_ms: float
    hold_ms: float
    release_ms: float
    threshold: float
    floor_gain: float
    attack: float
    release: float
    hold_samples: int


def _create_noise_gate_params(enabled: bool, settings: dict, sample_rate: int) -> NoiseGateParams:
    threshold_db = float(settings["threshold_db"])
    floor_db = float(settings["floor_db"])
    attack_ms = float(settings["attack_ms"])
    hold_ms = float(settings["hold_ms"])
    release_ms = float(settings["release_ms"])

    threshold = 10.0 ** (threshold_db / 20.0)
    floor_gain = 10.0 ** (floor_db / 20.0)
    attack = math.exp(-1.0 / max(1.0, attack_ms * sample_rate / 1000.0))
    release = math.exp(-1.0 / max(1.0, release_ms * sample_rate / 1000.0))
    hold_samples = int(hold_ms * sample_rate / 1000.0)

    return NoiseGateParams(
        enabled=enabled,
        threshold_db=threshold_db,
        floor_db=floor_db,
        attack_ms=attack_ms,
        hold_ms=hold_ms,
        release_ms=release_ms,
        threshold=threshold,
        floor_gain=floor_gain,
        attack=attack,
        release=release,
        hold_samples=hold_samples,
    )


@njit(fastmath=True, cache=True, nogil=True)
def _noise_gate_frame(matrix, output, gain, hold, rms_squared, threshold, floor_gain, attack, release, hold_samples):
    rows = matrix.shape[0]
    channels = matrix.shape[1]
    for index in range(rows):
        for channel in range(channels):
            sample = matrix[index, channel]
            rms_squared[channel] = 0.95 * rms_squared[channel] + 0.05 * sample * sample
            rms = math.sqrt(max(0.0, rms_squared[channel]))
            if rms >= threshold:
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
    filter_key: str = "noise_gate"
    is_prewarm: bool = False

    def __init__(self, frame_samples: int, channels: int, sample_rate: int, settings: dict) -> None:
        super().__init__(frame_samples, channels)
        self.sample_rate = sample_rate
        self._gain = np.zeros(channels, dtype=np.float32)
        self._hold = np.zeros(channels, dtype=np.int32)
        self._rms_squared = np.zeros(channels, dtype=np.float32)
        self.enabled = bool(settings.get("enabled", False))
        self._params = _create_noise_gate_params(self.enabled, settings, sample_rate)
        self._gain.fill(self._params.floor_gain)
        if self.enabled:
            self.request_prepare()

    def _apply_parameters(self, params: dict[str, Any]) -> None:
        settings_dict = {
            "threshold_db": params.get("threshold_db", self._params.threshold_db),
            "floor_db": params.get("floor_db", self._params.floor_db),
            "attack_ms": params.get("attack_ms", self._params.attack_ms),
            "hold_ms": params.get("hold_ms", self._params.hold_ms),
            "release_ms": params.get("release_ms", self._params.release_ms),
        }
        self._params = _create_noise_gate_params(self.enabled, settings_dict, self.sample_rate)

    def _build_runtime(self, gen: int) -> Any:
        """Compile Numba JIT kernel ahead of time on private scratch arrays."""
        key = ("noise_gate", self.frame_samples, self.channels)
        if key not in _COMPILED_KERNELS:
            scratch_in = np.zeros((self.frame_samples, self.channels), dtype=np.float32)
            scratch_out = np.zeros((self.frame_samples, self.channels), dtype=np.float32)
            scratch_gain = np.zeros(self.channels, dtype=np.float32)
            scratch_gain.fill(self._params.floor_gain)
            scratch_hold = np.zeros(self.channels, dtype=np.int32)
            scratch_rms = np.zeros(self.channels, dtype=np.float32)
            _noise_gate_frame(
                scratch_in,
                scratch_out,
                scratch_gain,
                scratch_hold,
                scratch_rms,
                np.float32(self._params.threshold),
                np.float32(self._params.floor_gain),
                np.float32(self._params.attack),
                np.float32(self._params.release),
                np.int32(self._params.hold_samples),
            )
            _COMPILED_KERNELS.add(key)
        return True

    def _process_active(
        self, rt: Any, frame: np.ndarray, far_end_ref: Optional[np.ndarray] = None
    ) -> tuple[np.ndarray, Optional[float]]:
        params = self._params
        matrix, mono = self._matrix(frame)
        _noise_gate_frame(
            matrix,
            self._output,
            self._gain,
            self._hold,
            self._rms_squared,
            np.float32(params.threshold),
            np.float32(params.floor_gain),
            np.float32(params.attack),
            np.float32(params.release),
            np.int32(params.hold_samples),
        )
        return self._result(mono), 0.0

    def _handle_active_reset(self, rt: Any) -> None:
        self._rms_squared.fill(0.0)
        self._gain.fill(self._params.floor_gain)
        self._hold.fill(0)

    def reset(self) -> None:
        super().reset()
        self._rms_squared.fill(0.0)
        self._gain.fill(self._params.floor_gain)
        self._hold.fill(0)
