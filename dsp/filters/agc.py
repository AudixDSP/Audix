"""Stateful feed-forward Automatic Gain Control with slow RMS tracking."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Optional
import numpy as np
from numba import njit
from dsp.base_filter import PreallocatedFrameFilter

_COMPILED_KERNELS: set[tuple[str, int, int]] = set()


@dataclass(frozen=True)
class AGCParams:
    enabled: bool
    target_db: float
    max_gain_db: float
    attack_ms: float
    release_ms: float
    noise_gate_floor_db: float
    target: float
    max_gain: float
    attack: float
    release: float
    freeze_floor: float


def _create_agc_params(enabled: bool, settings: dict, sample_rate: int) -> AGCParams:
    target_db = float(settings["target_db"])
    max_gain_db = float(settings["max_gain_db"])
    attack_ms = float(settings["attack_ms"])
    release_ms = float(settings["release_ms"])
    noise_gate_floor_db = float(settings.get("noise_gate_floor_db", -80.0))

    target = 10.0 ** (target_db / 20.0)
    max_gain = 10.0 ** (max_gain_db / 20.0)
    attack = math.exp(-1.0 / max(1.0, attack_ms * sample_rate / 1000.0))
    release = math.exp(-1.0 / max(1.0, release_ms * sample_rate / 1000.0))
    freeze_floor = (10.0 ** (noise_gate_floor_db / 20.0)) ** 2

    return AGCParams(
        enabled=enabled,
        target_db=target_db,
        max_gain_db=max_gain_db,
        attack_ms=attack_ms,
        release_ms=release_ms,
        noise_gate_floor_db=noise_gate_floor_db,
        target=target,
        max_gain=max_gain,
        attack=attack,
        release=release,
        freeze_floor=freeze_floor,
    )


@njit(fastmath=True, cache=True, nogil=True)
def _agc_frame(matrix, output, rms_squared, gain, target, max_gain, attack, release, freeze_floor):
    rows = matrix.shape[0]
    channels = matrix.shape[1]
    for index in range(rows):
        for channel in range(channels):
            sample = matrix[index, channel]
            rms_squared[channel] = 0.999 * rms_squared[channel] + 0.001 * sample * sample
            rms = math.sqrt(max(0.0, rms_squared[channel]))
            if rms > 1e-6:
                desired = target / rms
            else:
                desired = 1.0
            if desired > max_gain:
                desired = max_gain
            if rms_squared[channel] < freeze_floor and desired > gain[channel]:
                desired = gain[channel]
            gain_coefficient = attack if desired < gain[channel] else release
            gain[channel] = desired + gain_coefficient * (gain[channel] - desired)
            output[index, channel] = sample * gain[channel]


class AutoGainControl(PreallocatedFrameFilter):
    filter_key: str = "agc"
    is_prewarm: bool = False

    def __init__(self, frame_samples: int, channels: int, sample_rate: int, settings: dict) -> None:
        super().__init__(frame_samples, channels)
        self.sample_rate = sample_rate
        self._rms_squared = np.zeros(channels, dtype=np.float32)
        self._gain = np.ones(channels, dtype=np.float32)
        self.enabled = bool(settings.get("enabled", False))
        self._params = _create_agc_params(self.enabled, settings, sample_rate)
        if self.enabled:
            self.request_prepare()

    def configure(self, path: str, value: Any) -> None:
        if path == "dsp.noise_gate.floor_db":
            self._apply_parameters({"noise_gate_floor_db": value})
            return
        super().configure(path, value)

    def _apply_parameters(self, params: dict[str, Any]) -> None:
        settings_dict = {
            "target_db": params.get("target_db", self._params.target_db),
            "max_gain_db": params.get("max_gain_db", self._params.max_gain_db),
            "attack_ms": params.get("attack_ms", self._params.attack_ms),
            "release_ms": params.get("release_ms", self._params.release_ms),
            "noise_gate_floor_db": params.get("noise_gate_floor_db", self._params.noise_gate_floor_db),
        }
        self._params = _create_agc_params(self.enabled, settings_dict, self.sample_rate)

    def _build_runtime(self, gen: int) -> Any:
        """Compile Numba JIT kernel ahead of time on private scratch arrays."""
        key = ("agc", self.frame_samples, self.channels)
        if key not in _COMPILED_KERNELS:
            scratch_in = np.zeros((self.frame_samples, self.channels), dtype=np.float32)
            scratch_out = np.zeros((self.frame_samples, self.channels), dtype=np.float32)
            scratch_rms = np.zeros(self.channels, dtype=np.float32)
            scratch_gain = np.ones(self.channels, dtype=np.float32)
            _agc_frame(
                scratch_in,
                scratch_out,
                scratch_rms,
                scratch_gain,
                np.float32(self._params.target),
                np.float32(self._params.max_gain),
                np.float32(self._params.attack),
                np.float32(self._params.release),
                np.float32(self._params.freeze_floor),
            )
            _COMPILED_KERNELS.add(key)
        return True

    def _process_active(
        self, rt: Any, frame: np.ndarray, far_end_ref: Optional[np.ndarray] = None
    ) -> tuple[np.ndarray, Optional[float]]:
        params = self._params
        matrix, mono = self._matrix(frame)
        _agc_frame(
            matrix,
            self._output,
            self._rms_squared,
            self._gain,
            np.float32(params.target),
            np.float32(params.max_gain),
            np.float32(params.attack),
            np.float32(params.release),
            np.float32(params.freeze_floor),
        )
        return self._result(mono), 0.0

    def _handle_active_reset(self, rt: Any) -> None:
        self._rms_squared.fill(0.0)
        self._gain.fill(1.0)

    def reset(self) -> None:
        super().reset()
        self._rms_squared.fill(0.0)
        self._gain.fill(1.0)
