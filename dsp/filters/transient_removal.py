"""Fast peak-to-RMS transient suppressor for mechanical impacts."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Optional
import numpy as np
from numba import njit
from dsp.base_filter import PreallocatedFrameFilter

_COMPILED_KERNELS: set[tuple[str, int, int]] = set()


@dataclass(frozen=True)
class TransientRemovalParams:
    enabled: bool
    attack_ms: float
    release_ms: float
    threshold_ratio: float
    rms_window_ms: float
    max_attenuation_db: float
    attack: float
    release: float
    rms_response: float
    minimum_gain: float


def _create_transient_removal_params(enabled: bool, settings: dict, sample_rate: int) -> TransientRemovalParams:
    attack_ms = float(settings["attack_ms"])
    release_ms = float(settings["release_ms"])
    threshold_ratio = float(settings["threshold_ratio"])
    rms_window_ms = float(settings["rms_window_ms"])
    max_attenuation_db = float(settings["max_attenuation_db"])

    attack = math.exp(-1.0 / max(1.0, attack_ms * sample_rate / 1000.0))
    release = math.exp(-1.0 / max(1.0, release_ms * sample_rate / 1000.0))
    rms_response = math.exp(-1.0 / max(1.0, rms_window_ms * sample_rate / 1000.0))
    minimum_gain = 10.0 ** (-max_attenuation_db / 20.0)

    return TransientRemovalParams(
        enabled=enabled,
        attack_ms=attack_ms,
        release_ms=release_ms,
        threshold_ratio=threshold_ratio,
        rms_window_ms=rms_window_ms,
        max_attenuation_db=max_attenuation_db,
        attack=attack,
        release=release,
        rms_response=rms_response,
        minimum_gain=minimum_gain,
    )


@njit(fastmath=True, cache=True, nogil=True)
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
    filter_key: str = "transient_removal"
    is_prewarm: bool = False

    def __init__(self, frame_samples: int, channels: int, sample_rate: int, settings: dict) -> None:
        super().__init__(frame_samples, channels)
        self.sample_rate = sample_rate
        self._rms_squared = np.zeros(channels, dtype=np.float32)
        self._gain = np.ones(channels, dtype=np.float32)
        self.enabled = bool(settings.get("enabled", False))
        self._params = _create_transient_removal_params(self.enabled, settings, sample_rate)
        if self.enabled:
            self.request_prepare()

    def _apply_parameters(self, params: dict[str, Any]) -> None:
        settings_dict = {
            "attack_ms": params.get("attack_ms", self._params.attack_ms),
            "release_ms": params.get("release_ms", self._params.release_ms),
            "threshold_ratio": params.get("threshold_ratio", self._params.threshold_ratio),
            "rms_window_ms": params.get("rms_window_ms", self._params.rms_window_ms),
            "max_attenuation_db": params.get("max_attenuation_db", self._params.max_attenuation_db),
        }
        self._params = _create_transient_removal_params(self.enabled, settings_dict, self.sample_rate)

    def _build_runtime(self, gen: int) -> Any:
        """Compile Numba JIT kernel ahead of time on private scratch arrays."""
        key = ("transient_removal", self.frame_samples, self.channels)
        if key not in _COMPILED_KERNELS:
            scratch_in = np.zeros((self.frame_samples, self.channels), dtype=np.float32)
            scratch_out = np.zeros((self.frame_samples, self.channels), dtype=np.float32)
            scratch_rms = np.zeros(self.channels, dtype=np.float32)
            scratch_gain = np.ones(self.channels, dtype=np.float32)
            _transient_removal_frame(
                scratch_in,
                scratch_out,
                scratch_rms,
                scratch_gain,
                np.float32(self._params.attack),
                np.float32(self._params.release),
                np.float32(self._params.rms_response),
                np.float32(self._params.minimum_gain),
                np.float32(self._params.threshold_ratio),
            )
            _COMPILED_KERNELS.add(key)
        return True

    def _process_active(
        self, rt: Any, frame: np.ndarray, far_end_ref: Optional[np.ndarray] = None
    ) -> tuple[np.ndarray, Optional[float]]:
        params = self._params
        matrix, mono = self._matrix(frame)
        _transient_removal_frame(
            matrix,
            self._output,
            self._rms_squared,
            self._gain,
            np.float32(params.attack),
            np.float32(params.release),
            np.float32(params.rms_response),
            np.float32(params.minimum_gain),
            np.float32(params.threshold_ratio),
        )
        return self._result(mono), 0.0

    def _handle_active_reset(self, rt: Any) -> None:
        self._rms_squared.fill(0.0)
        self._gain.fill(1.0)

    def reset(self) -> None:
        super().reset()
        self._rms_squared.fill(0.0)
        self._gain.fill(1.0)
