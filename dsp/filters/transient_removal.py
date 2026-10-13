"""Fast peak-to-RMS transient suppressor for mechanical impacts."""
from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np
from numba import njit
from dsp.base_filter import PreallocatedFrameFilter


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


@njit(fastmath=True, cache=True)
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
    def __init__(self, frame_samples, channels, sample_rate, settings) -> None:
        super().__init__(frame_samples, channels)
        self.sample_rate = sample_rate
        self._rms_squared = np.zeros(channels, dtype=np.float32)
        self._gain = np.ones(channels, dtype=np.float32)
        self._params = _create_transient_removal_params(settings["enabled"], settings, sample_rate)
        if self.enabled:
            self.trigger_prepare()

    @property
    def enabled(self) -> bool:
        return self._params.enabled

    def configure(self, path, value) -> None:
        params = self._params
        enabled = params.enabled
        settings_dict = {
            "attack_ms": params.attack_ms,
            "release_ms": params.release_ms,
            "threshold_ratio": params.threshold_ratio,
            "rms_window_ms": params.rms_window_ms,
            "max_attenuation_db": params.max_attenuation_db,
        }

        if path == "":
            if isinstance(value, dict) and "dsp" in value and "transient_removal" in value["dsp"]:
                tr = value["dsp"]["transient_removal"]
                enabled = tr.get("enabled", enabled)
                for k in settings_dict:
                    if k in tr:
                        settings_dict[k] = tr[k]
        elif path == "dsp.transient_removal.enabled":
            enabled = value
        elif path.startswith("dsp.transient_removal."):
            key = path.rsplit(".", 1)[1]
            if key in settings_dict:
                settings_dict[key] = value
        else:
            return

        new_params = _create_transient_removal_params(enabled, settings_dict, self.sample_rate)
        if new_params.enabled != params.enabled:
            if new_params.enabled:
                self._reset_pending = True
        if new_params.enabled and not self.is_ready:
            self.trigger_prepare()
        self._params = new_params

    def _prepare(self) -> None:
        """Compile Numba JIT kernel ahead of time with zeroed buffers."""
        dummy = np.zeros((self.frame_samples, self.channels), dtype=np.float32)
        _transient_removal_frame(
            dummy,
            self._output,
            self._rms_squared,
            self._gain,
            np.float32(self._params.attack),
            np.float32(self._params.release),
            np.float32(self._params.rms_response),
            np.float32(self._params.minimum_gain),
            np.float32(self._params.threshold_ratio),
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

    def reset(self) -> None:
        self._rms_squared.fill(0.0)
        self._gain.fill(1.0)
