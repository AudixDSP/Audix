"""Envelope noise gate with per-channel attack, hold, and release state."""
from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np
from numba import njit
from dsp.base_filter import PreallocatedFrameFilter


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
        super().__init__(frame_samples, channels)
        self.sample_rate = sample_rate
        self._gain = np.zeros(channels, dtype=np.float32)
        self._hold = np.zeros(channels, dtype=np.int32)
        self._rms_squared = np.zeros(channels, dtype=np.float32)
        self._params = _create_noise_gate_params(settings["enabled"], settings, sample_rate)
        self._gain.fill(self._params.floor_gain)
        if self.enabled:
            self.trigger_prepare()

    @property
    def enabled(self) -> bool:
        return self._params.enabled

    def configure(self, path, value) -> None:
        params = self._params
        enabled = params.enabled
        settings_dict = {
            "threshold_db": params.threshold_db,
            "floor_db": params.floor_db,
            "attack_ms": params.attack_ms,
            "hold_ms": params.hold_ms,
            "release_ms": params.release_ms,
        }

        if path == "":
            if isinstance(value, dict) and "dsp" in value and "noise_gate" in value["dsp"]:
                ng = value["dsp"]["noise_gate"]
                enabled = ng.get("enabled", enabled)
                for k in settings_dict:
                    if k in ng:
                        settings_dict[k] = ng[k]
        elif path == "dsp.noise_gate.enabled":
            enabled = value
        elif path.startswith("dsp.noise_gate."):
            key = path.rsplit(".", 1)[1]
            if key in settings_dict:
                settings_dict[key] = value
        else:
            return

        new_params = _create_noise_gate_params(enabled, settings_dict, self.sample_rate)
        if new_params.enabled != params.enabled:
            if new_params.enabled:
                self._reset_pending = True
        if new_params.enabled and not self.is_ready:
            self.trigger_prepare()
        self._params = new_params

    def _prepare(self) -> None:
        """Compile Numba JIT kernel ahead of time with zeroed buffers."""
        dummy = np.zeros((self.frame_samples, self.channels), dtype=np.float32)
        _noise_gate_frame(
            dummy,
            self._output,
            self._gain,
            self._hold,
            self._rms_squared,
            np.float32(self._params.threshold),
            np.float32(self._params.floor_gain),
            np.float32(self._params.attack),
            np.float32(self._params.release),
            np.int32(self._params.hold_samples),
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

    def reset(self) -> None:
        self._gain.fill(self._params.floor_gain)
        self._hold.fill(0)
        self._rms_squared.fill(0.0)
