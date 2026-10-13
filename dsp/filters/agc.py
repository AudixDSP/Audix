"""Slow RMS automatic gain control."""
from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np
from numba import njit
from dsp.base_filter import PreallocatedFrameFilter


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
    attack_ms = float(settings.get("attack_ms", 10.0))
    release_ms = float(settings.get("release_ms", 200.0))
    noise_gate_floor_db = float(settings.get("noise_gate_floor_db", -80.0))

    target = 10.0 ** (target_db / 20.0)
    max_gain = 10.0 ** (max_gain_db / 20.0)
    attack = math.exp(-1.0 / max(1.0, attack_ms * sample_rate / 1000.0))
    release = math.exp(-1.0 / max(1.0, release_ms * sample_rate / 1000.0))
    freeze_floor = 10.0 ** (noise_gate_floor_db / 10.0)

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


@njit(fastmath=True, cache=True)
def _agc_frame(matrix, output, rms_squared, gain, target, max_gain, attack, release, freeze_floor):
    rows = matrix.shape[0]
    channels = matrix.shape[1]
    for index in range(rows):
        for channel in range(channels):
            sample = matrix[index, channel]
            power = sample * sample
            envelope_coefficient = attack if power > rms_squared[channel] else release
            rms_squared[channel] = envelope_coefficient * rms_squared[channel] + (1.0 - envelope_coefficient) * power
            level = math.sqrt(max(0.0, rms_squared[channel]))
            if level > 1e-8:
                desired = target / level
                if desired > max_gain:
                    desired = max_gain
            else:
                desired = max_gain
            if rms_squared[channel] < freeze_floor and desired > gain[channel]:
                desired = gain[channel]
            gain_coefficient = attack if desired < gain[channel] else release
            gain[channel] = desired + gain_coefficient * (gain[channel] - desired)
            output[index, channel] = sample * gain[channel]


class AutoGainControl(PreallocatedFrameFilter):
    def __init__(self, frame_samples, channels, sample_rate, settings) -> None:
        super().__init__(frame_samples, channels)
        self.sample_rate = sample_rate
        self._rms_squared = np.zeros(channels, dtype=np.float32)
        self._gain = np.ones(channels, dtype=np.float32)
        self._params = _create_agc_params(settings["enabled"], settings, sample_rate)
        if self.enabled:
            self.trigger_prepare()

    @property
    def enabled(self) -> bool:
        return self._params.enabled

    def configure(self, path, value) -> None:
        params = self._params
        enabled = params.enabled
        settings_dict = {
            "target_db": params.target_db,
            "max_gain_db": params.max_gain_db,
            "attack_ms": params.attack_ms,
            "release_ms": params.release_ms,
            "noise_gate_floor_db": params.noise_gate_floor_db,
        }

        if path == "":
            if isinstance(value, dict) and "dsp" in value:
                agc = value["dsp"].get("agc", {})
                enabled = agc.get("enabled", enabled)
                for k in ("target_db", "max_gain_db", "attack_ms", "release_ms"):
                    if k in agc:
                        settings_dict[k] = agc[k]
                settings_dict["noise_gate_floor_db"] = value["dsp"].get("noise_gate", {}).get("floor_db", settings_dict["noise_gate_floor_db"])
        elif path == "dsp.agc.enabled":
            enabled = value
        elif path.startswith("dsp.agc."):
            key = path.rsplit(".", 1)[1]
            if key in settings_dict:
                settings_dict[key] = value
        elif path == "dsp.noise_gate.floor_db":
            settings_dict["noise_gate_floor_db"] = value
        else:
            return

        new_params = _create_agc_params(enabled, settings_dict, self.sample_rate)
        if new_params.enabled != params.enabled:
            if new_params.enabled:
                self._reset_pending = True
        if new_params.enabled and not self.is_ready:
            self.trigger_prepare()
        self._params = new_params

    def _prepare(self) -> None:
        """Compile Numba JIT kernel ahead of time with zeroed buffers."""
        dummy = np.zeros((self.frame_samples, self.channels), dtype=np.float32)
        _agc_frame(
            dummy,
            self._output,
            self._rms_squared,
            self._gain,
            np.float32(self._params.target),
            np.float32(self._params.max_gain),
            np.float32(self._params.attack),
            np.float32(self._params.release),
            np.float32(self._params.freeze_floor),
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

    def reset(self) -> None:
        self._rms_squared.fill(0.0)
        self._gain.fill(1.0)
