"""WebRTC Transient Suppressor filter node conforming to unified lifecycle."""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass
import math
from typing import Any, Optional

import numpy as np
from numba import njit

from dsp.numba_filter import NumbaFilter


@njit(fastmath=True, cache=True, nogil=True)
def _webrtc_transient_core(
    matrix: np.ndarray,
    output: np.ndarray,
    rows: int,
    channels: int,
    alpha_env: float,
    alpha_att: float,
    alpha_rel: float,
    min_g: float,
    threshold_ratio: float,
    env: float,
    gain: float,
) -> tuple[float, float]:
    for i in range(rows):
        val = matrix[i, 0]
        abs_val = abs(val)

        # Update slow background baseline envelope
        env = alpha_env * env + (1.0 - alpha_env) * abs_val
        baseline = max(env, 1e-5)

        # Check for transient spike relative to baseline
        ratio = abs_val / baseline
        if ratio > threshold_ratio:
            # Target gain attenuates spike proportionally
            excess = ratio / threshold_ratio
            target_gain = max(min_g, 1.0 / excess)
        else:
            target_gain = 1.0

        # Smooth gain with attack/release dynamics
        if target_gain < gain:
            gain = alpha_att * gain + (1.0 - alpha_att) * target_gain
        else:
            gain = alpha_rel * gain + (1.0 - alpha_rel) * target_gain

        for ch in range(channels):
            output[i, ch] = matrix[i, ch] * gain

    return env, gain


@njit(fastmath=True, cache=True, nogil=True)
def _webrtc_transient_core_1d(
    matrix: np.ndarray,
    output: np.ndarray,
    rows: int,
    alpha_env: float,
    alpha_att: float,
    alpha_rel: float,
    min_g: float,
    threshold_ratio: float,
    env: float,
    gain: float,
) -> tuple[float, float]:
    for i in range(rows):
        val = matrix[i]
        abs_val = abs(val)

        # Update slow background baseline envelope
        env = alpha_env * env + (1.0 - alpha_env) * abs_val
        baseline = max(env, 1e-5)

        # Check for transient spike relative to baseline
        ratio = abs_val / baseline
        if ratio > threshold_ratio:
            # Target gain attenuates spike proportionally
            excess = ratio / threshold_ratio
            target_gain = max(min_g, 1.0 / excess)
        else:
            target_gain = 1.0

        # Smooth gain with attack/release dynamics
        if target_gain < gain:
            gain = alpha_att * gain + (1.0 - alpha_att) * target_gain
        else:
            gain = alpha_rel * gain + (1.0 - alpha_rel) * target_gain

        output[i] = val * gain

    return env, gain


@dataclass(frozen=True)
class WebRTCTransientParams:
    strength: float
    threshold: float
    attack_ms: float
    release_ms: float
    reduction_db: float
    sensitivity: float
    max_attenuation_db: float
    min_gain: float
    alpha_attack: float
    alpha_release: float
    alpha_env: float
    threshold_ratio: float


def _calc_transient_params(settings: dict[str, Any], sample_rate: int) -> WebRTCTransientParams:
    sens = float(settings.get("sensitivity", settings.get("strength", 0.8)))
    strength = float(settings.get("strength", sens))
    max_att = float(settings.get("max_attenuation_db", settings.get("reduction_db", 18.0)))
    reduction = float(settings.get("reduction_db", max_att))
    thresh = float(settings.get("threshold", 0.0))
    attack = float(settings.get("attack_ms", 1.0))
    release = float(settings.get("release_ms", 40.0))

    min_g = float(10.0 ** (-max_att / 20.0))
    dt = 1.0 / max(float(sample_rate), 1.0)
    alpha_att = float(math.exp(-dt / max(attack * 0.001, 1e-5)))
    alpha_rel = float(math.exp(-dt / max(release * 0.001, 1e-4)))
    alpha_env = float(math.exp(-dt / 0.020))
    threshold_ratio = max(1.5, 6.0 - 4.5 * sens) if thresh == 0.0 else thresh

    return WebRTCTransientParams(
        strength=strength,
        threshold=thresh,
        attack_ms=attack,
        release_ms=release,
        reduction_db=reduction,
        sensitivity=sens,
        max_attenuation_db=max_att,
        min_gain=min_g,
        alpha_attack=alpha_att,
        alpha_release=alpha_rel,
        alpha_env=alpha_env,
        threshold_ratio=threshold_ratio,
    )


class WebRTCTransientFilter(NumbaFilter):
    """Impulsive transient, click, and keyboard-tap suppressor.

    Operates in canonical 48000 Hz 10 ms frames (480 samples).
    Zero allocations on Tier-2 real-time audio thread.
    """

    filter_key: str = "webrtc_transient"
    reports_vad: bool = False
    is_prewarm: bool = False

    def __init__(
        self,
        frame_samples: int = 480,
        channels: int = 1,
        sample_rate: int = 48000,
        settings: dict[str, Any] | None = None,
    ) -> None:
        settings = settings or {}
        super().__init__(
            frame_samples=frame_samples,
            channels=channels,
            sample_rate=sample_rate,
            settings=settings,
        )

    def _create_params(self, settings: dict[str, Any]) -> WebRTCTransientParams:
        return _calc_transient_params(settings, self.sample_rate)

    def _allocate_state(self) -> None:
        self.prev_energy = np.zeros(self.channels, dtype=np.float32)
        self.fast_env = np.zeros(self.channels, dtype=np.float32)
        self.slow_env = np.zeros(self.channels, dtype=np.float32)
        self.hold_counter = np.zeros(self.channels, dtype=np.int32)
        self.current_gain: float = 1.0
        self.env: float = 1e-4

    def _reset_state(self) -> None:
        self.prev_energy.fill(0.0)
        self.fast_env.fill(0.0)
        self.slow_env.fill(1e-4)
        self.hold_counter.fill(0)
        self.current_gain = 1.0
        self.env = 1e-4
        self._output.fill(0.0)

    def _prewarm_numba(self) -> None:
        """Prewarm _webrtc_transient_core and _webrtc_transient_core_1d JIT kernels."""
        _dummy_2d = np.zeros((2, 1), dtype=np.float32)
        _dummy_o2d = np.zeros((2, 1), dtype=np.float32)
        _webrtc_transient_core(_dummy_2d, _dummy_o2d, 2, 1, 0.9, 0.1, 0.1, 0.1, 2.0, 1e-4, 1.0)
        _dummy_1d = np.zeros(2, dtype=np.float32)
        _dummy_o1d = np.zeros(2, dtype=np.float32)
        _webrtc_transient_core_1d(_dummy_1d, _dummy_o1d, 2, 0.9, 0.1, 0.1, 0.1, 2.0, 1e-4, 1.0)

    def _compile_kernel(self) -> None:
        self._prewarm_numba()

    def _build_runtime(self, gen: int) -> Any:
        self._prewarm_numba()
        return True

    def apply_config(self, config: dict[str, Any]) -> None:
        """Update scalar parameters atomically without triggering _request_prepare()."""
        self._apply_parameters(config)

    def _apply_parameters(self, params: dict[str, Any]) -> None:
        if dataclasses.is_dataclass(self._params):
            current = dataclasses.asdict(self._params)
            p = dict(params)
            if "strength" in p and "sensitivity" not in p:
                p["sensitivity"] = p["strength"]
            elif "sensitivity" in p and "strength" not in p:
                p["strength"] = p["sensitivity"]
            if "reduction_db" in p and "max_attenuation_db" not in p:
                p["max_attenuation_db"] = p["reduction_db"]
            elif "max_attenuation_db" in p and "reduction_db" not in p:
                p["reduction_db"] = p["max_attenuation_db"]
            current.update(p)
            current["enabled"] = self.enabled
            self._params = self._create_params(current)

    def _process_active(
        self, rt: Any, frame: np.ndarray, far_end_ref: Optional[np.ndarray] = None
    ) -> tuple[np.ndarray, Optional[float]]:
        matrix, mono = self._matrix(frame)
        p = self._params

        if mono:
            self.env, self.current_gain = _webrtc_transient_core_1d(
                matrix[:, 0],
                self._output[:, 0],
                self.frame_samples,
                p.alpha_env,
                p.alpha_attack,
                p.alpha_release,
                p.min_gain,
                p.threshold_ratio,
                self.env,
                self.current_gain,
            )
        else:
            self.env, self.current_gain = _webrtc_transient_core(
                matrix,
                self._output,
                self.frame_samples,
                self.channels,
                p.alpha_env,
                p.alpha_attack,
                p.alpha_release,
                p.min_gain,
                p.threshold_ratio,
                self.env,
                self.current_gain,
            )

        return self._result(mono), None

    @property
    def sensitivity(self) -> float:
        return self._params.sensitivity

    @property
    def strength(self) -> float:
        return self._params.strength

    @property
    def max_attenuation_db(self) -> float:
        return self._params.max_attenuation_db

    @property
    def reduction_db(self) -> float:
        return self._params.reduction_db

    @property
    def attack_ms(self) -> float:
        return self._params.attack_ms

    @property
    def release_ms(self) -> float:
        return self._params.release_ms

    @property
    def threshold(self) -> float:
        return self._params.threshold
