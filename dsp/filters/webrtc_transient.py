"""WebRTC Transient Suppressor filter node conforming to unified lifecycle."""
from __future__ import annotations

import math
from typing import Any, Optional

import numpy as np
from numba import njit

from dsp.base_filter import BaseFilter, FilterState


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


class WebRTCTransientRuntime:
    """Zero-allocation runtime for impulsive transient, click, and pop suppression."""

    def __init__(
        self,
        frame_samples: int = 480,
        channels: int = 1,
        sample_rate: int = 48000,
        sensitivity: float = 0.8,
        max_attenuation_db: float = 18.0,
        attack_ms: float = 1.0,
        release_ms: float = 40.0,
    ) -> None:
        self.frame_samples = frame_samples
        self.channels = channels
        self.sample_rate = sample_rate

        self.sensitivity = float(sensitivity)
        self.max_attenuation_db = float(max_attenuation_db)
        self.min_gain = float(10.0 ** (-max_attenuation_db / 20.0))

        # Time constants
        dt = 1.0 / sample_rate
        self.alpha_attack = float(math.exp(-dt / max(attack_ms * 0.001, 1e-5)))
        self.alpha_release = float(math.exp(-dt / max(release_ms * 0.001, 1e-4)))
        self.alpha_env = float(math.exp(-dt / 0.020))  # 20ms slow moving envelope

        # State registers
        self.current_gain = 1.0
        self.slow_env = 1e-4

        # Pre-allocated scratch buffers
        shape = (frame_samples, channels) if channels > 1 else (frame_samples, 1) if channels == 1 else (frame_samples,)
        self.out_buf = np.zeros(shape, dtype=np.float32)
        self.out_buf_1d = np.zeros(frame_samples, dtype=np.float32)

        # Pre-warm JIT kernels
        _dummy_2d = np.zeros((2, 1), dtype=np.float32)
        _dummy_o2d = np.zeros((2, 1), dtype=np.float32)
        _webrtc_transient_core(_dummy_2d, _dummy_o2d, 2, 1, 0.9, 0.1, 0.1, 0.1, 2.0, 1e-4, 1.0)
        _dummy_1d = np.zeros(2, dtype=np.float32)
        _dummy_o1d = np.zeros(2, dtype=np.float32)
        _webrtc_transient_core_1d(_dummy_1d, _dummy_o1d, 2, 0.9, 0.1, 0.1, 0.1, 2.0, 1e-4, 1.0)

    def process(self, frame: np.ndarray) -> np.ndarray:
        alpha_env = self.alpha_env
        alpha_att = self.alpha_attack
        alpha_rel = self.alpha_release
        min_g = self.min_gain
        sens = self.sensitivity
        threshold_ratio = max(1.5, 6.0 - 4.5 * sens)

        if frame.ndim == 2:
            if self.out_buf.shape != frame.shape:
                self.out_buf = np.zeros(frame.shape, dtype=np.float32)
            self.slow_env, self.current_gain = _webrtc_transient_core(
                frame,
                self.out_buf,
                frame.shape[0],
                frame.shape[1],
                alpha_env,
                alpha_att,
                alpha_rel,
                min_g,
                threshold_ratio,
                self.slow_env,
                self.current_gain,
            )
            return self.out_buf
        else:
            if self.out_buf_1d.shape != frame.shape:
                self.out_buf_1d = np.zeros(frame.shape, dtype=np.float32)
            self.slow_env, self.current_gain = _webrtc_transient_core_1d(
                frame,
                self.out_buf_1d,
                frame.shape[0],
                alpha_env,
                alpha_att,
                alpha_rel,
                min_g,
                threshold_ratio,
                self.slow_env,
                self.current_gain,
            )
            return self.out_buf_1d

    def reset(self) -> None:
        self.current_gain = 1.0
        self.slow_env = 1e-4
        self.out_buf.fill(0.0)
        self.out_buf_1d.fill(0.0)

    def close(self) -> None:
        pass


class WebRTCTransientFilter(BaseFilter):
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
        super().__init__(frame_samples=frame_samples, channels=channels)
        self.sample_rate = sample_rate
        self.enabled = bool(settings["enabled"])
        self._sensitivity = float(settings["sensitivity"])
        self._max_attenuation_db = float(settings["max_attenuation_db"])
        self._attack_ms = float(settings["attack_ms"])
        self._release_ms = float(settings["release_ms"])

        if self.enabled:
            self.request_prepare()

    @property
    def sensitivity(self) -> float:
        return self._sensitivity

    @property
    def max_attenuation_db(self) -> float:
        return self._max_attenuation_db

    def _build_runtime(self, gen: int) -> WebRTCTransientRuntime:
        return WebRTCTransientRuntime(
            frame_samples=self.frame_samples,
            channels=self.channels,
            sample_rate=self.sample_rate,
            sensitivity=self._sensitivity,
            max_attenuation_db=self._max_attenuation_db,
            attack_ms=self._attack_ms,
            release_ms=self._release_ms,
        )

    def _handle_active_reset(self, rt: Any) -> None:
        if isinstance(rt, WebRTCTransientRuntime):
            rt.reset()

    def _apply_parameters(self, params: dict[str, Any]) -> None:
        needs_reprepare = False
        if "sensitivity" in params:
            val = float(params["sensitivity"])
            if val != self._sensitivity:
                self._sensitivity = val
                needs_reprepare = True
        if "max_attenuation_db" in params:
            val = float(params["max_attenuation_db"])
            if val != self._max_attenuation_db:
                self._max_attenuation_db = val
                needs_reprepare = True
        if "attack_ms" in params:
            val = float(params["attack_ms"])
            if val != self._attack_ms:
                self._attack_ms = val
                needs_reprepare = True
        if "release_ms" in params:
            val = float(params["release_ms"])
            if val != self._release_ms:
                self._release_ms = val
                needs_reprepare = True

        if needs_reprepare:
            self.request_prepare(force=True)

    def _process_active(
        self,
        rt: WebRTCTransientRuntime,
        frame: np.ndarray,
        far_end_ref: Optional[np.ndarray] = None,
    ) -> tuple[np.ndarray, Optional[float]]:
        out = rt.process(frame)
        return out, None

    def _free_runtime(self, rt: Any) -> None:
        if isinstance(rt, WebRTCTransientRuntime):
            rt.close()
