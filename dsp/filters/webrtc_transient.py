"""WebRTC Transient Suppressor filter node conforming to unified lifecycle."""
from __future__ import annotations

import math
from typing import Any, Optional

import numpy as np

from dsp.base_filter import BaseFilter, FilterState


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
        self.out_buf = np.zeros(frame_samples, dtype=np.float32)

    def process(self, frame: np.ndarray) -> np.ndarray:
        flat = frame.reshape(-1)
        n = flat.shape[0]
        alpha_env = self.alpha_env
        alpha_att = self.alpha_attack
        alpha_rel = self.alpha_release
        min_g = self.min_gain
        sens = self.sensitivity
        # Sensitivity maps to energy ratio threshold (higher sensitivity -> lower ratio threshold)
        threshold_ratio = max(1.5, 6.0 - 4.5 * sens)

        env = self.slow_env
        gain = self.current_gain
        out = self.out_buf

        for i in range(n):
            val = float(flat[i])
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

            out[i] = val * gain

        self.slow_env = env
        self.current_gain = gain
        return self.out_buf.reshape(frame.shape)

    def reset(self) -> None:
        self.current_gain = 1.0
        self.slow_env = 1e-4
        self.out_buf.fill(0.0)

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
        settings = settings or {}

        self.enabled = bool(settings.get("enabled", False))
        self._sensitivity = float(settings.get("sensitivity", 0.8))
        self._max_attenuation_db = float(settings.get("max_attenuation_db", 18.0))
        self._attack_ms = float(settings.get("attack_ms", 1.0))
        self._release_ms = float(settings.get("release_ms", 40.0))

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
        if rt is not None and hasattr(rt, "reset"):
            rt.reset()

    def _apply_parameters(self, params: dict[str, Any]) -> None:
        needs_reprepare = False
        for key in ("sensitivity", "max_attenuation_db", "attack_ms", "release_ms"):
            if key in params:
                attr = f"_{key}"
                val = float(params[key])
                if val != getattr(self, attr):
                    setattr(self, attr, val)
                    needs_reprepare = True

        if needs_reprepare:
            self.request_prepare()

    def _process_active(
        self,
        rt: WebRTCTransientRuntime,
        frame: np.ndarray,
        far_end_ref: Optional[np.ndarray] = None,
    ) -> tuple[np.ndarray, Optional[float]]:
        out = rt.process(frame)
        return out, None

    def _free_runtime(self, rt: Any) -> None:
        if rt is not None and hasattr(rt, "close"):
            rt.close()
