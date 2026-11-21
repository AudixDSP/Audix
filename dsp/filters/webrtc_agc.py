"""WebRTC Automatic Gain Control (AGC2) filter node conforming to unified lifecycle."""

from __future__ import annotations

from typing import Any, Optional

import numpy as np

from dsp.filters.webrtc_apm import (
    WapConfig,
    WebRTCAPMBinding,
    WebRTCAPMFilter,
    WebRTCAPMRuntime,
)


class WebRTCAGCFilter(WebRTCAPMFilter):
    """WebRTC Gain Controller 2 (AGC2) filter.

    Provides level normalization, adaptive digital headroom control, and limiter protection.
    Operates in canonical 48000 Hz 10 ms frames (480 samples).
    Zero allocations on Tier-2 real-time audio thread.
    """

    filter_key: str = "webrtc_agc"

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
        self._fixed_gain_db = float(settings["fixed_gain_db"])
        self._adaptive_digital = bool(settings["adaptive_digital"])
        self._headroom_db = float(settings["headroom_db"])
        self._max_gain_db = float(settings["max_gain_db"])
        self._initial_gain_db = float(settings["initial_gain_db"])
        self._max_gain_change_db_per_sec = float(settings["max_gain_change_db_per_sec"])
        self._max_output_noise_dbfs = float(settings["max_output_noise_dbfs"])
        self._pending_fixed_gain_db: float | None = None

        if self.enabled:
            self.request_prepare()

    @property
    def fixed_gain_db(self) -> float:
        return self._fixed_gain_db

    @property
    def adaptive_digital(self) -> bool:
        return self._adaptive_digital

    @property
    def headroom_db(self) -> float:
        return self._headroom_db

    @property
    def max_gain_db(self) -> float:
        return self._max_gain_db

    def _build_wap_config(self, binding: WebRTCAPMBinding) -> WapConfig:
        cfg = binding.wap_config_default()
        cfg.gain_controller2_enabled = True
        cfg.gain_controller2_fixed_digital_gain_db = float(self._fixed_gain_db)
        cfg.gain_controller2_adaptive_digital_enabled = bool(self._adaptive_digital)
        cfg.gain_controller2_adaptive_digital_headroom_db = float(self._headroom_db)
        cfg.gain_controller2_adaptive_digital_max_gain_db = float(self._max_gain_db)
        cfg.gain_controller2_adaptive_digital_initial_gain_db = float(self._initial_gain_db)
        cfg.gain_controller2_adaptive_digital_max_gain_change_db_per_second = float(self._max_gain_change_db_per_sec)
        cfg.gain_controller2_adaptive_digital_max_output_noise_level_dbfs = float(self._max_output_noise_dbfs)
        return cfg

    def _apply_parameters(self, params: dict[str, Any]) -> None:
        needs_reprepare = False
        if "fixed_gain_db" in params:
            val = float(params["fixed_gain_db"])
            if val != self._fixed_gain_db:
                self._fixed_gain_db = val
                self._pending_fixed_gain_db = val
        if "adaptive_digital" in params:
            val = bool(params["adaptive_digital"])
            if val != self._adaptive_digital:
                self._adaptive_digital = val
                needs_reprepare = True
        if "headroom_db" in params:
            val = float(params["headroom_db"])
            if val != self._headroom_db:
                self._headroom_db = val
                needs_reprepare = True
        if "max_gain_db" in params:
            val = float(params["max_gain_db"])
            if val != self._max_gain_db:
                self._max_gain_db = val
                needs_reprepare = True
        if "initial_gain_db" in params:
            val = float(params["initial_gain_db"])
            if val != self._initial_gain_db:
                self._initial_gain_db = val
                needs_reprepare = True
        if "max_gain_change_db_per_sec" in params:
            val = float(params["max_gain_change_db_per_sec"])
            if val != self._max_gain_change_db_per_sec:
                self._max_gain_change_db_per_sec = val
                needs_reprepare = True
        if "max_output_noise_dbfs" in params:
            val = float(params["max_output_noise_dbfs"])
            if val != self._max_output_noise_dbfs:
                self._max_output_noise_dbfs = val
                needs_reprepare = True

        if needs_reprepare:
            self._spare_mgr.invalidate(self._destroy_runtime)
            self.request_prepare(force=True)

    def _process_active(
        self,
        rt: WebRTCAPMRuntime,
        frame: np.ndarray,
        far_end_ref: Optional[np.ndarray] = None,
    ) -> tuple[np.ndarray, Optional[float]]:
        pending_gain = getattr(self, "_pending_fixed_gain_db", None)
        if pending_gain is not None:
            self._pending_fixed_gain_db = None
            rt.set_capture_fixed_post_gain(pending_gain)
        return super()._process_active(rt, frame, far_end_ref)
