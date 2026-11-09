"""WebRTC Automatic Gain Control (AGC2) filter node conforming to unified lifecycle."""
from __future__ import annotations

from typing import Any, Optional

import numpy as np

from dsp.base_filter import BaseFilter, FilterState, PrepareExecutor
from dsp.spare_runtime import SpareRuntimeManager
from dsp.filters.webrtc_apm import (
    WapStreamConfig,
    WebRTCAPMBinding,
    WebRTCAPMError,
    WebRTCAPMRuntime,
    get_webrtc_binding,
)
from utils.logger import get_logger


class WebRTCAGCFilter(BaseFilter):
    """WebRTC Gain Controller 2 (AGC2) filter.

    Provides level normalization, adaptive digital headroom control, and limiter protection.
    Operates in canonical 48000 Hz 10 ms frames (480 samples).
    Zero allocations on Tier-2 real-time audio thread.
    """

    filter_key: str = "webrtc_agc"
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
        self._fixed_gain_db = float(settings["fixed_gain_db"])
        self._adaptive_digital = bool(settings["adaptive_digital"])
        self._headroom_db = float(settings["headroom_db"])
        self._max_gain_db = float(settings["max_gain_db"])
        self._initial_gain_db = float(settings["initial_gain_db"])
        self._max_gain_change_db_per_sec = float(settings["max_gain_change_db_per_sec"])
        self._max_output_noise_dbfs = float(settings["max_output_noise_dbfs"])

        self._spare_mgr = SpareRuntimeManager()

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

    def _create_runtime_instance(self, binding: WebRTCAPMBinding) -> WebRTCAPMRuntime:
        cfg = binding.wap_config_default()
        cfg.gain_controller2_enabled = True
        cfg.gain_controller2_fixed_digital_gain_db = float(self._fixed_gain_db)
        cfg.gain_controller2_adaptive_digital_enabled = bool(self._adaptive_digital)
        cfg.gain_controller2_adaptive_digital_headroom_db = float(self._headroom_db)
        cfg.gain_controller2_adaptive_digital_max_gain_db = float(self._max_gain_db)
        cfg.gain_controller2_adaptive_digital_initial_gain_db = float(self._initial_gain_db)
        cfg.gain_controller2_adaptive_digital_max_gain_change_db_per_second = float(self._max_gain_change_db_per_sec)
        cfg.gain_controller2_adaptive_digital_max_output_noise_level_dbfs = float(self._max_output_noise_dbfs)

        handle = binding.wap_create_with_config(cfg)
        if not handle:
            raise WebRTCAPMError("Failed to create WebRTC APM instance for AGC.")

        scfg = WapStreamConfig(self.sample_rate, self.channels)
        err = binding.wap_initialize(handle, scfg, scfg, scfg, scfg)
        if err != 0:
            binding.wap_destroy(handle)
            raise WebRTCAPMError(f"Failed to initialize WebRTC APM stream for AGC (err: {err}).")

        return WebRTCAPMRuntime(
            binding=binding,
            handle=handle,
            frame_samples=self.frame_samples,
            channels=self.channels,
            sample_rate=self.sample_rate,
        )

    def _build_runtime(self, gen: int) -> WebRTCAPMRuntime:
        binding = get_webrtc_binding()
        if binding is None:
            raise WebRTCAPMError("WebRTC APM native library not available.")

        rt = self._create_runtime_instance(binding)
        self._spare_mgr.replenish(self, lambda: self._create_runtime_instance(binding), self._logger)
        return rt

    def _replenish_spare(self) -> None:
        binding = get_webrtc_binding()
        if binding is not None:
            self._spare_mgr.replenish(self, lambda: self._create_runtime_instance(binding), self._logger)

    def _handle_active_reset(self, rt: Any) -> None:
        """Swap to pre-built spare runtime on Tier-2 without RT allocation."""
        new_rt, swapped = self._spare_mgr.swap_on_reset(self, rt)
        if not swapped and isinstance(rt, WebRTCAPMRuntime):
            rt.in_buf.fill(0.0)
            rt.out_buf.fill(0.0)

    def _apply_parameters(self, params: dict[str, Any]) -> None:
        needs_reprepare = False
        if "fixed_gain_db" in params:
            val = float(params["fixed_gain_db"])
            if val != self._fixed_gain_db:
                self._fixed_gain_db = val
                needs_reprepare = True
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
            self.request_prepare(force=True)

    def _process_active(
        self,
        rt: WebRTCAPMRuntime,
        frame: np.ndarray,
        far_end_ref: Optional[np.ndarray] = None,
    ) -> tuple[np.ndarray, Optional[float]]:
        out, err = rt.process_stream(frame)
        if err != 0:
            self._enter_error_state(err)
            return frame, None
        return out, None

    def _free_runtime(self, rt: Any) -> None:
        if isinstance(rt, WebRTCAPMRuntime):
            rt.close()

    def release(self) -> None:
        super().release()
        spare = self._spare_mgr.clear()
        if spare is not None:
            self._free_runtime(spare)
