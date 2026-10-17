"""WebRTC Automatic Gain Control (AGC2) filter node conforming to unified lifecycle."""
from __future__ import annotations

from typing import Any, Optional

import numpy as np

from dsp.base_filter import BaseFilter, FilterState, PrepareExecutor
from dsp.filters.webrtc_apm import (
    WapStreamConfig,
    WebRTCAPMBinding,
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
        settings = settings or {}

        self.enabled = bool(settings.get("enabled", False))
        self._fixed_gain_db = float(settings.get("fixed_gain_db", 0.0))
        self._adaptive_digital = bool(settings.get("adaptive_digital", True))
        self._headroom_db = float(settings.get("headroom_db", 5.0))
        self._max_gain_db = float(settings.get("max_gain_db", 30.0))
        self._initial_gain_db = float(settings.get("initial_gain_db", 15.0))
        self._max_gain_change_db_per_sec = float(settings.get("max_gain_change_db_per_sec", 6.0))
        self._max_output_noise_dbfs = float(settings.get("max_output_noise_dbfs", -50.0))

        self._spare_rt: Optional[WebRTCAPMRuntime] = None
        self._spare_gen: int = 0
        self._spare_consumed_gen: int = 0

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
            raise RuntimeError("Failed to create WebRTC APM instance for AGC.")

        scfg = WapStreamConfig(self.sample_rate, self.channels)
        err = binding.wap_initialize(handle, scfg, scfg, scfg, scfg)
        if err != 0:
            binding.wap_destroy(handle)
            raise RuntimeError(f"Failed to initialize WebRTC APM stream for AGC (err: {err}).")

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
            raise RuntimeError("WebRTC APM native library not available.")

        rt = self._create_runtime_instance(binding)
        try:
            spare = self._create_runtime_instance(binding)
            self._spare_rt = spare
            self._spare_gen += 1
            self._spare_consumed_gen = 0
        except Exception:
            pass
        return rt

    def _replenish_spare(self) -> None:
        binding = get_webrtc_binding()
        if self._spare_rt is None and binding is not None:
            try:
                spare = self._create_runtime_instance(binding)
                self._spare_rt = spare
                self._spare_gen += 1
            except Exception:
                pass

    def _handle_active_reset(self, rt: Any) -> None:
        """Swap to pre-built spare runtime on Tier-2 without RT allocation."""
        if self._spare_rt is not None and self._spare_gen != self._spare_consumed_gen:
            spare = self._spare_rt
            self._spare_consumed_gen = self._spare_gen
            self._spare_rt = None
            old_rt = self._rt
            self._rt = spare
            self._pending_rt = spare
            if old_rt is not None:
                self._graveyard.put_nowait(old_rt)
            PrepareExecutor.shared().submit_spare_replenish(self)
        elif rt is not None and hasattr(rt, "in_buf"):
            rt.in_buf.fill(0.0)
            rt.out_buf.fill(0.0)

    def _apply_parameters(self, params: dict[str, Any]) -> None:
        needs_reprepare = False
        for key in (
            "fixed_gain_db",
            "adaptive_digital",
            "headroom_db",
            "max_gain_db",
            "initial_gain_db",
            "max_gain_change_db_per_sec",
            "max_output_noise_dbfs",
        ):
            if key in params:
                attr = f"_{key}"
                val = type(getattr(self, attr))(params[key])
                if val != getattr(self, attr):
                    setattr(self, attr, val)
                    needs_reprepare = True

        if needs_reprepare:
            self.request_prepare()

    def _process_active(
        self,
        rt: WebRTCAPMRuntime,
        frame: np.ndarray,
        far_end_ref: Optional[np.ndarray] = None,
    ) -> tuple[np.ndarray, Optional[float]]:
        out = rt.process_stream(frame)
        return out, None

    def _free_runtime(self, rt: Any) -> None:
        if rt is not None and hasattr(rt, "close"):
            rt.close()

    def release(self) -> None:
        super().release()
        if self._spare_rt is not None:
            spare, self._spare_rt = self._spare_rt, None
            self._free_runtime(spare)
