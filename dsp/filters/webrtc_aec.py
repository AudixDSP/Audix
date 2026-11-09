"""WebRTC Acoustic Echo Cancellation (AEC) filter node conforming to unified lifecycle."""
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


class WebRTCAECFilter(BaseFilter):
    """WebRTC Acoustic Echo Canceller (AEC3) filter.

    Operates in canonical 48000 Hz 10 ms frames (480 samples).
    Consumes capture audio alongside the physical speaker loopback reference stream.
    Zero allocations on Tier-2 real-time audio thread.
    """

    filter_key: str = "webrtc_aec"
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
        self._enforce_high_pass = bool(settings["enforce_high_pass"])
        self._stream_delay_ms = int(settings["stream_delay_ms"])
        self._reference_device = str(settings["reference_device"])

        self._spare_mgr = SpareRuntimeManager()

        if self.enabled:
            self.request_prepare()

    @property
    def enforce_high_pass(self) -> bool:
        return self._enforce_high_pass

    @property
    def stream_delay_ms(self) -> int:
        return self._stream_delay_ms

    @property
    def reference_device(self) -> str:
        return self._reference_device

    def _create_runtime_instance(self, binding: WebRTCAPMBinding) -> WebRTCAPMRuntime:
        cfg = binding.wap_config_default()
        cfg.echo_canceller_enabled = True
        cfg.echo_canceller_enforce_high_pass_filtering = self._enforce_high_pass

        handle = binding.wap_create_with_config(cfg)
        if not handle:
            raise WebRTCAPMError("Failed to create WebRTC APM instance for AEC.")

        scfg = WapStreamConfig(self.sample_rate, self.channels)
        err = binding.wap_initialize(handle, scfg, scfg, scfg, scfg)
        if err != 0:
            binding.wap_destroy(handle)
            raise WebRTCAPMError(f"Failed to initialize WebRTC APM stream for AEC (err: {err}).")

        if self._stream_delay_ms > 0:
            binding.wap_set_stream_delay_ms(handle, self._stream_delay_ms)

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
            rt.rev_in_buf.fill(0.0)
            rt.rev_out_buf.fill(0.0)

    def _apply_parameters(self, params: dict[str, Any]) -> None:
        needs_reprepare = False
        if "enforce_high_pass" in params:
            new_hp = bool(params["enforce_high_pass"])
            if new_hp != self._enforce_high_pass:
                self._enforce_high_pass = new_hp
                needs_reprepare = True

        if "stream_delay_ms" in params:
            self._stream_delay_ms = int(params["stream_delay_ms"])
            if isinstance(self._rt, WebRTCAPMRuntime):
                self._rt.set_delay_ms(self._stream_delay_ms)

        if "reference_device" in params:
            self._reference_device = str(params["reference_device"] or "")

        if needs_reprepare:
            self.request_prepare(force=True)

    def _process_active(
        self,
        rt: WebRTCAPMRuntime,
        frame: np.ndarray,
        far_end_ref: Optional[np.ndarray] = None,
    ) -> tuple[np.ndarray, Optional[float]]:
        if far_end_ref is not None:
            err = rt.process_reverse_stream(far_end_ref)
            if err != 0:
                self._enter_error_state(err)
                return frame, None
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
