"""WebRTC Acoustic Echo Cancellation (AEC) filter node conforming to unified lifecycle."""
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
        settings = settings or {}

        self.enabled = bool(settings.get("enabled", False))
        self._enforce_high_pass = bool(settings.get("enforce_high_pass", True))
        self._stream_delay_ms = int(settings.get("stream_delay_ms", 0))
        self._reference_device = str(settings.get("reference_device", "") or "")

        self._spare_rt: Optional[WebRTCAPMRuntime] = None
        self._spare_gen: int = 0
        self._spare_consumed_gen: int = 0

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
            raise RuntimeError("Failed to create WebRTC APM instance for AEC.")

        scfg = WapStreamConfig(self.sample_rate, self.channels)
        err = binding.wap_initialize(handle, scfg, scfg, scfg, scfg)
        if err != 0:
            binding.wap_destroy(handle)
            raise RuntimeError(f"Failed to initialize WebRTC APM stream for AEC (err: {err}).")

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
            if self._rt is not None and hasattr(self._rt, "set_delay_ms"):
                self._rt.set_delay_ms(self._stream_delay_ms)

        if "reference_device" in params:
            self._reference_device = str(params["reference_device"] or "")

        if needs_reprepare:
            self.request_prepare()

    def _process_active(
        self,
        rt: WebRTCAPMRuntime,
        frame: np.ndarray,
        far_end_ref: Optional[np.ndarray] = None,
    ) -> tuple[np.ndarray, Optional[float]]:
        if far_end_ref is not None:
            rt.process_reverse_stream(far_end_ref)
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
