"""WebRTC Acoustic Echo Cancellation (AEC) filter node conforming to unified lifecycle."""

from __future__ import annotations

import ctypes
from typing import Any

from dsp.filters.webrtc.apm import (
    WebRTCAPMFilter,
    WebRTCAPMRuntime,
)
from dsp.filters.webrtc.bindings import (
    WapConfig,
    WebRTCAPMBinding,
)


class WebRTCAECFilter(WebRTCAPMFilter):
    """WebRTC Acoustic Echo Canceller (AEC3) filter.

    Operates in canonical 48000 Hz 10 ms frames (480 samples).
    Consumes capture audio alongside the physical speaker loopback reference stream.
    Zero allocations on Tier-2 real-time audio thread.
    """

    consumes_far_end_ref: bool = True
    filter_key: str = "webrtc_aec"

    def __init__(
        self,
        frame_samples: int = 480,
        channels: int = 1,
        sample_rate: int = 48000,
        settings: dict[str, Any] | None = None,
        *,
        auto_prepare: bool = True,
    ) -> None:
        settings = settings or {}
        super().__init__(
            frame_samples=frame_samples,
            channels=channels,
            sample_rate=sample_rate,
            settings=settings,
        )
        self._enforce_high_pass = bool(settings.get("enforce_high_pass", True))
        self._stream_delay_ms = int(settings.get("stream_delay_ms", 0))
        ref_dev = settings.get("reference_device")
        self._reference_device: str | None = str(ref_dev) if ref_dev is not None else None
        self._pending_delay_ms: int | None = None

        if auto_prepare and self.enabled:
            self.request_prepare()

    @property
    def reference_device(self) -> str | None:
        return self._reference_device

    def _apply_wap_config(self, cfg: WapConfig) -> None:
        cfg.echo_canceller_enabled = True
        cfg.echo_canceller_enforce_high_pass_filtering = self._enforce_high_pass

    def _init_runtime_instance(self, binding: WebRTCAPMBinding, handle: ctypes.c_void_p) -> None:
        if self._stream_delay_ms > 0:
            binding.wap_set_stream_delay_ms(handle, self._stream_delay_ms)

    def _apply_parameters(self, params: dict[str, Any]) -> None:
        needs_reprepare = False
        if "enforce_high_pass" in params:
            new_hp = bool(params["enforce_high_pass"])
            if new_hp != self._enforce_high_pass:
                self._enforce_high_pass = new_hp
                needs_reprepare = True

        if "stream_delay_ms" in params:
            new_delay = int(params["stream_delay_ms"])
            if new_delay != self._stream_delay_ms:
                self._stream_delay_ms = new_delay
                self._pending_delay_ms = new_delay

        if "reference_device" in params:
            self._reference_device = str(params["reference_device"] or "")

        if needs_reprepare:
            self._notify_config_changed()

    def _rearm_dynamic_params(self) -> None:
        self._pending_delay_ms = self._stream_delay_ms

    def _pre_process_runtime(self, rt: WebRTCAPMRuntime) -> None:
        pending_delay = self._pending_delay_ms
        if pending_delay is not None:
            self._pending_delay_ms = None
            rt.set_delay_ms(pending_delay)
