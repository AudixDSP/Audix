"""WebRTC Acoustic Echo Cancellation (AEC) filter node conforming to unified lifecycle."""

from __future__ import annotations

import ctypes
from typing import Any, Optional

import numpy as np

from dsp.filters.webrtc_apm import (
    WapConfig,
    WapStats,
    WebRTCAPMBinding,
    WebRTCAPMFilter,
    WebRTCAPMRuntime,
)


class WebRTCAECFilter(WebRTCAPMFilter):
    consumes_far_end_ref: bool = True
    """WebRTC Acoustic Echo Canceller (AEC3) filter.

    Operates in canonical 48000 Hz 10 ms frames (480 samples).
    Consumes capture audio alongside the physical speaker loopback reference stream.
    Zero allocations on Tier-2 real-time audio thread.
    """

    filter_key: str = "webrtc_aec"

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
        self._enforce_high_pass = bool(settings["enforce_high_pass"])
        self._stream_delay_ms = int(settings["stream_delay_ms"])
        self._reference_device: str | None = str(settings["reference_device"]) if settings.get("reference_device") is not None else None
        self._pending_delay_ms: int | None = None

        if self.enabled:
            self.request_prepare()

    @property
    def enforce_high_pass(self) -> bool:
        return self._enforce_high_pass

    @property
    def stream_delay_ms(self) -> int:
        return self._stream_delay_ms

    @property
    def reference_device(self) -> str | None:
        return self._reference_device

    @reference_device.setter
    def reference_device(self, value: str | None) -> None:
        self._reference_device = value

    def get_statistics(self) -> Optional[WapStats]:
        """Return the latest Tier-2 published APM statistics snapshot (thread-safe)."""
        return getattr(self, "_last_stats", None)

    def _build_wap_config(self, binding: WebRTCAPMBinding) -> WapConfig:
        cfg = binding.wap_config_default()
        cfg.echo_canceller_enabled = True
        cfg.echo_canceller_enforce_high_pass_filtering = self._enforce_high_pass
        return cfg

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
            self._stream_delay_ms = int(params["stream_delay_ms"])
            self._pending_delay_ms = self._stream_delay_ms

        if "reference_device" in params:
            self._reference_device = str(params["reference_device"] or "")

        if needs_reprepare:
            self._spare_mgr.invalidate(self._destroy_runtime)
            self.request_prepare(force=True)

    def _process_active(
        self,
        rt: WebRTCAPMRuntime,
        frame: np.ndarray,
        far_end_ref: Optional[np.ndarray] = None,
    ) -> tuple[np.ndarray, Optional[float]]:
        pending_delay = getattr(self, "_pending_delay_ms", None)
        if pending_delay is not None:
            self._pending_delay_ms = None
            rt.set_delay_ms(pending_delay)
        out, vad = super()._process_active(rt, frame, far_end_ref)
        stats_ctr = getattr(self, "_stats_frame_counter", 0) + 1
        if stats_ctr >= 20:
            self._stats_frame_counter = 0
            self._last_stats = rt.get_statistics()
        else:
            self._stats_frame_counter = stats_ctr
        return out, vad
