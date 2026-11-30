"""WebRTC Audio Processing Module (APM) runtime, shared session, and base filter."""

from __future__ import annotations

import ctypes
from typing import Any

import numpy as np

from dsp.base_filter import SpareRuntimeFilter
from dsp.filters.webrtc.bindings import (
    WapConfig,
    WapError,
    WapStats,
    WapStreamConfig,
    WebRTCAPMBinding,
    WebRTCAPMError,
    get_webrtc_binding,
)
from dsp.types import FilterState
from utils.logger import get_logger


class WebRTCAPMRuntime:
    """Encapsulates a native WapAudioProcessing handle and pre-allocated zero-allocation scratch buffers."""

    def __init__(
        self,
        binding: WebRTCAPMBinding,
        handle: ctypes.c_void_p,
        frame_samples: int = 480,
        channels: int = 1,
        sample_rate: int = 48000,
    ) -> None:
        self.binding = binding
        self._lib = binding
        self.handle: Any = handle
        self.frame_samples = frame_samples
        self.channels = channels
        self.sample_rate = sample_rate

        self.stream_cfg = WapStreamConfig(sample_rate, channels)

        # Planar capture buffers (channels, frame_samples) and pointer arrays (Tier-2 zero heap allocations)
        self.in_buf = np.zeros((channels, frame_samples), dtype=np.float32)
        self.out_buf = np.zeros((channels, frame_samples), dtype=np.float32)
        self.in_ptrs = (ctypes.POINTER(ctypes.c_float) * channels)(*[self.in_buf[ch].ctypes.data_as(ctypes.POINTER(ctypes.c_float)) for ch in range(channels)])
        self.out_ptrs = (ctypes.POINTER(ctypes.c_float) * channels)(*[self.out_buf[ch].ctypes.data_as(ctypes.POINTER(ctypes.c_float)) for ch in range(channels)])

        # Planar reverse (speaker loopback reference) buffers and pointer arrays
        self.rev_in_buf = np.zeros((channels, frame_samples), dtype=np.float32)
        self.rev_out_buf = np.zeros((channels, frame_samples), dtype=np.float32)
        self.rev_in_ptrs = (ctypes.POINTER(ctypes.c_float) * channels)(*[self.rev_in_buf[ch].ctypes.data_as(ctypes.POINTER(ctypes.c_float)) for ch in range(channels)])
        self.rev_out_ptrs = (ctypes.POINTER(ctypes.c_float) * channels)(*[self.rev_out_buf[ch].ctypes.data_as(ctypes.POINTER(ctypes.c_float)) for ch in range(channels)])

        # Preallocated return buffers matching 1D and 2D frame shapes
        self._ret_buf_1d = np.zeros(frame_samples, dtype=np.float32)
        self._ret_buf_2d = np.zeros((frame_samples, channels), dtype=np.float32)

        # Ping-pong WapStats structs for zero-allocation Tier-2 statistics snapshots
        self._stats_bufs = (WapStats(), WapStats())
        self._stats_idx = 0

        self._closed = False

    def reset(self) -> None:
        """Zero out pre-allocated planar scratch buffers and return arrays."""
        self.in_buf.fill(0.0)
        self.out_buf.fill(0.0)
        self.rev_in_buf.fill(0.0)
        self.rev_out_buf.fill(0.0)
        self._ret_buf_1d.fill(0.0)
        self._ret_buf_2d.fill(0.0)

    def process_stream(self, frame: np.ndarray) -> tuple[np.ndarray, int]:
        """Process forward capture frame in-place with zero memory allocation.

        Returns:
            tuple[np.ndarray, int]: (processed_frame, error_code).
        """
        if self._closed or not self.handle:
            return frame, WapError.NullPointer
        if frame.shape[0] != self.frame_samples:
            return frame, WapError.BadDataLength

        if frame.ndim == 1:
            for ch in range(self.channels):
                np.copyto(self.in_buf[ch], frame)
        else:
            in_cols = frame.shape[1]
            for ch in range(self.channels):
                col = ch if ch < in_cols else 0
                np.copyto(self.in_buf[ch], frame[:, col])

        err = int(
            self._lib.wap_process_stream_f32(
                self.handle,
                self.in_ptrs,
                self.stream_cfg,
                self.stream_cfg,
                self.out_ptrs,
            )
        )
        if err != 0:
            return frame, err

        np.nan_to_num(self.out_buf, copy=False, nan=0.0, posinf=0.0, neginf=0.0)

        if frame.ndim == 1:
            np.copyto(self._ret_buf_1d, self.out_buf[0])
            return self._ret_buf_1d, 0
        else:
            for ch in range(min(self.channels, frame.shape[1])):
                np.copyto(self._ret_buf_2d[:, ch], self.out_buf[ch])
            return self._ret_buf_2d, 0

    def process_reverse_stream(self, ref_frame: np.ndarray) -> int:
        """Process reverse (render reference) frame in-place with zero memory allocation.

        Returns:
            int: Status code from native wap_process_reverse_stream_f32 (0 on success).
        """
        if self._closed or not self.handle:
            return WapError.NullPointer
        if ref_frame.shape[0] != self.frame_samples:
            return WapError.BadDataLength

        if ref_frame.ndim == 1:
            for ch in range(self.channels):
                np.copyto(self.rev_in_buf[ch], ref_frame)
        else:
            ref_cols = ref_frame.shape[1]
            for ch in range(self.channels):
                col = ch if ch < ref_cols else 0
                np.copyto(self.rev_in_buf[ch], ref_frame[:, col])

        err = int(
            self._lib.wap_process_reverse_stream_f32(
                self.handle,
                self.rev_in_ptrs,
                self.stream_cfg,
                self.stream_cfg,
                self.rev_out_ptrs,
            )
        )
        return err

    def get_statistics(self) -> WapStats | None:
        if self._closed or not self.handle:
            return None
        stats = self._stats_bufs[self._stats_idx]
        err = self._lib.wap_get_statistics(self.handle, ctypes.byref(stats))
        if err != 0:
            return None
        self._stats_idx ^= 1
        return stats

    def set_delay_ms(self, delay_ms: int) -> int:
        if self._closed or not self.handle:
            return WapError.NullPointer
        return int(self.binding.wap_set_stream_delay_ms(self.handle, int(delay_ms)))

    def stream_delay_ms(self) -> int:
        if self._closed or not self.handle:
            return 0
        return int(self.binding.wap_stream_delay_ms(self.handle))

    def set_stream_analog_level(self, level: int) -> int:
        if self._closed or not self.handle or not self.binding.wap_set_stream_analog_level:
            return WapError.NullPointer
        return int(self.binding.wap_set_stream_analog_level(self.handle, int(level)))

    def recommended_stream_analog_level(self) -> int:
        if self._closed or not self.handle or not self.binding.wap_recommended_stream_analog_level:
            return 0
        return int(self.binding.wap_recommended_stream_analog_level(self.handle))

    def set_capture_pre_gain(self, gain: float) -> int:
        if self._closed or not self.handle or not self.binding.wap_set_capture_pre_gain:
            return WapError.NullPointer
        return int(self.binding.wap_set_capture_pre_gain(self.handle, float(gain)))

    def set_capture_post_gain(self, gain: float) -> int:
        if self._closed or not self.handle or not self.binding.wap_set_capture_post_gain:
            return WapError.NullPointer
        return int(self.binding.wap_set_capture_post_gain(self.handle, float(gain)))

    def set_capture_fixed_post_gain(self, gain_db: float) -> int:
        if self._closed or not self.handle or not self.binding.wap_set_capture_fixed_post_gain:
            return WapError.NullPointer
        return int(self.binding.wap_set_capture_fixed_post_gain(self.handle, float(gain_db)))

    def set_capture_output_used(self, used: bool) -> int:
        if self._closed or not self.handle or not self.binding.wap_set_capture_output_used:
            return WapError.NullPointer
        return int(self.binding.wap_set_capture_output_used(self.handle, bool(used)))

    def close(self) -> None:
        if not self._closed and self.handle:
            try:
                self.binding.wap_destroy(self.handle)
            except Exception as exc:
                logger = get_logger("dsp.webrtc_apm")
                logger.debug("wap_destroy error on close: %s", exc)
            self.handle = None
            self._closed = True


class WebRTCAPMSession(SpareRuntimeFilter):
    """Per-pipeline shared WebRTC APM handle unifying AEC, NS, and AGC into one QMF pass.

    Inherits make-before-break runtime swapping, graveyard teardown, and spare runtime
    replenishment from SpareRuntimeFilter:
    - Merges WapConfig across all enabled member WebRTCAPMFilter nodes into ONE native handle.
    - On Tier-2, the first active member executes process_reverse_stream (if AEC enabled)
      and process_stream once per frame and stamps _processed_frame_seq; subsequent active
      members in the same pipeline frame pass the buffer through in O(1) with zero locks
      and zero heap allocations.
    """

    filter_key: str = "webrtc_apm_session"
    is_prewarm: bool = False

    def __init__(
        self,
        frame_samples: int = 480,
        channels: int = 1,
        sample_rate: int = 48000,
    ) -> None:
        super().__init__(
            frame_samples=frame_samples,
            channels=channels,
            sample_rate=sample_rate,
            settings={"enabled": False},
        )
        self._members: tuple[WebRTCAPMFilter, ...] = ()
        self._frame_seq: int = 0
        self._processed_frame_seq: int = -1
        self._frame_active: bool = False

    @property
    def members(self) -> tuple[WebRTCAPMFilter, ...]:
        return self._members

    @property
    def has_active_runtime(self) -> bool:
        return self._rt is not None

    def attach(self, member: WebRTCAPMFilter) -> None:
        """Attach a WebRTCAPMFilter to this shared session (control thread)."""
        if member in self._members:
            return
        member._attach_session(self)
        self._members = (*self._members, member)
        self.enabled = any(m.enabled and m._lifecycle_state != FilterState.RELEASED for m in self._members)

    def on_member_changed(self) -> None:
        """Reconfigure shared native handle when a member toggles or mutates WapConfig params."""
        any_enabled = any(m.enabled and m._lifecycle_state != FilterState.RELEASED for m in self._members)
        self.enabled = any_enabled
        self._spare_mgr.invalidate(self.destroy_runtime)
        if any_enabled:
            self.request_reset()
            self.request_prepare(force=True)
        else:
            self.request_reset()

    def on_member_released(self, member: WebRTCAPMFilter) -> None:
        """Detach a released member and reconfigure or release the session if no members remain."""
        remaining = tuple(m for m in self._members if m is not member and m._lifecycle_state != FilterState.RELEASED)
        self._members = remaining
        if not remaining:
            self.release()
        else:
            self.on_member_changed()

    def begin_frame(self) -> None:
        """Mark the start of a pipeline frame on Tier-2 (lock-free, zero-alloc)."""
        self._frame_seq += 1
        self._frame_active = True

    def end_frame(self) -> None:
        """Mark the end of a pipeline frame on Tier-2 (lock-free, zero-alloc)."""
        self._frame_active = False

    def process_member(
        self,
        member: WebRTCAPMFilter,
        frame: np.ndarray,
        far_end_ref: np.ndarray | None = None,
    ) -> tuple[np.ndarray, float | None]:
        """Execute shared APM once per frame on Tier-2; subsequent members pass through in O(1)."""
        if self._frame_active and self._processed_frame_seq == self._frame_seq:
            return frame, None
        out, prob = self.process(frame, far_end_ref)
        if self._frame_active:
            self._processed_frame_seq = self._frame_seq
        return out, prob

    def _build_runtime(self, *args: Any, **kwargs: Any) -> WebRTCAPMRuntime | None:
        enabled_members = [m for m in self._members if m.enabled and m._lifecycle_state != FilterState.RELEASED]
        if not enabled_members:
            return None

        expected_samples = self.sample_rate // 100
        if self.frame_samples != expected_samples:
            raise ValueError(
                f"WebRTC APM requires 10ms frames ({expected_samples} samples at {self.sample_rate} Hz), "
                f"got {self.frame_samples}"
            )

        binding = get_webrtc_binding()
        if binding is None:
            raise WebRTCAPMError("WebRTC APM native library not available.")

        cfg = binding.wap_config_default()
        for member in enabled_members:
            member._apply_wap_config(cfg)

        handle = binding.wap_create_with_config(cfg)
        if not handle:
            raise WebRTCAPMError("Failed to create shared WebRTC APM instance.")

        scfg = WapStreamConfig(self.sample_rate, self.channels)
        err = binding.wap_initialize(handle, scfg, scfg, scfg, scfg)
        if err != 0:
            binding.wap_destroy(handle)
            raise WebRTCAPMError(f"Failed to initialize shared WebRTC APM stream (err: {err}).")

        for member in enabled_members:
            member._init_runtime_instance(binding, handle)

        return WebRTCAPMRuntime(
            binding=binding,
            handle=handle,
            frame_samples=self.frame_samples,
            channels=self.channels,
            sample_rate=self.sample_rate,
        )

    def _reset_in_place(self, rt: Any) -> None:
        if isinstance(rt, WebRTCAPMRuntime):
            rt.reset()

    def _free_runtime(self, rt: Any) -> None:
        if isinstance(rt, WebRTCAPMRuntime):
            rt.close()

    def _process_active(
        self,
        rt: WebRTCAPMRuntime,
        frame: np.ndarray,
        far_end_ref: np.ndarray | None = None,
    ) -> tuple[np.ndarray, float | None]:
        consumes_ref = False
        for member in self._members:
            if member.enabled and not member._retiring and member._lifecycle_state != FilterState.RELEASED:
                member._pre_process_runtime(rt)
                if member.consumes_far_end_ref:
                    consumes_ref = True

        if consumes_ref and far_end_ref is not None:
            err = rt.process_reverse_stream(far_end_ref)
            if err != 0:
                self._enter_error_state(err)
                return frame, None

        out, err = rt.process_stream(frame)
        if err != 0:
            self._enter_error_state(err)
            return frame, None

        for member in self._members:
            if member.enabled and not member._retiring and member._lifecycle_state != FilterState.RELEASED:
                member._post_process_runtime(rt)

        return out, None


class WebRTCAPMFilter(SpareRuntimeFilter):
    """Shared base class for native WebRTC APM filter nodes (standalone or session-coordinated)."""

    consumes_far_end_ref: bool = False
    reports_vad: bool = False
    is_prewarm: bool = False

    def __init__(
        self,
        frame_samples: int = 480,
        channels: int = 1,
        sample_rate: int = 48000,
        settings: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(
            frame_samples=frame_samples,
            channels=channels,
            sample_rate=sample_rate,
            settings=settings,
        )
        self._apm_session: WebRTCAPMSession | None = None

    @property
    def apm_session(self) -> WebRTCAPMSession | None:
        return self._apm_session

    def _attach_session(self, session: WebRTCAPMSession) -> None:
        """Bind this filter to a shared WebRTCAPMSession and discard any standalone runtime."""
        with self._state_lock:
            self._apm_session = session
            old_rt, self._rt = self._rt, None
            pending, self._pending_rt = self._pending_rt, None
            self._consumed_pending_rt = None
            if old_rt is not None:
                self._graveyard.put_nowait(old_rt)
            if pending is not None and pending is not old_rt:
                self._graveyard.put_nowait(pending)
        self._spare_mgr.invalidate(self.destroy_runtime)
        self._drain_graveyard()

    @property
    def state(self) -> FilterState:
        if self._lifecycle_state == FilterState.RELEASED:
            return FilterState.RELEASED
        if self._apm_session is not None:
            return self._apm_session.state
        return self._lifecycle_state

    @state.setter
    def state(self, value: FilterState) -> None:
        self._lifecycle_state = value

    @property
    def is_ready(self) -> bool:
        if self._lifecycle_state == FilterState.RELEASED:
            return False
        if self._apm_session is not None:
            return self._apm_session.is_ready
        return self._lifecycle_state == FilterState.READY

    @property
    def is_active(self) -> bool:
        if self._apm_session is not None:
            return (
                self.enabled
                and not self._retiring
                and self._lifecycle_state != FilterState.RELEASED
                and self._apm_session.has_active_runtime
            )
        return self.enabled and self._rt is not None and not self._retiring

    @property
    def last_error(self) -> str | None:
        if self._apm_session is not None:
            return self._apm_session.last_error
        return self._last_error

    @property
    def error_code(self) -> int:
        if self._apm_session is not None:
            return self._apm_session.error_code
        return self._error_code

    def request_prepare(self, force: bool = False) -> None:
        if self._apm_session is not None:
            self._apm_session.request_prepare(force=force)
            return
        super().request_prepare(force=force)

    def retry(self) -> None:
        if self._apm_session is not None:
            self._apm_session.retry()
            return
        super().retry()

    def wait_until_ready(self, timeout: float = 5.0) -> bool:
        if self._apm_session is not None:
            return self._apm_session.wait_until_ready(timeout=timeout)
        return super().wait_until_ready(timeout=timeout)

    def warm_up(self) -> None:
        if self._apm_session is not None:
            self._apm_session.warm_up()
            return
        super().warm_up()

    def reset(self) -> None:
        super().reset()
        if self._apm_session is not None:
            self._apm_session.reset()

    def release(self) -> None:
        session = self._apm_session
        self._apm_session = None
        super().release()
        if session is not None:
            session.on_member_released(self)

    def _set_enabled(self, new_enabled: bool) -> None:
        if self._apm_session is not None:
            if new_enabled != self.enabled:
                self.request_reset()
                self.enabled = new_enabled
                self._apm_session.on_member_changed()
            return
        super()._set_enabled(new_enabled)

    def _notify_config_changed(self) -> None:
        if self._apm_session is not None:
            self._apm_session.on_member_changed()
        else:
            self._spare_mgr.invalidate(self.destroy_runtime)
            self.request_prepare(force=True)

    def _run_prepare(self, gen: int) -> None:
        if self._apm_session is not None:
            return
        super()._run_prepare(gen)

    def _replenish_spare(self) -> None:
        if self._apm_session is not None:
            return
        super()._replenish_spare()

    def _apply_wap_config(self, cfg: WapConfig) -> None:
        raise NotImplementedError

    def _build_wap_config(self, binding: WebRTCAPMBinding) -> WapConfig:
        cfg = binding.wap_config_default()
        self._apply_wap_config(cfg)
        return cfg

    def _init_runtime_instance(self, binding: WebRTCAPMBinding, handle: ctypes.c_void_p) -> None:
        pass

    def _pre_process_runtime(self, rt: WebRTCAPMRuntime) -> None:
        pass

    def _post_process_runtime(self, rt: WebRTCAPMRuntime) -> None:
        pass

    def _create_runtime_instance(self, binding: WebRTCAPMBinding) -> WebRTCAPMRuntime:
        expected_samples = self.sample_rate // 100
        if self.frame_samples != expected_samples:
            raise ValueError(
                f"WebRTC APM requires 10ms frames ({expected_samples} samples at {self.sample_rate} Hz), "
                f"got {self.frame_samples}"
            )
        cfg = self._build_wap_config(binding)
        handle = binding.wap_create_with_config(cfg)
        if not handle:
            raise WebRTCAPMError(f"Failed to create WebRTC APM instance for {self.__class__.__name__}.")

        scfg = WapStreamConfig(self.sample_rate, self.channels)
        err = binding.wap_initialize(handle, scfg, scfg, scfg, scfg)
        if err != 0:
            binding.wap_destroy(handle)
            raise WebRTCAPMError(f"Failed to initialize WebRTC APM stream for {self.__class__.__name__} (err: {err}).")

        self._init_runtime_instance(binding, handle)

        return WebRTCAPMRuntime(
            binding=binding,
            handle=handle,
            frame_samples=self.frame_samples,
            channels=self.channels,
            sample_rate=self.sample_rate,
        )

    def _build_runtime(self, *args: Any, **kwargs: Any) -> WebRTCAPMRuntime:
        binding = get_webrtc_binding()
        if binding is None:
            raise WebRTCAPMError("WebRTC APM native library not available.")
        return self._create_runtime_instance(binding)

    def _reset_in_place(self, rt: Any) -> None:
        if isinstance(rt, WebRTCAPMRuntime):
            rt.reset()

    def _free_runtime(self, rt: Any) -> None:
        if isinstance(rt, WebRTCAPMRuntime):
            rt.close()

    def process(self, frame: np.ndarray, far_end_ref: np.ndarray | None = None) -> tuple[np.ndarray, float | None]:
        session = self._apm_session
        if session is not None:
            if self._lifecycle_state == FilterState.RELEASED or not self.enabled or self._retiring:
                return self._process_bypass(frame)
            return session.process_member(self, frame, far_end_ref)
        return super().process(frame, far_end_ref)

    def _process_active(
        self,
        rt: WebRTCAPMRuntime,
        frame: np.ndarray,
        far_end_ref: np.ndarray | None = None,
    ) -> tuple[np.ndarray, float | None]:
        self._pre_process_runtime(rt)
        if self.consumes_far_end_ref and far_end_ref is not None:
            err = rt.process_reverse_stream(far_end_ref)
            if err != 0:
                self._enter_error_state(err)
                return frame, None
        out, err = rt.process_stream(frame)
        if err != 0:
            self._enter_error_state(err)
            return frame, None
        self._post_process_runtime(rt)
        return out, None


__all__ = [
    "WebRTCAPMFilter",
    "WebRTCAPMRuntime",
    "WebRTCAPMSession",
]
