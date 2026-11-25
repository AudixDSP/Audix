"""WebRTC Audio Processing Module (APM) native C-ABI binding, runtime, and shared session."""

from __future__ import annotations

import ctypes
import threading
from typing import Any, Optional

import numpy as np

from dsp.base_filter import FilterState, SpareRuntimeFilter
from dsp.native_lib import load_native_library
from utils.logger import get_logger

_logger = get_logger("dsp.webrtc_apm")


class WapDownmixMethod:
    AverageChannels = 0
    UseFirstChannel = 1


class WapNoiseSuppressionLevel:
    Low = 0
    Moderate = 1
    High = 2
    VeryHigh = 3


class WapError:
    None_ = 0
    NullPointer = -1
    Internal = -2
    BadSampleRate = -3
    BadNumberChannels = -4
    BadStreamParameter = -5
    BadDataLength = -6


class WebRTCAPMError(RuntimeError):
    """Exception raised for WebRTC APM native creation or configuration failures."""


class WapConfig(ctypes.Structure):
    _fields_ = [
        ("pipeline_maximum_internal_processing_rate", ctypes.c_int32),
        ("pipeline_multi_channel_render", ctypes.c_bool),
        ("pipeline_multi_channel_capture", ctypes.c_bool),
        ("pipeline_capture_downmix_method", ctypes.c_int32),
        ("pre_amplifier_enabled", ctypes.c_bool),
        ("pre_amplifier_fixed_gain_factor", ctypes.c_float),
        ("capture_level_adjustment_enabled", ctypes.c_bool),
        ("capture_level_adjustment_pre_gain_factor", ctypes.c_float),
        ("capture_level_adjustment_post_gain_factor", ctypes.c_float),
        ("analog_mic_gain_emulation_enabled", ctypes.c_bool),
        ("analog_mic_gain_emulation_initial_level", ctypes.c_int32),
        ("high_pass_filter_enabled", ctypes.c_bool),
        ("high_pass_filter_apply_in_full_band", ctypes.c_bool),
        ("echo_canceller_enabled", ctypes.c_bool),
        ("echo_canceller_enforce_high_pass_filtering", ctypes.c_bool),
        ("noise_suppression_enabled", ctypes.c_bool),
        ("noise_suppression_level", ctypes.c_int32),
        ("noise_suppression_analyze_linear_aec_output_when_available", ctypes.c_bool),
        ("gain_controller2_enabled", ctypes.c_bool),
        ("gain_controller2_fixed_digital_gain_db", ctypes.c_float),
        ("gain_controller2_adaptive_digital_enabled", ctypes.c_bool),
        ("gain_controller2_adaptive_digital_headroom_db", ctypes.c_float),
        ("gain_controller2_adaptive_digital_max_gain_db", ctypes.c_float),
        ("gain_controller2_adaptive_digital_initial_gain_db", ctypes.c_float),
        ("gain_controller2_adaptive_digital_max_gain_change_db_per_second", ctypes.c_float),
        ("gain_controller2_adaptive_digital_max_output_noise_level_dbfs", ctypes.c_float),
        ("gain_controller2_input_volume_controller_enabled", ctypes.c_bool),
    ]


class WapStreamConfig(ctypes.Structure):
    _fields_ = [
        ("sample_rate_hz", ctypes.c_int32),
        ("num_channels", ctypes.c_int32),
    ]


class WapStats(ctypes.Structure):
    _fields_ = [
        ("has_echo_return_loss", ctypes.c_bool),
        ("echo_return_loss", ctypes.c_double),
        ("has_echo_return_loss_enhancement", ctypes.c_bool),
        ("echo_return_loss_enhancement", ctypes.c_double),
        ("has_divergent_filter_fraction", ctypes.c_bool),
        ("divergent_filter_fraction", ctypes.c_double),
        ("has_delay_median_ms", ctypes.c_bool),
        ("delay_median_ms", ctypes.c_int32),
        ("has_delay_standard_deviation_ms", ctypes.c_bool),
        ("delay_standard_deviation_ms", ctypes.c_int32),
        ("has_residual_echo_likelihood", ctypes.c_bool),
        ("residual_echo_likelihood", ctypes.c_double),
        ("has_residual_echo_likelihood_recent_max", ctypes.c_bool),
        ("residual_echo_likelihood_recent_max", ctypes.c_double),
        ("has_delay_ms", ctypes.c_bool),
        ("delay_ms", ctypes.c_int32),
    ]


class WebRTCAPMBinding:
    """C-ABI binding loader for webrtc_audio_processing dynamic library."""

    def __init__(self) -> None:
        self._lib = load_native_library("webrtc_audio_processing")

        # Function signatures
        self.wap_version = self._lib.wap_version
        self.wap_version.restype = ctypes.c_char_p

        self.wap_config_default = self._lib.wap_config_default
        self.wap_config_default.restype = WapConfig

        self.wap_create = self._lib.wap_create
        self.wap_create.restype = ctypes.c_void_p

        self.wap_create_with_config = self._lib.wap_create_with_config
        self.wap_create_with_config.argtypes = [WapConfig]
        self.wap_create_with_config.restype = ctypes.c_void_p

        self.wap_destroy = self._lib.wap_destroy
        self.wap_destroy.argtypes = [ctypes.c_void_p]
        self.wap_destroy.restype = None

        self.wap_apply_config = self._lib.wap_apply_config
        self.wap_apply_config.argtypes = [ctypes.c_void_p, WapConfig]
        self.wap_apply_config.restype = ctypes.c_int32

        self.wap_get_config = self._lib.wap_get_config
        self.wap_get_config.argtypes = [ctypes.c_void_p, ctypes.POINTER(WapConfig)]
        self.wap_get_config.restype = ctypes.c_int32

        self.wap_initialize = self._lib.wap_initialize
        self.wap_initialize.argtypes = [
            ctypes.c_void_p,
            WapStreamConfig,
            WapStreamConfig,
            WapStreamConfig,
            WapStreamConfig,
        ]
        self.wap_initialize.restype = ctypes.c_int32

        self.wap_process_stream_f32 = self._lib.wap_process_stream_f32
        self.wap_process_stream_f32.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.POINTER(ctypes.c_float)),
            WapStreamConfig,
            WapStreamConfig,
            ctypes.POINTER(ctypes.POINTER(ctypes.c_float)),
        ]
        self.wap_process_stream_f32.restype = ctypes.c_int32

        self.wap_process_reverse_stream_f32 = self._lib.wap_process_reverse_stream_f32
        self.wap_process_reverse_stream_f32.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.POINTER(ctypes.c_float)),
            WapStreamConfig,
            WapStreamConfig,
            ctypes.POINTER(ctypes.POINTER(ctypes.c_float)),
        ]
        self.wap_process_reverse_stream_f32.restype = ctypes.c_int32

        self.wap_set_stream_delay_ms = self._lib.wap_set_stream_delay_ms
        self.wap_set_stream_delay_ms.argtypes = [ctypes.c_void_p, ctypes.c_int32]
        self.wap_set_stream_delay_ms.restype = ctypes.c_int32

        self.wap_stream_delay_ms = self._lib.wap_stream_delay_ms
        self.wap_stream_delay_ms.argtypes = [ctypes.c_void_p]
        self.wap_stream_delay_ms.restype = ctypes.c_int32

        self.wap_get_statistics = self._lib.wap_get_statistics
        self.wap_get_statistics.argtypes = [ctypes.c_void_p, ctypes.POINTER(WapStats)]
        self.wap_get_statistics.restype = ctypes.c_int32

        self.wap_set_stream_analog_level = getattr(self._lib, "wap_set_stream_analog_level", None)
        if self.wap_set_stream_analog_level:
            self.wap_set_stream_analog_level.argtypes = [ctypes.c_void_p, ctypes.c_int32]
            self.wap_set_stream_analog_level.restype = ctypes.c_int32

        self.wap_recommended_stream_analog_level = getattr(self._lib, "wap_recommended_stream_analog_level", None)
        if self.wap_recommended_stream_analog_level:
            self.wap_recommended_stream_analog_level.argtypes = [ctypes.c_void_p]
            self.wap_recommended_stream_analog_level.restype = ctypes.c_int32

        self.wap_set_capture_pre_gain = getattr(self._lib, "wap_set_capture_pre_gain", None)
        if self.wap_set_capture_pre_gain:
            self.wap_set_capture_pre_gain.argtypes = [ctypes.c_void_p, ctypes.c_float]
            self.wap_set_capture_pre_gain.restype = ctypes.c_int32

        self.wap_set_capture_post_gain = getattr(self._lib, "wap_set_capture_post_gain", None)
        if self.wap_set_capture_post_gain:
            self.wap_set_capture_post_gain.argtypes = [ctypes.c_void_p, ctypes.c_float]
            self.wap_set_capture_post_gain.restype = ctypes.c_int32

        self.wap_set_capture_fixed_post_gain = getattr(self._lib, "wap_set_capture_fixed_post_gain", None)
        if self.wap_set_capture_fixed_post_gain:
            self.wap_set_capture_fixed_post_gain.argtypes = [ctypes.c_void_p, ctypes.c_float]
            self.wap_set_capture_fixed_post_gain.restype = ctypes.c_int32

        self.wap_set_playout_volume = getattr(self._lib, "wap_set_playout_volume", None)
        if self.wap_set_playout_volume:
            self.wap_set_playout_volume.argtypes = [ctypes.c_void_p, ctypes.c_int32]
            self.wap_set_playout_volume.restype = ctypes.c_int32

        self.wap_set_playout_audio_device = getattr(self._lib, "wap_set_playout_audio_device", None)
        if self.wap_set_playout_audio_device:
            self.wap_set_playout_audio_device.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32]
            self.wap_set_playout_audio_device.restype = ctypes.c_int32

        self.wap_set_capture_output_used = getattr(self._lib, "wap_set_capture_output_used", None)
        if self.wap_set_capture_output_used:
            self.wap_set_capture_output_used.argtypes = [ctypes.c_void_p, ctypes.c_bool]
            self.wap_set_capture_output_used.restype = ctypes.c_int32

        self.wap_process_stream_i16 = getattr(self._lib, "wap_process_stream_i16", None)
        if self.wap_process_stream_i16:
            self.wap_process_stream_i16.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_int16),
                ctypes.c_int32,
                WapStreamConfig,
                WapStreamConfig,
                ctypes.POINTER(ctypes.c_int16),
                ctypes.c_int32,
            ]
            self.wap_process_stream_i16.restype = ctypes.c_int32

        self.wap_process_reverse_stream_i16 = getattr(self._lib, "wap_process_reverse_stream_i16", None)
        if self.wap_process_reverse_stream_i16:
            self.wap_process_reverse_stream_i16.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_int16),
                ctypes.c_int32,
                WapStreamConfig,
                WapStreamConfig,
                ctypes.POINTER(ctypes.c_int16),
                ctypes.c_int32,
            ]
            self.wap_process_reverse_stream_i16.restype = ctypes.c_int32

    def get_version(self) -> str:
        try:
            ver = self.wap_version()
            return ver.decode("utf-8") if ver else "unknown"
        except Exception:
            return "unknown"


_binding: Optional[WebRTCAPMBinding] = None
_binding_lock = threading.Lock()


def get_webrtc_binding() -> Optional[WebRTCAPMBinding]:
    """Retrieve the shared WebRTC APM native binding, or None if unavailable."""
    global _binding
    with _binding_lock:
        if _binding is None:
            try:
                _binding = WebRTCAPMBinding()
            except Exception as exc:
                _logger.warning("Failed to load WebRTC APM native library: %s", exc)
                _binding = None
        return _binding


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

    def get_statistics(self) -> Optional[WapStats]:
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
        self._spare_mgr.invalidate(self._destroy_runtime)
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
        far_end_ref: Optional[np.ndarray] = None,
    ) -> tuple[np.ndarray, Optional[float]]:
        """Execute shared APM once per frame on Tier-2; subsequent members pass through in O(1)."""
        if self._frame_active and self._processed_frame_seq == self._frame_seq:
            return frame, None
        out, prob = self.process(frame, far_end_ref)
        if self._frame_active:
            self._processed_frame_seq = self._frame_seq
        return out, prob

    def _build_runtime(self, *args: Any, **kwargs: Any) -> Optional[WebRTCAPMRuntime]:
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
        far_end_ref: Optional[np.ndarray] = None,
    ) -> tuple[np.ndarray, Optional[float]]:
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
        settings: Optional[dict[str, Any]] = None,
    ) -> None:
        super().__init__(
            frame_samples=frame_samples,
            channels=channels,
            sample_rate=sample_rate,
            settings=settings,
        )
        self._apm_session: Optional[WebRTCAPMSession] = None

    @property
    def apm_session(self) -> Optional[WebRTCAPMSession]:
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
        self._spare_mgr.invalidate(self._destroy_runtime)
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
    def last_error(self) -> Optional[str]:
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
            self._spare_mgr.invalidate(self._destroy_runtime)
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

    def _destroy_runtime(self, rt: Any) -> None:
        self._free_runtime(rt)

    def process(self, frame: np.ndarray, far_end_ref: Optional[np.ndarray] = None) -> tuple[np.ndarray, Optional[float]]:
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
        far_end_ref: Optional[np.ndarray] = None,
    ) -> tuple[np.ndarray, Optional[float]]:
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
    "WapConfig",
    "WapDownmixMethod",
    "WapError",
    "WapNoiseSuppressionLevel",
    "WapStats",
    "WapStreamConfig",
    "WebRTCAPMBinding",
    "WebRTCAPMError",
    "WebRTCAPMFilter",
    "WebRTCAPMRuntime",
    "WebRTCAPMSession",
    "get_webrtc_binding",
]
