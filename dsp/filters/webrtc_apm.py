"""WebRTC Audio Processing Module (APM) native C-ABI binding and runtime wrapper."""
from __future__ import annotations

import ctypes
import os
from pathlib import Path
import platform
import threading
from typing import Any, Optional

import numpy as np

from utils.config import bundled_root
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
    """Singleton C-ABI binding loader for webrtc_audio_processing dynamic library."""

    _instance: Optional["WebRTCAPMBinding"] = None
    _init_lock = threading.Lock()

    @classmethod
    def get_instance(cls) -> Optional["WebRTCAPMBinding"]:
        with cls._init_lock:
            if cls._instance is None:
                try:
                    cls._instance = WebRTCAPMBinding()
                except Exception as exc:
                    _logger.warning("Failed to load WebRTC APM native library: %s", exc)
                    cls._instance = None
            return cls._instance

    def __init__(self) -> None:
        system = platform.system().lower()
        if system == "windows":
            rel_path = Path("bin") / "win_x64" / "webrtc_audio_processing.dll"
        elif system == "darwin":
            rel_path = Path("bin") / "mac" / "libwebrtc_audio_processing.dylib"
        elif system == "linux":
            arch = platform.machine().lower()
            if arch in ("aarch64", "arm64", "armv8l") or "arm" in arch:
                rel_path = Path("bin") / "linux" / "arm64" / "libwebrtc_audio_processing.so"
            else:
                rel_path = Path("bin") / "linux" / "x64" / "libwebrtc_audio_processing.so"
        else:
            raise RuntimeError(f"Unsupported platform: {system}")

        lib_path = bundled_root() / rel_path
        if not lib_path.exists():
            raise FileNotFoundError(f"WebRTC APM library not found at: {lib_path}")

        self._lib = ctypes.CDLL(os.fspath(lib_path))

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

        _logger.info("WebRTC APM native library loaded successfully (version: %s)", self.get_version())

    def get_version(self) -> str:
        try:
            ver = self.wap_version()
            return ver.decode("utf-8") if ver else "unknown"
        except Exception:
            return "unknown"


def get_webrtc_binding() -> Optional[WebRTCAPMBinding]:
    """Retrieve the singleton WebRTC APM native binding, or None if unavailable."""
    return WebRTCAPMBinding.get_instance()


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
        self.handle = handle
        self.frame_samples = frame_samples
        self.channels = channels
        self.sample_rate = sample_rate

        self.stream_cfg = WapStreamConfig(sample_rate, channels)

        # Pre-allocated capture buffers and pointer arrays (Tier-2 zero heap allocations)
        self.in_buf = np.zeros(frame_samples, dtype=np.float32)
        self.out_buf = np.zeros(frame_samples, dtype=np.float32)
        self.in_ptr = self.in_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        self.out_ptr = self.out_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        self.in_ptrs = (ctypes.POINTER(ctypes.c_float) * 1)(self.in_ptr)
        self.out_ptrs = (ctypes.POINTER(ctypes.c_float) * 1)(self.out_ptr)

        # Pre-allocated reverse (speaker loopback reference) buffers and pointer arrays
        self.rev_in_buf = np.zeros(frame_samples, dtype=np.float32)
        self.rev_out_buf = np.zeros(frame_samples, dtype=np.float32)
        self.rev_in_ptr = self.rev_in_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        self.rev_out_ptr = self.rev_out_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        self.rev_in_ptrs = (ctypes.POINTER(ctypes.c_float) * 1)(self.rev_in_ptr)
        self.rev_out_ptrs = (ctypes.POINTER(ctypes.c_float) * 1)(self.rev_out_ptr)

        self._closed = False

    def process_stream(self, frame: np.ndarray) -> np.ndarray:
        """Process forward capture frame in-place with zero memory allocation."""
        if self._closed or not self.handle:
            return frame
        np.copyto(self.in_buf, frame.reshape(-1))
        err = self.binding.wap_process_stream_f32(
            self.handle,
            self.in_ptrs,
            self.stream_cfg,
            self.stream_cfg,
            self.out_ptrs,
        )
        if err != 0:
            return frame
        np.nan_to_num(self.out_buf, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        return self.out_buf.reshape(frame.shape)

    def process_reverse_stream(self, ref_frame: np.ndarray) -> None:
        """Process reverse (render reference) frame in-place with zero memory allocation."""
        if self._closed or not self.handle:
            return
        np.copyto(self.rev_in_buf, ref_frame.reshape(-1))
        self.binding.wap_process_reverse_stream_f32(
            self.handle,
            self.rev_in_ptrs,
            self.stream_cfg,
            self.stream_cfg,
            self.rev_out_ptrs,
        )

    def set_delay_ms(self, delay_ms: int) -> None:
        if self._closed or not self.handle:
            return
        self.binding.wap_set_stream_delay_ms(self.handle, int(delay_ms))

    def close(self) -> None:
        if not self._closed and self.handle:
            try:
                self.binding.wap_destroy(self.handle)
            except Exception:
                pass
            self.handle = None
            self._closed = True
