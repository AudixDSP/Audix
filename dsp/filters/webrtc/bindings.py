"""WebRTC Audio Processing Module (APM) native C-ABI constants, ctypes structs, and binding loader."""

from __future__ import annotations

import ctypes
import threading

from dsp.native_lib import load_native_library
from utils.logger import get_logger

_logger = get_logger("dsp.webrtc_bindings")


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


_binding: WebRTCAPMBinding | None = None
_binding_lock = threading.Lock()


def get_webrtc_binding() -> WebRTCAPMBinding | None:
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


__all__ = [
    "WapConfig",
    "WapDownmixMethod",
    "WapError",
    "WapNoiseSuppressionLevel",
    "WapStats",
    "WapStreamConfig",
    "WebRTCAPMBinding",
    "WebRTCAPMError",
    "get_webrtc_binding",
]
