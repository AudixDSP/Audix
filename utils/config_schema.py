"""Configuration schema definitions and validation rules."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from utils.constants import CANONICAL_FRAME_MS, CANONICAL_SAMPLE_RATE

_CANONICAL_FORMAT_ERROR = "The canonical audio format must remain 48 kHz with 10 ms frames."
_MISSING = object()


def _get_nested(data: dict[str, Any], parts: tuple[str, ...]) -> Any:
    """Traverse ``data`` along ``parts``, returning ``_MISSING`` if any key is absent."""
    curr: Any = data
    for part in parts:
        if isinstance(curr, dict) and part in curr:
            curr = curr[part]
        else:
            return _MISSING
    return curr


@dataclass(frozen=True)
class ValidationRule:
    path: tuple[str, ...]
    expected_type: type | tuple[type, ...]
    min_val: float | int | None = None
    max_val: float | int | None = None
    allowed: set[Any] | None = None
    dynamic_min_path: tuple[str, ...] | None = None
    allow_empty_str: bool = True
    error_msg: str | None = None


VALIDATION_RULES: tuple[ValidationRule, ...] = (
    ValidationRule(
        path=("audio", "queue_capacity"),
        expected_type=int,
        min_val=1,
        error_msg="audio.queue_capacity must be positive.",
    ),
    ValidationRule(
        path=("audio", "resampler_converter"),
        expected_type=str,
        allowed={"sinc_fastest", "sinc_medium", "sinc_best", "linear", "zero_order_hold"},
        error_msg="audio.resampler_converter must be one of 'sinc_fastest', 'sinc_medium', 'sinc_best', 'linear', 'zero_order_hold'.",
    ),
    ValidationRule(
        path=("audio", "stream_latency"),
        expected_type=str,
        allowed={"low", "high"},
        error_msg="audio.stream_latency must be 'low' or 'high'.",
    ),
    ValidationRule(
        path=("audio", "worker_poll_timeout_ms"),
        expected_type=int,
        min_val=10,
        max_val=500,
        error_msg="audio.worker_poll_timeout_ms must be an integer between 10 and 500.",
    ),
    ValidationRule(
        path=("device", "failover_poll_ms"),
        expected_type=int,
        min_val=200,
        max_val=5000,
        error_msg="device.failover_poll_ms must be an integer between 200 and 5000.",
    ),
    ValidationRule(
        path=("persistence", "shutdown_timeout_ms"),
        expected_type=int,
        min_val=500,
        max_val=5000,
        error_msg="persistence.shutdown_timeout_ms must be an integer between 500 and 5000.",
    ),
    ValidationRule(
        path=("ui", "theme"),
        expected_type=str,
        allowed={"auto", "dark", "light"},
        error_msg="ui.theme must be one of 'auto', 'dark', 'light'.",
    ),
    ValidationRule(
        path=("ui", "check_for_updates"),
        expected_type=bool,
        error_msg="ui.check_for_updates must be a boolean.",
    ),
    ValidationRule(
        path=("audio", "adaptive_buffering"),
        expected_type=bool,
        error_msg="audio.adaptive_buffering must be a boolean.",
    ),
    ValidationRule(
        path=("audio", "input_backlog_max_frames"),
        expected_type=int,
        min_val=2,
        max_val=32,
        error_msg="audio.input_backlog_max_frames must be an integer between 2 and 32.",
    ),
    ValidationRule(
        path=("audio", "output_prefill_min_frames"),
        expected_type=int,
        min_val=1,
        error_msg="audio.output_prefill_min_frames must be an integer >= 1.",
    ),
    ValidationRule(
        path=("audio", "output_prefill_max_frames"),
        expected_type=int,
        max_val=32,
        dynamic_min_path=("audio", "output_prefill_min_frames"),
        error_msg="audio.output_prefill_max_frames must be an integer between output_prefill_min_frames and 32.",
    ),
    ValidationRule(
        path=("audio", "output_trim_headroom_frames"),
        expected_type=int,
        min_val=1,
        max_val=16,
        error_msg="audio.output_trim_headroom_frames must be an integer between 1 and 16.",
    ),
    ValidationRule(
        path=("audio", "adapt_down_after_s"),
        expected_type=int,
        min_val=5,
        max_val=600,
        error_msg="audio.adapt_down_after_s must be an integer between 5 and 600.",
    ),
    ValidationRule(
        path=("performance", "prepare_workers"),
        expected_type=int,
        min_val=1,
        max_val=4,
        error_msg="performance.prepare_workers must be an integer between 1 and 4.",
    ),
    ValidationRule(
        path=("performance", "timer_resolution_ms"),
        expected_type=int,
        min_val=0,
        max_val=15,
        error_msg="performance.timer_resolution_ms must be an integer between 0 and 15.",
    ),
    ValidationRule(
        path=("performance", "disable_power_throttling"),
        expected_type=bool,
        error_msg="performance.disable_power_throttling must be a boolean.",
    ),
    ValidationRule(
        path=("performance", "process_priority"),
        expected_type=str,
        allowed={"normal", "above_normal", "high"},
        error_msg="performance.process_priority must be one of 'normal', 'above_normal', 'high'.",
    ),
    ValidationRule(
        path=("performance", "mmcss_enabled"),
        expected_type=bool,
        error_msg="performance.mmcss_enabled must be a boolean.",
    ),
    ValidationRule(
        path=("performance", "mmcss_task"),
        expected_type=str,
        allow_empty_str=False,
        error_msg="performance.mmcss_task must be a non-empty string.",
    ),
    ValidationRule(
        path=("performance", "mmcss_priority"),
        expected_type=str,
        allowed={"normal", "high", "critical"},
        error_msg="performance.mmcss_priority must be one of 'normal', 'high', 'critical'.",
    ),
    ValidationRule(
        path=("performance", "gil_switch_interval_ms"),
        expected_type=(int, float),
        min_val=0.1,
        max_val=10.0,
        error_msg="performance.gil_switch_interval_ms must be a float between 0.1 and 10.0.",
    ),
    ValidationRule(
        path=("performance", "persist_debounce_ms"),
        expected_type=int,
        min_val=0,
        max_val=5000,
        error_msg="performance.persist_debounce_ms must be an integer between 0 and 5000.",
    ),
    ValidationRule(
        path=("performance", "persist_max_delay_ms"),
        expected_type=int,
        max_val=30000,
        dynamic_min_path=("performance", "persist_debounce_ms"),
        error_msg="performance.persist_max_delay_ms must be an integer between persist_debounce_ms and 30000.",
    ),
    ValidationRule(
        path=("background_audio", "media_player", "enabled"),
        expected_type=bool,
        error_msg="background_audio.media_player.enabled must be a boolean.",
    ),
    ValidationRule(
        path=("background_audio", "media_player", "volume"),
        expected_type=(int, float),
        min_val=0.0,
        max_val=2.0,
        error_msg="background_audio.media_player.volume must be a float between 0.0 and 2.0.",
    ),
    ValidationRule(
        path=("background_audio", "app_audio", "enabled"),
        expected_type=bool,
        error_msg="background_audio.app_audio.enabled must be a boolean.",
    ),
    ValidationRule(
        path=("background_audio", "app_audio", "volume"),
        expected_type=(int, float),
        min_val=0.0,
        max_val=2.0,
        error_msg="background_audio.app_audio.volume must be a float between 0.0 and 2.0.",
    ),
    ValidationRule(
        path=("routing_matrix", "default_cell", "enabled"),
        expected_type=bool,
        error_msg="routing_matrix.default_cell.enabled must be a boolean.",
    ),
    ValidationRule(
        path=("routing_matrix", "default_cell", "volume"),
        expected_type=(int, float),
        min_val=0.0,
        max_val=2.0,
        error_msg="routing_matrix.default_cell.volume must be a float between 0.0 and 2.0.",
    ),
    ValidationRule(
        path=("routing_matrix", "default_cell", "ducking"),
        expected_type=bool,
        error_msg="routing_matrix.default_cell.ducking must be a boolean.",
    ),
    ValidationRule(
        path=("routing_matrix", "default_mic_self_cell", "enabled"),
        expected_type=bool,
        error_msg="routing_matrix.default_mic_self_cell.enabled must be a boolean.",
    ),
    ValidationRule(
        path=("routing_matrix", "default_mic_self_cell", "volume"),
        expected_type=(int, float),
        min_val=0.0,
        max_val=2.0,
        error_msg="routing_matrix.default_mic_self_cell.volume must be a float between 0.0 and 2.0.",
    ),
    ValidationRule(
        path=("routing_matrix", "volume_min"),
        expected_type=(int, float),
        min_val=0.0,
        max_val=2.0,
        error_msg="routing_matrix.volume_min must be a float between 0.0 and 2.0.",
    ),
    ValidationRule(
        path=("routing_matrix", "volume_max"),
        expected_type=(int, float),
        max_val=2.0,
        dynamic_min_path=("routing_matrix", "volume_min"),
        error_msg="routing_matrix.volume_max must be a float between volume_min and 2.0.",
    ),
    ValidationRule(
        path=("routing_matrix", "volume_step"),
        expected_type=(int, float),
        min_val=0.001,
        max_val=1.0,
        error_msg="routing_matrix.volume_step must be a float between 0.001 and 1.0.",
    ),
    ValidationRule(
        path=("calibration", "silence_duration_s"),
        expected_type=(int, float),
        min_val=1.0,
        max_val=15.0,
        error_msg="calibration.silence_duration_s must be a number between 1.0 and 15.0.",
    ),
    ValidationRule(
        path=("calibration", "speech_duration_s"),
        expected_type=(int, float),
        min_val=2.0,
        max_val=20.0,
        error_msg="calibration.speech_duration_s must be a number between 2.0 and 20.0.",
    ),
)

VALIDATION_RULE_BY_PATH: dict[tuple[str, ...], ValidationRule] = {rule.path: rule for rule in VALIDATION_RULES}


def _validate_rule(rule: ValidationRule, val: Any, settings: dict[str, Any]) -> None:
    # In Python, bool is a subclass of int. Reject bool when int/float is expected.
    expects_int = rule.expected_type is int or (isinstance(rule.expected_type, tuple) and int in rule.expected_type)
    if expects_int and isinstance(val, bool):
        raise ValueError(rule.error_msg)
    if not isinstance(val, rule.expected_type):
        raise ValueError(rule.error_msg)

    if isinstance(val, str) and not rule.allow_empty_str and not val.strip():
        raise ValueError(rule.error_msg)

    if rule.allowed is not None and val not in rule.allowed:
        raise ValueError(rule.error_msg)

    min_boundary = rule.min_val
    if rule.dynamic_min_path is not None:
        d_curr = _get_nested(settings, rule.dynamic_min_path)
        if d_curr is not _MISSING and isinstance(d_curr, int | float) and not isinstance(d_curr, bool):
            min_boundary = d_curr

    if isinstance(val, int | float):
        if min_boundary is not None and val < min_boundary:
            raise ValueError(rule.error_msg)

        if rule.max_val is not None and val > rule.max_val:
            raise ValueError(rule.error_msg)


def validate_setting_value(key_tuple: tuple[str, ...], value: Any, settings: dict[str, Any]) -> None:
    """Validate a single setting path and value against the configuration schema."""
    if key_tuple == ("audio", "target_rate") and (isinstance(value, bool) or value != CANONICAL_SAMPLE_RATE):
        raise ValueError(_CANONICAL_FORMAT_ERROR)
    if key_tuple == ("audio", "frame_ms") and (isinstance(value, bool) or value != CANONICAL_FRAME_MS):
        raise ValueError(_CANONICAL_FORMAT_ERROR)
    rule = VALIDATION_RULE_BY_PATH.get(key_tuple)
    if rule is not None:
        _validate_rule(rule, value, settings)


def validate_settings(settings: dict[str, Any]) -> None:
    """Validate a complete configuration dictionary against the schema."""
    audio = settings.get("audio", {})
    if audio.get("target_rate") != CANONICAL_SAMPLE_RATE or audio.get("frame_ms") != CANONICAL_FRAME_MS:
        raise ValueError(_CANONICAL_FORMAT_ERROR)

    for rule in VALIDATION_RULES:
        curr = _get_nested(settings, rule.path)
        if curr is _MISSING:
            continue

        _validate_rule(rule, curr, settings)
