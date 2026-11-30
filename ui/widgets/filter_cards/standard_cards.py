"""Declarative pure-slider DSP filter cards consolidated into a single module."""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

from PyQt6.QtWidgets import QWidget

from ui.config_bridge import ConfigBridge
from ui.widgets.base_filter_card import BaseFilterCard


@dataclass(frozen=True, slots=True)
class SliderSpec:
    """Declarative specification for a single parameter slider on a filter card."""

    label: str
    param_name: str
    min_val: float
    max_val: float
    step: float = 0.1
    suffix: str = ""
    decimals: int = 1
    display_as_percent: bool = False


class SimpleFilterCard(BaseFilterCard):
    """Declarative base class for pure-slider DSP filter cards."""

    CARD_TITLE: ClassVar[str]
    FILTER_KEY: ClassVar[str]
    CARD_DESCRIPTION: ClassVar[str] = ""
    SLIDERS: ClassVar[tuple[SliderSpec, ...]] = ()

    def __init__(self, bridge: ConfigBridge, dsp_prefix: str, parent: QWidget | None = None) -> None:
        super().__init__(
            bridge,
            self.CARD_TITLE,
            self.FILTER_KEY,
            dsp_prefix=dsp_prefix,
            description=self.CARD_DESCRIPTION,
            parent=parent,
        )
        for spec in self.SLIDERS:
            self._add_slider(
                spec.label,
                spec.param_name,
                spec.min_val,
                spec.max_val,
                step=spec.step,
                suffix=spec.suffix,
                decimals=spec.decimals,
                display_as_percent=spec.display_as_percent,
            )
        self.load_initial_state()


class HighPassCard(SimpleFilterCard):
    """RBJ biquad high-pass filter — removes sub-audible rumble and DC offset."""

    CARD_TITLE = "High-Pass Filter"
    FILTER_KEY = "highpass"
    CARD_DESCRIPTION = "Cut low rumble & DC offset"
    SLIDERS = (
        SliderSpec("Cutoff Freq", "cutoff_hz", 20.0, 500.0, 1.0, " Hz", 0),
        SliderSpec("Q Factor", "q", 0.1, 10.0, 0.01, "", 3),
    )


class AGCCard(SimpleFilterCard):
    """Slow RMS automatic gain control for level normalisation."""

    CARD_TITLE = "Auto Gain Control"
    FILTER_KEY = "agc"
    CARD_DESCRIPTION = "Auto volume leveling"
    SLIDERS = (
        SliderSpec("Target Level", "target_db", -40.0, 0.0, 0.5, " dB", 1),
        SliderSpec("Max Gain", "max_gain_db", 0.0, 30.0, 0.5, " dB", 1),
        SliderSpec("Attack", "attack_ms", 1.0, 100.0, 0.5, " ms", 1),
        SliderSpec("Release", "release_ms", 10.0, 2000.0, 1.0, " ms", 0),
    )


class NoiseGateCard(SimpleFilterCard):
    """Envelope noise gate with attack, hold, and release envelope."""

    CARD_TITLE = "Smart Noise Gate"
    FILTER_KEY = "noise_gate"
    CARD_DESCRIPTION = "Mute background noise below threshold"
    SLIDERS = (
        SliderSpec("Threshold", "threshold_db", -80.0, 0.0, 0.5, " dB", 1),
        SliderSpec("Floor", "floor_db", -120.0, 0.0, 0.5, " dB", 1),
        SliderSpec("Attack", "attack_ms", 0.1, 50.0, 0.1, " ms", 1),
        SliderSpec("Hold", "hold_ms", 10.0, 1000.0, 1.0, " ms", 0),
        SliderSpec("Release", "release_ms", 10.0, 2000.0, 1.0, " ms", 0),
    )


class TransientRemovalCard(SimpleFilterCard):
    """Peak-to-RMS transient suppressor for mechanical impacts and clicks."""

    CARD_TITLE = "Transient Removal"
    FILTER_KEY = "transient_removal"
    CARD_DESCRIPTION = "Suppress clicks & key clatter"
    SLIDERS = (
        SliderSpec("Attack", "attack_ms", 0.1, 20.0, 0.1, " ms", 1),
        SliderSpec("Release", "release_ms", 5.0, 500.0, 1.0, " ms", 0),
        SliderSpec("Threshold Ratio", "threshold_ratio", 1.0, 10.0, 0.1, "×", 1),
        SliderSpec("RMS Window", "rms_window_ms", 5.0, 200.0, 1.0, " ms", 0),
        SliderSpec("Max Attenuation", "max_attenuation_db", 0.0, 40.0, 0.5, " dB", 1),
    )


class CompressorCard(SimpleFilterCard):
    """Dynamic range compressor with soft-knee and makeup gain."""

    CARD_TITLE = "Compressor"
    FILTER_KEY = "compressor"
    CARD_DESCRIPTION = "Even out vocal dynamics"
    SLIDERS = (
        SliderSpec("Threshold", "threshold_db", -60.0, 0.0, 0.5, " dB", 1),
        SliderSpec("Ratio", "ratio", 1.0, 20.0, 0.1, ":1", 1),
        SliderSpec("Knee Width", "knee_width_db", 0.0, 20.0, 0.5, " dB", 1),
        SliderSpec("Makeup Gain", "makeup_gain_db", -10.0, 30.0, 0.5, " dB", 1),
        SliderSpec("Attack", "attack_ms", 0.1, 100.0, 0.1, " ms", 1),
        SliderSpec("Release", "release_ms", 5.0, 1000.0, 1.0, " ms", 0),
        SliderSpec("RMS Window", "rms_window_ms", 1.0, 100.0, 0.5, " ms", 1),
    )


class LimiterCard(SimpleFilterCard):
    """Peak limiter to prevent clipping at the output stage."""

    CARD_TITLE = "Soft Limiter"
    FILTER_KEY = "limiter"
    CARD_DESCRIPTION = "Prevent audio clipping"
    SLIDERS = (
        SliderSpec("Threshold", "threshold", 0.01, 1.0, step=0.01, suffix="%", decimals=2, display_as_percent=True),
        SliderSpec("Release", "release_ms", 5.0, 500.0, step=1.0, suffix=" ms", decimals=0),
    )


__all__ = [
    "AGCCard",
    "CompressorCard",
    "HighPassCard",
    "LimiterCard",
    "NoiseGateCard",
    "SimpleFilterCard",
    "SliderSpec",
    "TransientRemovalCard",
]
