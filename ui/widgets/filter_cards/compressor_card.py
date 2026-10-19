"""Compressor UI card."""
from __future__ import annotations

from PyQt6.QtWidgets import QWidget

from ui.config_bridge import ConfigBridge
from ui.widgets.base_filter_card import BaseFilterCard


class CompressorCard(BaseFilterCard):
    """Dynamic range compressor with soft-knee and makeup gain."""

    def __init__(self, bridge: ConfigBridge, dsp_prefix: str, parent: QWidget | None = None) -> None:
        super().__init__(
            bridge,
            "Compressor",
            "compressor",
            dsp_prefix=dsp_prefix,
            description="Even out vocal dynamics",
            parent=parent,
        )
        self._add_slider("Threshold", "threshold_db", -60.0, 0.0, -20.0, 0.5, " dB", 1)
        self._add_slider("Ratio", "ratio", 1.0, 20.0, 3.0, 0.1, ":1", 1)
        self._add_slider("Knee Width", "knee_width_db", 0.0, 20.0, 6.0, 0.5, " dB", 1)
        self._add_slider("Makeup Gain", "makeup_gain_db", -10.0, 30.0, 0.0, 0.5, " dB", 1)
        self._add_slider("Attack", "attack_ms", 0.1, 100.0, 10.0, 0.1, " ms", 1)
        self._add_slider("Release", "release_ms", 5.0, 1000.0, 100.0, 1.0, " ms", 0)
        self._add_slider("RMS Window", "rms_window_ms", 1.0, 100.0, 10.0, 0.5, " ms", 1)
        self.load_initial_state()
