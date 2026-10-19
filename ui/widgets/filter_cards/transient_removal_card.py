"""Transient Removal UI card."""
from __future__ import annotations

from PyQt6.QtWidgets import QWidget

from ui.config_bridge import ConfigBridge
from ui.widgets.base_filter_card import BaseFilterCard


class TransientRemovalCard(BaseFilterCard):
    """Peak-to-RMS transient suppressor for mechanical impacts and clicks."""

    def __init__(self, bridge: ConfigBridge, dsp_prefix: str, parent: QWidget | None = None) -> None:
        super().__init__(
            bridge,
            "Transient Removal",
            "transient_removal",
            dsp_prefix=dsp_prefix,
            description="Suppress clicks & key clatter",
            parent=parent,
        )
        self._add_slider("Attack", "attack_ms", 0.1, 20.0, 1.0, 0.1, " ms", 1)
        self._add_slider("Release", "release_ms", 5.0, 500.0, 50.0, 1.0, " ms", 0)
        self._add_slider("Threshold Ratio", "threshold_ratio", 1.0, 10.0, 3.0, 0.1, "×", 1)
        self._add_slider("RMS Window", "rms_window_ms", 5.0, 200.0, 50.0, 1.0, " ms", 0)
        self._add_slider("Max Attenuation", "max_attenuation_db", 0.0, 40.0, 18.0, 0.5, " dB", 1)
        self.load_initial_state()
