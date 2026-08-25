"""Auto Gain Control (AGC) UI card."""
from __future__ import annotations

from PyQt6.QtWidgets import QWidget

from ui.config_bridge import ConfigBridge
from ui.widgets.base_filter_card import BaseFilterCard


class AGCCard(BaseFilterCard):
    """Slow RMS automatic gain control for level normalisation."""

    def __init__(self, bridge: ConfigBridge, parent: QWidget | None = None) -> None:
        super().__init__(
            bridge,
            "Auto Gain Control",
            "dsp.agc",
            description="Automatic level normalisation",
            parent=parent,
        )
        self._add_slider("Target Level", "target_db", -40.0, 0.0, -12.0, 0.5, " dB", 1)
        self._add_slider("Max Gain", "max_gain_db", 0.0, 30.0, 12.0, 0.5, " dB", 1)
        self._add_slider("Attack", "attack_ms", 1.0, 100.0, 10.0, 0.5, " ms", 1)
        self._add_slider("Release", "release_ms", 10.0, 2000.0, 200.0, 5.0, " ms", 0)
        self.load_initial_state()
