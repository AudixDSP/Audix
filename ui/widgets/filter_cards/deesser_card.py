"""De-Esser UI card."""
from __future__ import annotations

from PyQt6.QtWidgets import QWidget

from ui.config_bridge import ConfigBridge
from ui.widgets.base_filter_card import BaseFilterCard


class DeEsserCard(BaseFilterCard):
    """Band-pass sibilance detector with fast gain reduction."""

    def __init__(self, bridge: ConfigBridge, parent: QWidget | None = None) -> None:
        super().__init__(
            bridge,
            "De-Esser",
            "dsp.deesser",
            description="Tame sibilance in the 5–8 kHz range",
            parent=parent,
        )
        self._add_slider("Low Freq", "low_hz", 1000.0, 10000.0, 5000.0, 100.0, " Hz", 0)
        self._add_slider("High Freq", "high_hz", 2000.0, 16000.0, 8000.0, 100.0, " Hz", 0)
        self._add_slider("Threshold", "threshold_db", -40.0, 0.0, -15.0, 0.5, " dB", 1)
        self._add_slider("Ratio", "ratio", 1.0, 20.0, 4.0, 0.1, ":1", 1)
        self._add_slider("Attack", "attack_ms", 0.1, 20.0, 1.0, 0.1, " ms", 1)
        self._add_slider("Release", "release_ms", 5.0, 200.0, 20.0, 1.0, " ms", 0)
        self.load_initial_state()
