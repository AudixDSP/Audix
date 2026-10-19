"""Smart Noise Gate UI card."""
from __future__ import annotations

from PyQt6.QtWidgets import QWidget

from ui.config_bridge import ConfigBridge
from ui.widgets.base_filter_card import BaseFilterCard


class NoiseGateCard(BaseFilterCard):
    """Envelope noise gate with attack, hold, and release envelope."""

    def __init__(self, bridge: ConfigBridge, dsp_prefix: str, parent: QWidget | None = None) -> None:
        super().__init__(
            bridge,
            "Smart Noise Gate",
            "noise_gate",
            dsp_prefix=dsp_prefix,
            description="Mute background noise below threshold",
            parent=parent,
        )
        self._add_slider("Threshold", "threshold_db", -80.0, 0.0, -40.0, 0.5, " dB", 1)
        self._add_slider("Floor", "floor_db", -120.0, 0.0, -80.0, 0.5, " dB", 1)
        self._add_slider("Attack", "attack_ms", 0.1, 50.0, 5.0, 0.1, " ms", 1)
        self._add_slider("Hold", "hold_ms", 10.0, 1000.0, 100.0, 1.0, " ms", 0)
        self._add_slider("Release", "release_ms", 10.0, 2000.0, 200.0, 1.0, " ms", 0)
        self.load_initial_state()
