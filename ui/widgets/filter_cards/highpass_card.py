"""High-Pass Filter UI card."""
from __future__ import annotations

from PyQt6.QtWidgets import QWidget

from ui.config_bridge import ConfigBridge
from ui.widgets.base_filter_card import BaseFilterCard


class HighPassCard(BaseFilterCard):
    """RBJ biquad high-pass filter — removes sub-audible rumble and DC offset."""

    def __init__(self, bridge: ConfigBridge, dsp_prefix: str, parent: QWidget | None = None) -> None:
        super().__init__(
            bridge,
            "High-Pass Filter",
            "highpass",
            dsp_prefix=dsp_prefix,
            description="Cut low rumble & DC offset",
            parent=parent,
        )
        self._add_slider("Cutoff Freq", "cutoff_hz", 20.0, 500.0, 80.0, 1.0, " Hz", 0)
        self._add_slider("Q Factor", "q", 0.1, 10.0, 0.707, 0.01, "", 3)
        self.load_initial_state()
