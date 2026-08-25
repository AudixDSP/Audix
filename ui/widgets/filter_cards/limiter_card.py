"""Soft Limiter UI card."""
from __future__ import annotations

from PyQt6.QtWidgets import QWidget

from ui.config_bridge import ConfigBridge
from ui.widgets.base_filter_card import BaseFilterCard


class LimiterCard(BaseFilterCard):
    """Peak limiter to prevent clipping at the output stage."""

    def __init__(self, bridge: ConfigBridge, parent: QWidget | None = None) -> None:
        super().__init__(
            bridge,
            "Soft Limiter",
            "dsp.limiter",
            description="Peak limiting to prevent clipping",
            parent=parent,
        )
        self._add_slider("Threshold", "threshold", 0.1, 1.0, 0.95, 0.01, "", 2)
        self._add_slider("Release", "release_ms", 5.0, 500.0, 50.0, 1.0, " ms", 0)
        self.load_initial_state()
