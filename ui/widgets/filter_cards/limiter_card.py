"""Soft Limiter UI card."""
from __future__ import annotations

from PyQt6.QtWidgets import QWidget

from ui.config_bridge import ConfigBridge
from ui.widgets.base_filter_card import BaseFilterCard


class LimiterCard(BaseFilterCard):
    """Peak limiter to prevent clipping at the output stage."""

    def __init__(self, bridge: ConfigBridge, dsp_prefix: str, parent: QWidget | None = None) -> None:
        super().__init__(
            bridge,
            "Soft Limiter",
            "limiter",
            dsp_prefix=dsp_prefix,
            description="Prevent audio clipping",
            parent=parent,
        )
        self._add_slider(
            "Threshold",
            "threshold",
            0.01,
            1.0,
            0.95,
            step=0.01,
            suffix="%",
            decimals=2,
            display_as_percent=True,
        )
        self._add_slider("Release", "release_ms", 5.0, 500.0, 50.0, step=1.0, suffix=" ms", decimals=0)
        self.load_initial_state()
