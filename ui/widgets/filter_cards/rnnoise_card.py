"""RNNoise (AI Denoiser) UI card with Windows 11-style collapsible accordion controls.

Inherits from ``BaseFilterCard`` to share the fluid height animation, rotating chevron,
active status badges, and keyboard navigation.
"""

from __future__ import annotations

from PyQt6.QtWidgets import QWidget

from ui.config_bridge import ConfigBridge
from ui.widgets.base_filter_card import BaseFilterCard


class RNNoiseCard(BaseFilterCard):
    """RNNoise AI denoiser card with collapsible accordion layout."""

    def __init__(
        self,
        bridge: ConfigBridge,
        dsp_prefix: str,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(
            bridge,
            "RNNoise — AI Denoiser",
            "rnnoise",
            dsp_prefix=dsp_prefix,
            description="AI noise suppression",
            parent=parent,
        )

        self._add_toggle_row("VAD Voice Gate", "vad_gate_enabled")
        self._add_slider(
            "VAD Threshold",
            "vad_threshold",
            0.0,
            1.0,
            step=0.01,
            suffix="%",
            decimals=2,
            display_as_percent=True,
        )

        self.load_initial_state()
        self.sync_tab_order()
