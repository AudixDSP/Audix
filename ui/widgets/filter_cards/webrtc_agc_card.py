"""WebRTC Auto Gain Control (AGC2) UI card."""

from __future__ import annotations

from PyQt6.QtWidgets import QWidget

from dsp.filters.webrtc import get_webrtc_binding
from ui.config_bridge import ConfigBridge
from ui.widgets.base_filter_card import BaseFilterCard


class WebRTCAGCCard(BaseFilterCard):
    """WebRTC Auto Gain Control (AGC2) card with collapsible accordion layout."""

    def __init__(
        self,
        bridge: ConfigBridge,
        dsp_prefix: str,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(
            bridge,
            "WebRTC Auto Gain Control (AGC2)",
            "webrtc_agc",
            dsp_prefix=dsp_prefix,
            description="Digital speech level normalization",
            parent=parent,
            enable_config_key="webrtc_agc.enabled",
        )

        if get_webrtc_binding() is None:
            self._disable_with_warning(
                "WebRTC APM library not found. AGC is disabled.",
                "WebRTC APM library not available",
            )

        self._add_toggle_row("Adaptive Digital", "adaptive_digital")

        self._add_slider("Fixed Gain", "fixed_gain_db", 0.0, 30.0, 0.5, " dB", 1)
        self._add_slider("Headroom", "headroom_db", 0.0, 12.0, 0.5, " dB", 1)
        self._add_slider("Max Gain", "max_gain_db", 0.0, 50.0, 1.0, " dB", 0)
        self._add_slider("Initial Gain", "initial_gain_db", 0.0, 30.0, 1.0, " dB", 0)
        self._add_slider("Max Gain Change Rate", "max_gain_change_db_per_sec", 1.0, 30.0, 0.5, " dB/s", 1)
        self._add_slider("Max Output Noise", "max_output_noise_dbfs", -80.0, -30.0, 1.0, " dBFS", 0)

        self.load_initial_state()
        self.sync_tab_order()
