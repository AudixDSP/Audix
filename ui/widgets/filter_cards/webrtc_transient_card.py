"""WebRTC Transient Suppressor UI card."""
from __future__ import annotations

from PyQt6.QtWidgets import QLabel, QWidget

from dsp.filters.webrtc_apm import get_webrtc_binding
from ui.config_bridge import ConfigBridge
from ui.widgets.base_filter_card import BaseFilterCard


class WebRTCTransientCard(BaseFilterCard):
    """WebRTC Transient Suppressor card with collapsible accordion layout."""

    def __init__(
        self,
        bridge: ConfigBridge,
        dsp_prefix: str,
        parent: QWidget | None = None,
        initially_expanded: bool = False,
    ) -> None:
        super().__init__(
            bridge,
            "WebRTC Transient Suppressor",
            "webrtc_transient",
            dsp_prefix=dsp_prefix,
            description="Fast keyclick and pop suppression",
            parent=parent,
            initially_expanded=initially_expanded,
            enable_config_key="webrtc_transient.enabled",
        )

        binding = get_webrtc_binding()
        if binding is None:
            self._warning_label = QLabel(
                "WebRTC APM library not found. Filter is disabled.", self._body
            )
            self._warning_label.setObjectName("CardStatusLabel")
            self._warning_label.setStyleSheet("color: #f85149; font-size: 11px;")
            self._body_layout.addWidget(self._warning_label)
            self._toggle.setEnabled(False)
            self._toggle.setToolTip("WebRTC APM library not available")

        self._add_slider("Sensitivity", "sensitivity", 0.1, 1.0, 0.8, 0.05, "", 2)
        self._add_slider("Max Attenuation", "max_attenuation_db", 0.0, 30.0, 18.0, 1.0, " dB", 0)
        self._add_slider("Attack", "attack_ms", 0.1, 10.0, 1.0, 0.1, " ms", 1)
        self._add_slider("Release", "release_ms", 10.0, 100.0, 40.0, 1.0, " ms", 0)

        self.sync_tab_order()
        self.load_initial_state()
