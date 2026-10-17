"""WebRTC Auto Gain Control (AGC2) UI card."""
from __future__ import annotations

from typing import Any
from PyQt6.QtWidgets import QHBoxLayout, QLabel, QWidget

from dsp.filters.webrtc_apm import get_webrtc_binding
from ui.config_bridge import ConfigBridge
from ui.widgets.base_filter_card import BaseFilterCard
from ui.widgets.toggle_switch import ToggleSwitch


class WebRTCAGCCard(BaseFilterCard):
    """WebRTC Auto Gain Control (AGC2) card with collapsible accordion layout."""

    def __init__(
        self,
        bridge: ConfigBridge,
        parent: QWidget | None = None,
        initially_expanded: bool = False,
    ) -> None:
        super().__init__(
            bridge,
            "WebRTC Auto Gain Control (AGC2)",
            "dsp.webrtc_agc",
            description="Digital speech level normalization",
            parent=parent,
            initially_expanded=initially_expanded,
            enable_config_key="dsp.webrtc_agc.enabled",
        )

        binding = get_webrtc_binding()
        if binding is None:
            self._warning_label = QLabel(
                "WebRTC APM library not found. AGC is disabled.", self._body
            )
            self._warning_label.setObjectName("CardStatusLabel")
            self._warning_label.setStyleSheet("color: #f85149; font-size: 11px;")
            self._body_layout.addWidget(self._warning_label)
            self._toggle.setEnabled(False)
            self._toggle.setToolTip("WebRTC APM library not available")

        # ── Adaptive Digital Switch ──
        adaptive_row = QHBoxLayout()
        adaptive_label = QLabel("Adaptive Digital")
        adaptive_label.setObjectName("CardSubSectionTitle")
        adaptive_row.addWidget(adaptive_label)
        adaptive_row.addStretch()

        self._adaptive_toggle = ToggleSwitch()
        self._adaptive_toggle.setAccessibleName("Adaptive Digital")
        adaptive_row.addWidget(self._adaptive_toggle)
        self._body_layout.addLayout(adaptive_row)

        # ── Sliders ──
        self._add_slider("Fixed Gain", "fixed_gain_db", 0.0, 30.0, 0.0, 0.5, " dB", 1)
        self._add_slider("Headroom", "headroom_db", 0.0, 12.0, 5.0, 0.5, " dB", 1)
        self._add_slider("Max Gain", "max_gain_db", 0.0, 50.0, 30.0, 1.0, " dB", 0)
        self._add_slider("Initial Gain", "initial_gain_db", 0.0, 30.0, 15.0, 1.0, " dB", 0)
        self._add_slider("Max Gain Change Rate", "max_gain_change_db_per_sec", 1.0, 30.0, 6.0, 0.5, " dB/s", 1)
        self._add_slider("Max Output Noise", "max_output_noise_dbfs", -80.0, -30.0, -50.0, 1.0, " dBFS", 0)

        self.sync_tab_order()

        self._adaptive_toggle.toggled_signal.connect(self._on_adaptive_toggle)
        self.load_initial_state()

    def _on_adaptive_toggle(self, enabled: bool) -> None:
        self._bridge.set("dsp.webrtc_agc.adaptive_digital", enabled)

    def _on_config_changed(self, path: str, value: Any) -> None:
        super()._on_config_changed(path, value)
        if path == "dsp.webrtc_agc.adaptive_digital":
            self._adaptive_toggle.set_checked_no_signal(bool(value))
        elif path == "":
            try:
                cfg = value.get("dsp", {}).get("webrtc_agc", {})
                if "adaptive_digital" in cfg:
                    self._adaptive_toggle.set_checked_no_signal(bool(cfg["adaptive_digital"]))
            except (AttributeError, TypeError):
                pass

    def load_initial_state(self) -> None:
        super().load_initial_state()
        val = self._bridge.get("dsp", "webrtc_agc", "adaptive_digital")
        self._adaptive_toggle.set_checked_no_signal(bool(val) if val is not None else True)
