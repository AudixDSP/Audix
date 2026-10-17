"""WebRTC Acoustic Echo Cancellation (AEC3) UI card."""
from __future__ import annotations

from typing import Any
from PyQt6.QtWidgets import QHBoxLayout, QLabel, QWidget

from dsp.filters.webrtc_apm import get_webrtc_binding
from ui.config_bridge import ConfigBridge
from ui.widgets.base_filter_card import BaseFilterCard
from ui.widgets.toggle_switch import ToggleSwitch


class WebRTCAECCard(BaseFilterCard):
    """Acoustic Echo Cancellation (WebRTC AEC3) card with collapsible accordion layout."""

    def __init__(
        self,
        bridge: ConfigBridge,
        parent: QWidget | None = None,
        initially_expanded: bool = False,
    ) -> None:
        super().__init__(
            bridge,
            "WebRTC Acoustic Echo Cancellation",
            "dsp.webrtc_aec",
            description="Speaker loopback cancellation (AEC3)",
            parent=parent,
            initially_expanded=initially_expanded,
            enable_config_key="dsp.webrtc_aec.enabled",
        )

        # Warning banner if WebRTC APM native library is unavailable
        binding = get_webrtc_binding()
        if binding is None:
            self._warning_label = QLabel(
                "WebRTC APM library not found. AEC is disabled.", self._body
            )
            self._warning_label.setObjectName("CardStatusLabel")
            self._warning_label.setStyleSheet("color: #f85149; font-size: 11px;")
            self._body_layout.addWidget(self._warning_label)
            self._toggle.setEnabled(False)
            self._toggle.setToolTip("WebRTC APM library not available")

        # ── Enforce High-Pass Switch ──
        hp_row = QHBoxLayout()
        hp_label = QLabel("Enforce High-Pass")
        hp_label.setObjectName("CardSubSectionTitle")
        hp_row.addWidget(hp_label)
        hp_row.addStretch()

        self._hp_toggle = ToggleSwitch()
        self._hp_toggle.setAccessibleName("Enforce High-Pass")
        hp_row.addWidget(self._hp_toggle)
        self._body_layout.addLayout(hp_row)

        # ── Stream Delay Slider ──
        self._delay_slider = self._add_slider(
            "Stream Delay",
            "stream_delay_ms",
            min_val=0.0,
            max_val=200.0,
            default=0.0,
            step=1.0,
            suffix=" ms",
            decimals=0,
            single_step=1.0,
        )

        self.sync_tab_order()

        self._hp_toggle.toggled_signal.connect(self._on_hp_toggled)
        self.load_initial_state()

    def _on_hp_toggled(self, enabled: bool) -> None:
        self._bridge.set("dsp.webrtc_aec.enforce_high_pass", enabled)

    def _on_config_changed(self, path: str, value: Any) -> None:
        super()._on_config_changed(path, value)
        if path == "dsp.webrtc_aec.enforce_high_pass":
            self._hp_toggle.set_checked_no_signal(bool(value))
        elif path == "":
            try:
                cfg = value.get("dsp", {}).get("webrtc_aec", {})
                if "enforce_high_pass" in cfg:
                    self._hp_toggle.set_checked_no_signal(bool(cfg["enforce_high_pass"]))
            except (AttributeError, TypeError):
                pass

    def load_initial_state(self) -> None:
        super().load_initial_state()
        val = self._bridge.get("dsp", "webrtc_aec", "enforce_high_pass")
        if val is not None:
            self._hp_toggle.set_checked_no_signal(bool(val))
        else:
            self._hp_toggle.set_checked_no_signal(True)
