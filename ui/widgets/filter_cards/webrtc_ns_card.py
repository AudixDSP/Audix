"""WebRTC Noise Suppression UI card."""
from __future__ import annotations

from typing import Any
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QCursor
from PyQt6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QLabel,
    QSizePolicy,
    QWidget,
)

from dsp.filters.webrtc_apm import get_webrtc_binding
from ui.accessibility import install_combo_navigation_filter
from ui.config_bridge import ConfigBridge
from ui.widgets.base_filter_card import BaseFilterCard
from ui.widgets.toggle_switch import ToggleSwitch


class WebRTCNSCard(BaseFilterCard):
    """WebRTC Spectral Noise Suppression card with collapsible accordion layout."""

    _LEVELS = [
        ("Low", "low"),
        ("Moderate", "moderate"),
        ("High", "high"),
        ("Very High", "very_high"),
    ]

    def __init__(
        self,
        bridge: ConfigBridge,
        parent: QWidget | None = None,
        initially_expanded: bool = False,
    ) -> None:
        super().__init__(
            bridge,
            "WebRTC Noise Suppression",
            "dsp.webrtc_ns",
            description="Multi-band spectral suppression",
            parent=parent,
            initially_expanded=initially_expanded,
            enable_config_key="dsp.webrtc_ns.enabled",
        )

        self._updating_controls = False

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

        # ── Level Dropdown Row ──
        level_row = QHBoxLayout()
        level_row.setContentsMargins(0, 2, 0, 4)
        level_row.setSpacing(8)

        level_label = QLabel("Level:")
        level_label.setObjectName("CardFieldLabel")
        level_label.setFixedWidth(52)
        level_row.addWidget(level_label)

        self._level_combo = QComboBox(self._body)
        self._level_combo.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self._level_combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._level_combo.setAccessibleName("WebRTC Noise Suppression Level")
        install_combo_navigation_filter(self._level_combo)

        for label, val in self._LEVELS:
            self._level_combo.addItem(label, val)

        level_row.addWidget(self._level_combo)
        self._body_layout.addLayout(level_row)

        # ── Analyze Linear AEC Switch ──
        aec_row = QHBoxLayout()
        aec_label = QLabel("Analyze Linear AEC")
        aec_label.setObjectName("CardSubSectionTitle")
        aec_row.addWidget(aec_label)
        aec_row.addStretch()

        self._aec_toggle = ToggleSwitch()
        self._aec_toggle.setAccessibleName("Analyze Linear AEC")
        aec_row.addWidget(self._aec_toggle)
        self._body_layout.addLayout(aec_row)

        self.sync_tab_order()

        self._level_combo.currentIndexChanged.connect(self._on_level_changed)
        self._aec_toggle.toggled_signal.connect(self._on_aec_toggle)

        self.load_initial_state()

    def _on_level_changed(self, index: int) -> None:
        if self._updating_controls:
            return
        data = self._level_combo.currentData()
        if data is not None:
            self._bridge.set("dsp.webrtc_ns.level", str(data))

    def _on_aec_toggle(self, enabled: bool) -> None:
        self._bridge.set("dsp.webrtc_ns.analyze_linear_aec", enabled)

    def _on_config_changed(self, path: str, value: Any) -> None:
        super()._on_config_changed(path, value)
        if path == "dsp.webrtc_ns.level":
            self._set_combo_level(str(value))
        elif path == "dsp.webrtc_ns.analyze_linear_aec":
            self._aec_toggle.set_checked_no_signal(bool(value))
        elif path == "":
            try:
                cfg = value.get("dsp", {}).get("webrtc_ns", {})
                if "level" in cfg:
                    self._set_combo_level(str(cfg["level"]))
                if "analyze_linear_aec" in cfg:
                    self._aec_toggle.set_checked_no_signal(bool(cfg["analyze_linear_aec"]))
            except (AttributeError, TypeError):
                pass

    def _set_combo_level(self, level: str) -> None:
        self._updating_controls = True
        try:
            idx = self._level_combo.findData(level)
            if idx >= 0:
                self._level_combo.setCurrentIndex(idx)
        finally:
            self._updating_controls = False

    def load_initial_state(self) -> None:
        super().load_initial_state()
        lvl = self._bridge.get("dsp", "webrtc_ns", "level")
        self._set_combo_level(str(lvl) if lvl else "high")
        aec_linear = self._bridge.get("dsp", "webrtc_ns", "analyze_linear_aec")
        self._aec_toggle.set_checked_no_signal(bool(aec_linear) if aec_linear is not None else False)
