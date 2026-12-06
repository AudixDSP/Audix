"""WebRTC Noise Suppression UI card."""

from __future__ import annotations

from typing import Any

from PyQt6.QtWidgets import QWidget

from dsp.filters.webrtc import get_webrtc_binding
from ui.config_bridge import ConfigBridge
from ui.widgets.base_filter_card import BaseFilterCard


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
        dsp_prefix: str,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(
            bridge,
            "WebRTC Noise Suppression",
            "webrtc_ns",
            dsp_prefix=dsp_prefix,
            description="Multi-band spectral suppression",
            parent=parent,
            enable_config_key="webrtc_ns.enabled",
        )

        self._updating_controls = False

        if get_webrtc_binding() is None:
            self._disable_with_warning(
                "WebRTC APM library not found. Filter is disabled.",
                "WebRTC APM library not available",
            )

        self._level_combo = self._add_combo_row(
            "Level:",
            accessible_name="WebRTC Noise Suppression Level",
            label_width=52,
            items=self._LEVELS,
        )
        self._add_toggle_row("Analyze Linear AEC", "analyze_linear_aec")

        self.sync_tab_order()

        self._level_combo.currentIndexChanged.connect(self._on_level_changed)

        self.load_initial_state()
        self._refresh_extra()

    def _on_level_changed(self, _index: int) -> None:
        if self._updating_controls:
            return
        data = self._level_combo.currentData()
        if data is not None:
            self._set("webrtc_ns.level", str(data))

    def _on_config_changed(self, path: str, value: Any) -> None:
        super()._on_config_changed(path, value)
        if path == self._path("webrtc_ns.level"):
            self._set_combo_level(str(value))

    def _set_combo_level(self, level: str) -> None:
        self._updating_controls = True
        try:
            idx = self._level_combo.findData(level)
            if idx >= 0:
                self._level_combo.setCurrentIndex(idx)
        finally:
            self._updating_controls = False

    def _refresh_extra(self) -> None:
        self._set_combo_level(str(self._get("webrtc_ns.level")))
