"""WebRTC Acoustic Echo Cancellation (AEC3) UI card."""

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

from core.device_mgr import AudioDeviceManager
from dsp.filters.webrtc_apm import get_webrtc_binding
from ui.accessibility import install_combo_navigation_filter
from ui.config_bridge import ConfigBridge
from ui.widgets.base_filter_card import BaseFilterCard
from ui.widgets.toggle_switch import ToggleSwitch


class WebRTCAECCard(BaseFilterCard):
    """Acoustic Echo Cancellation (WebRTC AEC3) card with collapsible accordion layout."""

    def __init__(
        self,
        bridge: ConfigBridge,
        dsp_prefix: str,
        parent: QWidget | None = None,
        initially_expanded: bool = False,
        device_manager: AudioDeviceManager | None = None,
        watch_bridge: Any | None = None,
    ) -> None:
        super().__init__(
            bridge,
            "WebRTC Acoustic Echo Cancellation",
            "webrtc_aec",
            dsp_prefix=dsp_prefix,
            description="Speaker loopback cancellation (AEC3)",
            parent=parent,
            initially_expanded=initially_expanded,
            enable_config_key="webrtc_aec.enabled",
        )

        self._dm = device_manager
        self._watch_bridge = watch_bridge or bridge.watch_bridge

        # Warning banner if WebRTC APM native library is unavailable
        binding = get_webrtc_binding()
        if binding is None:
            self._warning_label = QLabel("WebRTC APM library not found. AEC is disabled.", self._body)
            self._warning_label.setObjectName("CardStatusLabel")
            self._warning_label.setStyleSheet("color: #f85149; font-size: 11px;")
            self._body_layout.addWidget(self._warning_label)
            self._toggle.setEnabled(False)
            self._toggle.setToolTip("WebRTC APM library not available")

        # ── Reference Output Device ──
        ref_row = QHBoxLayout()
        ref_row.setContentsMargins(0, 2, 0, 4)
        ref_row.setSpacing(8)

        ref_label = QLabel("Reference Device:")
        ref_label.setObjectName("CardFieldLabel")
        ref_label.setFixedWidth(120)
        ref_row.addWidget(ref_label)

        self._ref_combo = QComboBox(self._body)
        self._ref_combo.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self._ref_combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._ref_combo.setAccessibleName("Reference Output Device")
        install_combo_navigation_filter(self._ref_combo)
        ref_row.addWidget(self._ref_combo)
        self._body_layout.addLayout(ref_row)

        self._populate_devices()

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
            step=1.0,
            suffix=" ms",
            decimals=0,
            single_step=1.0,
        )

        self.sync_tab_order()

        self._ref_combo.currentIndexChanged.connect(self._on_ref_device_changed)
        self._hp_toggle.toggled_signal.connect(self._on_hp_toggled)
        if self._watch_bridge is not None:
            self._watch_bridge.devices_changed.connect(self._populate_devices)
        self.load_initial_state()

    def _populate_devices(self, changeset: Any = None) -> None:
        current_selection = self._ref_combo.currentText()
        if not current_selection:
            current_selection = self._get("webrtc_aec.reference_device") or ""

        self._ref_combo.blockSignals(True)
        self._ref_combo.clear()

        outputs: dict[int, str] = {}
        if self._watch_bridge is not None and self._watch_bridge.devices:
            for d in self._watch_bridge.output_devices:
                pa_idx = d.portaudio_index if d.portaudio_index is not None else (self._dm.get_cached_catalog().name_to_output_index.get(d.name.lower()) if self._dm else None)
                if pa_idx is not None:
                    outputs[pa_idx] = d.name
        elif self._dm is not None:
            host_idx = self._dm.default_host_api_index()
            _, outputs = self._dm.get_clean_device_list(host_idx)

        for idx, name in outputs.items():
            self._ref_combo.addItem(name, idx)

        if current_selection:
            self._select_reference_device(current_selection)

        self._ref_combo.blockSignals(False)

    def _on_ref_device_changed(self) -> None:
        selected_name = self._ref_combo.currentText()
        if selected_name:
            self._set("webrtc_aec.reference_device", selected_name)

    def _on_hp_toggled(self, enabled: bool) -> None:
        self._set("webrtc_aec.enforce_high_pass", enabled)

    def _select_reference_device(self, val: str) -> None:
        self._ref_combo.blockSignals(True)
        selected_idx = -1
        if val:
            for i in range(self._ref_combo.count()):
                if self._ref_combo.itemText(i) == val:
                    selected_idx = i
                    break

        if selected_idx >= 0:
            self._ref_combo.setCurrentIndex(selected_idx)
        else:
            default_out_dev = self._dm.default_output_device_index() if self._dm else None
            idx = self._ref_combo.findData(default_out_dev) if default_out_dev is not None else -1
            if idx >= 0:
                self._ref_combo.setCurrentIndex(idx)
            elif self._ref_combo.count() > 0:
                self._ref_combo.setCurrentIndex(0)
            if self._ref_combo.currentText():
                self._set("webrtc_aec.reference_device", self._ref_combo.currentText())

        self._ref_combo.blockSignals(False)

    def _on_config_changed(self, path: str, value: Any) -> None:
        super()._on_config_changed(path, value)
        if path == self._path("webrtc_aec.enforce_high_pass"):
            self._hp_toggle.set_checked_no_signal(bool(value))
        elif path == self._path("webrtc_aec.reference_device"):
            self._select_reference_device(str(value or ""))
        elif path == "device.host_api_name":
            self._populate_devices()
            self._refresh_extra()

    def _refresh_extra(self) -> None:
        val = self._get("webrtc_aec.enforce_high_pass")
        if val is not None:
            self._hp_toggle.set_checked_no_signal(bool(val))
        else:
            self._hp_toggle.set_checked_no_signal(True)

        ref_val = self._get("webrtc_aec.reference_device") or ""
        self._select_reference_device(str(ref_val))

    def load_initial_state(self) -> None:
        super().load_initial_state()
        self._refresh_extra()

    def cleanup(self) -> None:
        if self._watch_bridge is not None:
            try:
                self._watch_bridge.devices_changed.disconnect(self._populate_devices)
            except (TypeError, RuntimeError):
                pass
        super().cleanup()
