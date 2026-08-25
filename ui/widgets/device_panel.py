"""Device settings cards and panel: Input Settings & Output Settings.

Provides distinct, balanced cards for Input (device, gain, force mono)
and Output (device, sidetone) with persistent selection and COW bridge updates.
"""
from __future__ import annotations

from typing import Any
import qtawesome as qta
from PyQt6.QtCore import QSize, Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QVBoxLayout,
    QWidget,
)

from core.device_mgr import AudioDeviceManager
from ui.config_bridge import ConfigBridge
from ui.widgets.param_slider import ParamSlider
from ui.widgets.toggle_switch import ToggleSwitch


class InputSettingsCard(QFrame):
    """Card containing Input Device dropdown, Input Gain slider, and Force Mono toggle."""

    device_changed = pyqtSignal(int)

    def __init__(
        self,
        device_manager: AudioDeviceManager,
        bridge: ConfigBridge,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("FilterCard")
        self.setAccessibleName("Input Audio Settings Card")
        self._dm = device_manager
        self._bridge = bridge
        self._inputs: dict[int, str] = {}
        self._is_populating = False

        card_lay = QVBoxLayout(self)
        card_lay.setContentsMargins(16, 14, 16, 14)
        card_lay.setSpacing(12)

        # ── Card Header ───────────────────────────────────────────────
        header_row = QHBoxLayout()
        header_row.setContentsMargins(0, 0, 0, 0)
        header_row.setSpacing(8)

        icon_lbl = QLabel()
        icon_lbl.setPixmap(qta.icon("fa5s.microphone", color="#e6edf3").pixmap(QSize(14, 14)))
        header_row.addWidget(icon_lbl)

        title_lbl = QLabel("INPUT SETTINGS")
        title_lbl.setObjectName("FilterTitle")
        title_lbl.setStyleSheet("font-size: 13px; font-weight: 700; letter-spacing: 1px;")
        header_row.addWidget(title_lbl)
        header_row.addStretch()
        card_lay.addLayout(header_row)

        # ── Input Device Selection ────────────────────────────────────
        in_col = QVBoxLayout()
        in_col.setSpacing(4)
        in_lbl = QLabel("Input Device")
        in_lbl.setObjectName("DeviceLabel")
        in_col.addWidget(in_lbl)

        self._in_combo = QComboBox()
        self._in_combo.setMinimumHeight(32)
        self._in_combo.setAccessibleName("Input Audio Device")
        self._in_combo.setToolTip("Select primary microphone or audio input hardware endpoint")
        self._in_combo.currentIndexChanged.connect(self._on_input_device_changed)
        in_col.addWidget(self._in_combo)
        card_lay.addLayout(in_col)

        # ── Input Gain Slider ─────────────────────────────────────────
        self._gain = ParamSlider(
            "Input Gain",
            bridge.get("engine", "input_gain_min", default=0.0),
            bridge.get("engine", "input_gain_max", default=4.0),
            bridge.get("engine", "input_gain", default=1.0),
            step=0.1,
            suffix="×",
            decimals=1,
        )
        self._gain.setAccessibleName("Input Gain Slider")
        self._gain.value_changed.connect(
            lambda v: self._bridge.set("engine.input_gain", v)
        )
        card_lay.addWidget(self._gain)

        # ── Force Mono Toggle ─────────────────────────────────────────
        mono_row = QHBoxLayout()
        mono_row.setContentsMargins(0, 2, 0, 2)
        mono_col = QVBoxLayout()
        mono_col.setSpacing(2)
        mono_lbl = QLabel("Force Mono")
        mono_lbl.setObjectName("DeviceLabel")
        mono_col.addWidget(mono_lbl)
        mono_sub = QLabel("Sum all input channels into a single mono stream")
        mono_sub.setStyleSheet("color: #8b949e; font-size: 11px;")
        mono_col.addWidget(mono_sub)
        mono_row.addLayout(mono_col)
        mono_row.addStretch()

        self._mono_toggle = ToggleSwitch(checked=bool(bridge.get("engine", "force_mono", default=False)))
        self._mono_toggle.setAccessibleName("Force Mono Input Toggle")
        self._mono_toggle.setToolTip("Toggle mono mixing for multi-channel inputs")
        self._mono_toggle.toggled_signal.connect(
            lambda v: self._bridge.set("engine.force_mono", v)
        )
        mono_row.addWidget(self._mono_toggle)
        card_lay.addLayout(mono_row)

        card_lay.addStretch()

        self._populate()
        self._bridge.config_changed.connect(self._on_config_changed)

    def _populate(self) -> None:
        self._is_populating = True
        host_idx = self._dm.default_host_api_index()
        self._inputs, _ = self._dm.get_clean_device_list(host_idx)

        self._in_combo.blockSignals(True)
        self._in_combo.clear()
        for idx, name in self._inputs.items():
            self._in_combo.addItem(name, idx)

        saved_in_name = self._bridge.get("device", "saved_input_name", default=None)
        in_selected_idx = -1
        if saved_in_name:
            for i in range(self._in_combo.count()):
                if self._in_combo.itemText(i) == saved_in_name:
                    in_selected_idx = i
                    break

        if in_selected_idx >= 0:
            self._in_combo.setCurrentIndex(in_selected_idx)
        elif self._in_combo.count() > 0:
            self._in_combo.setCurrentIndex(0)
        self._in_combo.blockSignals(False)

        self._is_populating = False

    def refresh_devices(self) -> None:
        self._populate()

    def _on_input_device_changed(self) -> None:
        if self._is_populating:
            return
        selected_name = self._in_combo.currentText()
        if selected_name:
            self._bridge.set("device.saved_input_name", selected_name)
        dev_idx = self.selected_device()
        if dev_idx is not None:
            self.device_changed.emit(dev_idx)

    def _on_config_changed(self, path: str, value: Any) -> None:
        if path == "device.host_api_name":
            self.refresh_devices()
        elif path == "engine.input_gain":
            self._gain.set_value(float(value))
        elif path == "engine.force_mono":
            self._mono_toggle.set_checked_no_signal(bool(value))
        elif path == "":
            try:
                self._gain.set_value(float(value["engine"]["input_gain"]))
                self._mono_toggle.set_checked_no_signal(bool(value["engine"]["force_mono"]))
            except (KeyError, TypeError):
                pass

    def selected_device(self) -> int | None:
        return self._in_combo.currentData()


class OutputSettingsCard(QFrame):
    """Card containing Output Device dropdown and Sidetone toggle."""

    device_changed = pyqtSignal(int)

    def __init__(
        self,
        device_manager: AudioDeviceManager,
        bridge: ConfigBridge,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("FilterCard")
        self.setAccessibleName("Output Audio Settings Card")
        self._dm = device_manager
        self._bridge = bridge
        self._outputs: dict[int, str] = {}
        self._is_populating = False

        card_lay = QVBoxLayout(self)
        card_lay.setContentsMargins(16, 14, 16, 14)
        card_lay.setSpacing(12)

        # ── Card Header ───────────────────────────────────────────────
        header_row = QHBoxLayout()
        header_row.setContentsMargins(0, 0, 0, 0)
        header_row.setSpacing(8)

        icon_lbl = QLabel()
        icon_lbl.setPixmap(qta.icon("fa5s.headphones", color="#e6edf3").pixmap(QSize(14, 14)))
        header_row.addWidget(icon_lbl)

        title_lbl = QLabel("OUTPUT SETTINGS")
        title_lbl.setObjectName("FilterTitle")
        title_lbl.setStyleSheet("font-size: 13px; font-weight: 700; letter-spacing: 1px;")
        header_row.addWidget(title_lbl)
        header_row.addStretch()
        card_lay.addLayout(header_row)

        # ── Output Device Selection ───────────────────────────────────
        out_col = QVBoxLayout()
        out_col.setSpacing(4)
        out_lbl = QLabel("Output Device")
        out_lbl.setObjectName("DeviceLabel")
        out_col.addWidget(out_lbl)

        self._out_combo = QComboBox()
        self._out_combo.setMinimumHeight(32)
        self._out_combo.setAccessibleName("Output Audio Device")
        self._out_combo.setToolTip("Select primary speakers, headphones, or virtual output cable")
        self._out_combo.currentIndexChanged.connect(self._on_output_device_changed)
        out_col.addWidget(self._out_combo)
        card_lay.addLayout(out_col)

        # ── Sidetone Toggle ───────────────────────────────────────────
        st_row = QHBoxLayout()
        st_row.setContentsMargins(0, 2, 0, 2)
        st_col = QVBoxLayout()
        st_col.setSpacing(2)
        st_lbl = QLabel("Sidetone (Zero-Latency Mic Monitor)")
        st_lbl.setObjectName("DeviceLabel")
        st_col.addWidget(st_lbl)
        st_sub = QLabel("Route unprocessed mic input directly to output headphones")
        st_sub.setStyleSheet("color: #8b949e; font-size: 11px;")
        st_col.addWidget(st_sub)
        st_row.addLayout(st_col)
        st_row.addStretch()

        self._sidetone_toggle = ToggleSwitch(checked=bool(bridge.get("sidetone", "enabled", default=False)))
        self._sidetone_toggle.setAccessibleName("Sidetone Mic Monitor Toggle")
        self._sidetone_toggle.setToolTip("Enable zero-latency microphone monitoring into headphones")
        self._sidetone_toggle.toggled_signal.connect(
            lambda v: self._bridge.set("sidetone.enabled", v)
        )
        st_row.addWidget(self._sidetone_toggle)
        card_lay.addLayout(st_row)

        # Informational specs note for visual balance
        note_frame = QFrame()
        note_frame.setStyleSheet(
            "background-color: rgba(255, 255, 255, 0.02); border: 1px solid rgba(255, 255, 255, 0.06); border-radius: 6px; padding: 6px;"
        )
        note_lay = QHBoxLayout(note_frame)
        note_lay.setContentsMargins(8, 6, 8, 6)
        note_lay.setSpacing(6)

        note_icon = QLabel()
        note_icon.setPixmap(qta.icon("fa5s.bolt", color="#8b949e").pixmap(QSize(12, 12)))
        note_lay.addWidget(note_icon)

        note_txt = QLabel("<b>Low-latency output:</b> 48kHz / 10ms frame buffer synced with DSP pipeline.")
        note_txt.setStyleSheet("color: #8b949e; font-size: 11px;")
        note_txt.setWordWrap(True)
        note_lay.addWidget(note_txt, stretch=1)
        card_lay.addWidget(note_frame)

        card_lay.addStretch()

        self._populate()
        self._bridge.config_changed.connect(self._on_config_changed)

    def _populate(self) -> None:
        self._is_populating = True
        host_idx = self._dm.default_host_api_index()
        _, self._outputs = self._dm.get_clean_device_list(host_idx)

        self._out_combo.blockSignals(True)
        self._out_combo.clear()
        for idx, name in self._outputs.items():
            self._out_combo.addItem(name, idx)

        saved_out_name = self._bridge.get("device", "saved_output_name", default=None)
        out_selected_idx = -1
        if saved_out_name:
            for i in range(self._out_combo.count()):
                if self._out_combo.itemText(i) == saved_out_name:
                    out_selected_idx = i
                    break

        if out_selected_idx >= 0:
            self._out_combo.setCurrentIndex(out_selected_idx)
        else:
            default_out_dev = self._dm.default_output_device_index()
            if default_out_dev is not None and default_out_dev in self._outputs:
                idx = self._out_combo.findData(default_out_dev)
                if idx >= 0:
                    self._out_combo.setCurrentIndex(idx)
            elif self._out_combo.count() > 0:
                self._out_combo.setCurrentIndex(0)
        self._out_combo.blockSignals(False)

        self._is_populating = False

    def refresh_devices(self) -> None:
        self._populate()

    def _on_output_device_changed(self) -> None:
        if self._is_populating:
            return
        selected_name = self._out_combo.currentText()
        if selected_name:
            self._bridge.set("device.saved_output_name", selected_name)
        dev_idx = self.selected_device()
        if dev_idx is not None:
            self.device_changed.emit(dev_idx)

    def _on_config_changed(self, path: str, value: Any) -> None:
        if path == "device.host_api_name":
            self.refresh_devices()
        elif path == "sidetone.enabled":
            self._sidetone_toggle.set_checked_no_signal(bool(value))
        elif path == "":
            try:
                self._sidetone_toggle.set_checked_no_signal(bool(value["sidetone"]["enabled"]))
            except (KeyError, TypeError):
                pass

    def selected_device(self) -> int | None:
        return self._out_combo.currentData()


class DeviceSettingsPanel(QWidget):
    """Container grouping InputSettingsCard and OutputSettingsCard into a balanced horizontal row."""

    devices_selected = pyqtSignal(int, int)

    def __init__(
        self,
        device_manager: AudioDeviceManager,
        bridge: ConfigBridge,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)

        self.input_card = InputSettingsCard(device_manager, bridge, self)
        self.output_card = OutputSettingsCard(device_manager, bridge, self)

        layout.addWidget(self.input_card, stretch=1)
        layout.addWidget(self.output_card, stretch=1)

    def refresh_devices(self) -> None:
        self.input_card.refresh_devices()
        self.output_card.refresh_devices()

    def selected_input(self) -> int | None:
        return self.input_card.selected_device()

    def selected_output(self) -> int | None:
        return self.output_card.selected_device()


# Backwards compatibility alias
DevicePanel = DeviceSettingsPanel
