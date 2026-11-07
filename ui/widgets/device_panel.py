"""Device settings cards and panel: Audio Devices (Left) & Controls/Presets (Right).

Provides a clean, space-efficient 2-column layout for the top of DSP Core:
- Left Column: Audio Devices (Input Device, Output Device, Input Gain)
- Right Column: Controls & Presets (Preset Combo + Edit Dialog, Force Mono, Sidetone)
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
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from core.device_mgr import AudioDeviceManager
from ui.accessibility import FocusContainerMixin, install_combo_navigation_filter
from ui.config_bridge import ConfigBridge
from ui.theme import get_icon
from ui.widgets.param_slider import ParamSlider
from ui.widgets.preset_dialog import PresetManagerDialog
from ui.widgets.toggle_switch import ToggleSwitch


class BaseSettingsCard(QFrame, FocusContainerMixin):
    """Base panel card providing self-contained linear arrow navigation and automatic tab order."""


class AudioDevicesCard(BaseSettingsCard):
    """Left column card containing Input Device, Output Device, and Input Gain slider."""

    device_changed = pyqtSignal(int)

    def __init__(
        self,
        device_manager: AudioDeviceManager,
        bridge: ConfigBridge,
        parent: QWidget | None = None,
        bus_id: str | None = None,
        watch_bridge: Any | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("FilterCard")
        self.setAccessibleName("")
        self._dm = device_manager
        self._bridge = bridge
        self._watch_bridge = watch_bridge or getattr(bridge, "watch_bridge", None)
        self._bus_id = bus_id or bridge.get_active_bus()
        self._is_populating = False

        card_lay = QVBoxLayout(self)
        card_lay.setContentsMargins(16, 14, 16, 14)
        card_lay.setSpacing(10)

        # ── Card Header ───────────────────────────────────────────────
        header_row = QHBoxLayout()
        header_row.setContentsMargins(0, 0, 0, 0)
        header_row.setSpacing(8)

        self._icon_lbl = QLabel()
        self._icon_lbl.setPixmap(get_icon("fa5s.microphone").pixmap(QSize(14, 14)))
        header_row.addWidget(self._icon_lbl)

        title_lbl = QLabel("AUDIO DEVICES")
        title_lbl.setObjectName("FilterTitle")
        header_row.addWidget(title_lbl)
        header_row.addStretch()
        card_lay.addLayout(header_row)

        # ── 1. Input Device Selection & Input Gain ────────────────────
        in_col = QVBoxLayout()
        in_col.setSpacing(4)
        in_lbl = QLabel("Input Device")
        in_lbl.setObjectName("DeviceLabel")
        in_col.addWidget(in_lbl)

        self._in_combo = QComboBox()
        self._in_combo.setAccessibleName("Input Device")
        install_combo_navigation_filter(self._in_combo)
        self._in_combo.currentIndexChanged.connect(self._on_input_device_changed)
        in_col.addWidget(self._in_combo)

        raw_min = float(bridge.get("engine", "raw_input_gain_min"))
        raw_max = float(bridge.get("engine", "raw_input_gain_max"))
        raw_step = float(bridge.get("engine", "raw_input_gain_step"))
        initial_raw = float(bridge.get(f"buses.{self._bus_id}.engine", "raw_input_gain"))
        self._raw_gain = ParamSlider(
            "Input Vol",
            raw_min,
            raw_max,
            initial_raw,
            step=raw_step,
            suffix="%",
            decimals=2,
            display_as_percent=True,
        )
        self._raw_gain.setAccessibleName("Input Volume")
        self._raw_gain.value_changed.connect(self._on_raw_gain_changed)
        in_col.addWidget(self._raw_gain)
        card_lay.addLayout(in_col)

        # ── 2. Output Device Selection & Output Gain ───────────────────
        out_col = QVBoxLayout()
        out_col.setSpacing(4)
        out_lbl = QLabel("Output Device")
        out_lbl.setObjectName("DeviceLabel")
        out_col.addWidget(out_lbl)

        self._out_combo = QComboBox()
        self._out_combo.setAccessibleName("Output Device")
        install_combo_navigation_filter(self._out_combo)
        self._out_combo.currentIndexChanged.connect(self._on_output_device_changed)
        out_col.addWidget(self._out_combo)

        out_min = float(bridge.get("engine", "output_gain_min"))
        out_max = float(bridge.get("engine", "output_gain_max"))
        out_step = float(bridge.get("engine", "output_gain_step"))
        initial_out = float(bridge.get(f"buses.{self._bus_id}.engine", "output_gain"))
        self._out_gain = ParamSlider(
            "Output Vol",
            out_min,
            out_max,
            initial_out,
            step=out_step,
            suffix="%",
            decimals=2,
            display_as_percent=True,
        )
        self._out_gain.setAccessibleName("Output Volume")
        self._out_gain.value_changed.connect(self._on_output_gain_changed)
        out_col.addWidget(self._out_gain)
        self._gain = self._out_gain  # alias for backwards compatibility
        card_lay.addLayout(out_col)

        card_lay.addStretch()

        self._populate()
        self._bridge.config_changed.connect(self._on_config_changed)
        if self._watch_bridge is not None:
            self._watch_bridge.devices_changed.connect(self._on_devices_changed)
        self.sync_tab_order()

    def _on_devices_changed(self, changeset: Any = None) -> None:
        self.refresh_devices()

    def refresh_devices(self) -> None:
        """Dynamically refresh available input and output devices on hotplug."""
        self._populate()

    def _populate(self) -> None:
        self._is_populating = True

        if self._watch_bridge is not None and self._watch_bridge.devices:
            input_items = [
                (d.name, d.portaudio_index if d.portaudio_index is not None else (self._dm.get_cached_catalog().name_to_input_index.get(d.name.lower()) if self._dm else None))
                for d in self._watch_bridge.input_devices
            ]
            output_items = [
                (d.name, d.portaudio_index if d.portaudio_index is not None else (self._dm.get_cached_catalog().name_to_output_index.get(d.name.lower()) if self._dm else None))
                for d in self._watch_bridge.output_devices
            ]
        else:
            host_idx = self._dm.default_host_api_index()
            clean_ins, clean_outs = self._dm.get_clean_device_list(host_idx)
            input_items = [(name, idx) for idx, name in clean_ins.items()]
            output_items = [(name, idx) for idx, name in clean_outs.items()]

        # Populate Inputs
        self._in_combo.blockSignals(True)
        self._in_combo.clear()
        for name, idx in input_items:
            self._in_combo.addItem(name, idx)

        saved_in_name = None
        if self._bus_id:
            saved_in_name = self._bridge.get(f"buses.{self._bus_id}.device", "saved_input_name")

        in_selected_idx = -1
        if saved_in_name:
            for i in range(self._in_combo.count()):
                if self._in_combo.itemText(i) == saved_in_name:
                    in_selected_idx = i
                    break

        if in_selected_idx >= 0:
            self._in_combo.setCurrentIndex(in_selected_idx)
        else:
            default_in_dev = self._dm.default_input_device_index() if self._dm else None
            idx = self._in_combo.findData(default_in_dev) if default_in_dev is not None else -1
            if idx >= 0:
                self._in_combo.setCurrentIndex(idx)
            elif self._in_combo.count() > 0:
                self._in_combo.setCurrentIndex(0)
            if self._bus_id and self._in_combo.currentText():
                self._bridge.set(f"buses.{self._bus_id}.device.saved_input_name", self._in_combo.currentText())

        self._in_combo.blockSignals(False)

        # Populate Outputs
        self._out_combo.blockSignals(True)
        self._out_combo.clear()
        for name, idx in output_items:
            self._out_combo.addItem(name, idx)

        saved_out_name = None
        if self._bus_id:
            saved_out_name = self._bridge.get(f"buses.{self._bus_id}.device", "saved_output_name")

        out_selected_idx = -1
        if saved_out_name:
            for i in range(self._out_combo.count()):
                if self._out_combo.itemText(i) == saved_out_name:
                    out_selected_idx = i
                    break

        if out_selected_idx >= 0:
            self._out_combo.setCurrentIndex(out_selected_idx)
        else:
            default_out_dev = self._dm.default_output_device_index() if self._dm else None
            idx = self._out_combo.findData(default_out_dev) if default_out_dev is not None else -1
            if idx >= 0:
                self._out_combo.setCurrentIndex(idx)
            elif self._out_combo.count() > 0:
                self._out_combo.setCurrentIndex(0)
            if self._bus_id and self._out_combo.currentText():
                self._bridge.set(f"buses.{self._bus_id}.device.saved_output_name", self._out_combo.currentText())

        self._out_combo.blockSignals(False)

        self._is_populating = False

    def set_bus_id(self, bus_id: str) -> None:
        self._bus_id = bus_id
        self._populate()
        if self._bus_id:
            raw_val = float(self._bridge.get(f"buses.{self._bus_id}.engine", "raw_input_gain"))
            self._raw_gain.set_value(raw_val)
            out_val = float(self._bridge.get(f"buses.{self._bus_id}.engine", "output_gain"))
            self._out_gain.set_value(out_val)

    def _on_input_device_changed(self) -> None:
        if self._is_populating:
            return
        selected_name = self._in_combo.currentText()
        if selected_name and self._bus_id:
            self._bridge.set(f"buses.{self._bus_id}.device.saved_input_name", selected_name)
        dev_idx = self.selected_input_device()
        if dev_idx is not None:
            self.device_changed.emit(dev_idx)

    def _on_output_device_changed(self) -> None:
        if self._is_populating:
            return
        selected_name = self._out_combo.currentText()
        if selected_name and self._bus_id:
            self._bridge.set(f"buses.{self._bus_id}.device.saved_output_name", selected_name)
        dev_idx = self.selected_output_device()
        if dev_idx is not None:
            self.device_changed.emit(dev_idx)

    def _on_raw_gain_changed(self, v: float) -> None:
        if self._bus_id:
            self._bridge.set(f"buses.{self._bus_id}.engine.raw_input_gain", v)

    def _on_output_gain_changed(self, v: float) -> None:
        if self._bus_id:
            self._bridge.set(f"buses.{self._bus_id}.engine.output_gain", v)

    def _on_config_changed(self, path: str, value: Any) -> None:
        if path == "device.host_api_name":
            self.refresh_devices()
        elif self._bus_id and path == f"buses.{self._bus_id}.engine.raw_input_gain":
            self._raw_gain.set_value(float(value))
        elif self._bus_id and path == f"buses.{self._bus_id}.engine.output_gain":
            self._out_gain.set_value(float(value))
        elif self._bus_id and path == f"buses.{self._bus_id}.engine":
            if isinstance(value, dict):
                if "raw_input_gain" in value:
                    self._raw_gain.set_value(float(value["raw_input_gain"]))
                if "output_gain" in value:
                    self._out_gain.set_value(float(value["output_gain"]))
        elif self._bus_id and path == f"buses.{self._bus_id}.device.saved_input_name":
            if not self._is_populating and value:
                idx = self._in_combo.findText(str(value))
                if idx >= 0 and idx != self._in_combo.currentIndex():
                    self._in_combo.blockSignals(True)
                    self._in_combo.setCurrentIndex(idx)
                    self._in_combo.blockSignals(False)
        elif self._bus_id and path == f"buses.{self._bus_id}.device.saved_output_name":
            if not self._is_populating and value:
                idx = self._out_combo.findText(str(value))
                if idx >= 0 and idx != self._out_combo.currentIndex():
                    self._out_combo.blockSignals(True)
                    self._out_combo.setCurrentIndex(idx)
                    self._out_combo.blockSignals(False)
        elif path == "":
            if isinstance(value, dict) and self._bus_id:
                bus_data = value.get("buses", {}).get(self._bus_id, {})
                if isinstance(bus_data, dict):
                    eng = bus_data.get("engine", {})
                    if isinstance(eng, dict):
                        if "raw_input_gain" in eng:
                            self._raw_gain.set_value(float(eng["raw_input_gain"]))
                        if "output_gain" in eng:
                            self._out_gain.set_value(float(eng["output_gain"]))
            self._populate()


    def selected_input_device(self) -> int | None:
        data = self._in_combo.currentData()
        if isinstance(data, int):
            return data
        name = self._in_combo.currentText()
        return self._dm.get_cached_catalog().name_to_input_index.get(name.lower()) if self._dm else None

    def selected_output_device(self) -> int | None:
        data = self._out_combo.currentData()
        if isinstance(data, int):
            return data
        name = self._out_combo.currentText()
        return self._dm.get_cached_catalog().name_to_output_index.get(name.lower()) if self._dm else None

    def update_theme(self, theme_mode: str | None = None) -> None:
        """Refresh icons for the active theme."""
        self._icon_lbl.setPixmap(get_icon("fa5s.microphone", theme_mode=theme_mode).pixmap(QSize(14, 14)))


class ControlsAndPresetsCard(BaseSettingsCard):
    """Right column card containing Preset Combobox, Edit Modal button, Force Mono, and Sidetone controls."""

    def __init__(
        self,
        bridge: ConfigBridge,
        device_manager: AudioDeviceManager | None = None,
        parent: QWidget | None = None,
        bus_id: str | None = None,
        watch_bridge: Any | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("FilterCard")
        self.setAccessibleName("")
        self._bridge = bridge
        self._dm = device_manager
        self._watch_bridge = watch_bridge or getattr(bridge, "watch_bridge", None)
        self._bus_id = bus_id or bridge.get_active_bus()
        self._is_populating_sidetone = False

        card_lay = QVBoxLayout(self)
        card_lay.setContentsMargins(16, 14, 16, 14)
        card_lay.setSpacing(10)

        # ── Card Header ───────────────────────────────────────────────
        header_row = QHBoxLayout()
        header_row.setContentsMargins(0, 0, 0, 0)
        header_row.setSpacing(8)

        self._icon_lbl = QLabel()
        self._icon_lbl.setPixmap(get_icon("fa5s.sliders-h").pixmap(QSize(14, 14)))
        header_row.addWidget(self._icon_lbl)

        title_lbl = QLabel("PRESETS & ROUTING")
        title_lbl.setObjectName("FilterTitle")
        header_row.addWidget(title_lbl)
        header_row.addStretch()
        card_lay.addLayout(header_row)

        # ── 1. Preset Profile Selection + Edit Button ─────────────────
        preset_col = QVBoxLayout()
        preset_col.setSpacing(4)
        preset_lbl = QLabel("Active Preset")
        preset_lbl.setObjectName("DeviceLabel")
        preset_col.addWidget(preset_lbl)

        preset_row = QHBoxLayout()
        preset_row.setSpacing(6)

        self._preset_combo = QComboBox()
        self._preset_combo.setObjectName("PresetCombo")
        self._preset_combo.setAccessibleName("Active Preset")
        install_combo_navigation_filter(self._preset_combo)
        self._preset_combo.currentIndexChanged.connect(self._on_preset_changed)
        preset_row.addWidget(self._preset_combo, stretch=1)

        self._edit_btn = QPushButton(" Edit")
        self._edit_btn.setObjectName("PresetEditButton")
        self._edit_btn.setIcon(get_icon("fa5s.edit"))
        self._edit_btn.setIconSize(QSize(13, 13))
        self._edit_btn.setAccessibleName("Manage Presets")
        self._edit_btn.clicked.connect(self._on_edit_presets_clicked)
        preset_row.addWidget(self._edit_btn)

        preset_col.addLayout(preset_row)
        card_lay.addLayout(preset_col)

        # ── 2. Force Mono Toggle ──────────────────────────────────────
        mono_row = QHBoxLayout()
        mono_row.setContentsMargins(0, 2, 0, 2)
        mono_col = QVBoxLayout()
        mono_col.setSpacing(2)
        mono_lbl = QLabel("Force Mono")
        mono_lbl.setObjectName("DeviceLabel")
        mono_col.addWidget(mono_lbl)
        mono_sub = QLabel("Mix to mono")
        mono_sub.setObjectName("DeviceSubLabel")
        mono_col.addWidget(mono_sub)
        mono_row.addLayout(mono_col)
        mono_row.addStretch()

        mono_val = bool(bridge.get(f"buses.{self._bus_id}.engine", "force_mono")) if self._bus_id else False
        self._mono_toggle = ToggleSwitch(checked=mono_val)
        self._mono_toggle.setAccessibleName("Force Mono")
        self._mono_toggle.toggled_signal.connect(self._on_mono_toggled)
        mono_row.addWidget(self._mono_toggle)
        card_lay.addLayout(mono_row)

        # ── 3. Sidetone Toggle ────────────────────────────────────────
        st_row = QHBoxLayout()
        st_row.setContentsMargins(0, 2, 0, 2)
        st_col = QVBoxLayout()
        st_col.setSpacing(2)
        st_lbl = QLabel("Sidetone")
        st_lbl.setObjectName("DeviceLabel")
        st_col.addWidget(st_lbl)
        st_sub = QLabel("Direct mic monitoring")
        st_sub.setObjectName("DeviceSubLabel")
        st_col.addWidget(st_sub)
        st_row.addLayout(st_col)
        st_row.addStretch()

        self._sidetone_toggle = ToggleSwitch(checked=self._is_sidetone_active_for_bus())
        self._sidetone_toggle.setAccessibleName("Sidetone")
        self._sidetone_toggle.toggled_signal.connect(self._on_sidetone_toggled)
        st_row.addWidget(self._sidetone_toggle)
        card_lay.addLayout(st_row)

        # ── 4. Sidetone Output Device Selection ───────────────────────
        st_dev_col = QVBoxLayout()
        st_dev_col.setSpacing(4)
        st_dev_lbl = QLabel("Sidetone Output Device")
        st_dev_lbl.setObjectName("DeviceLabel")
        st_dev_col.addWidget(st_dev_lbl)

        self._sidetone_combo = QComboBox()
        self._sidetone_combo.setAccessibleName("Sidetone Output Device")
        install_combo_navigation_filter(self._sidetone_combo)
        self._sidetone_combo.currentIndexChanged.connect(self._on_sidetone_device_changed)
        st_dev_col.addWidget(self._sidetone_combo)
        card_lay.addLayout(st_dev_col)

        # ── 5. Sidetone Volume Slider ─────────────────────────────────
        st_min = float(bridge.get("sidetone", "volume_min"))
        st_max = float(bridge.get("sidetone", "volume_max"))
        st_step = float(bridge.get("sidetone", "volume_step"))
        self._sidetone_volume = ParamSlider(
            "Sidetone Vol",
            st_min,
            st_max,
            bridge.get("sidetone", "volume"),
            step=st_step,
            suffix="%",
            decimals=2,
            display_as_percent=True,
        )
        self._sidetone_volume.setAccessibleName("Sidetone Volume")
        self._sidetone_volume.value_changed.connect(
            lambda v: self._bridge.set("sidetone.volume", v)
        )
        card_lay.addWidget(self._sidetone_volume)

        card_lay.addStretch()

        self.exclude_from_arrow_nav(self._edit_btn)
        self.sync_tab_order()

        self._populate_presets()
        self.refresh_sidetone_devices()
        self._bridge.preset_list_changed.connect(self._populate_presets)
        self._bridge.config_changed.connect(self._on_config_changed)
        if self._watch_bridge is not None:
            self._watch_bridge.devices_changed.connect(self.refresh_sidetone_devices)

    def refresh_sidetone_devices(self, changeset: Any = None) -> None:
        """Populate available output devices for Sidetone and restore saved/default device."""
        if self._dm is None and self._watch_bridge is None:
            return
        self._is_populating_sidetone = True

        if self._watch_bridge is not None and self._watch_bridge.devices:
            output_items = [
                (d.name, d.portaudio_index if d.portaudio_index is not None else (self._dm.get_cached_catalog().name_to_output_index.get(d.name.lower()) if self._dm else None))
                for d in self._watch_bridge.output_devices
            ]
        else:
            host_idx = self._dm.default_host_api_index() if self._dm else None
            _, clean_outs = self._dm.get_clean_device_list(host_idx) if self._dm else ({}, {})
            output_items = [(name, idx) for idx, name in clean_outs.items()]

        self._sidetone_combo.blockSignals(True)
        self._sidetone_combo.clear()
        for name, idx in output_items:
            self._sidetone_combo.addItem(name, idx)

        saved_name = self._bridge.get("sidetone", "saved_device_name")
        selected_idx = -1
        if saved_name:
            for i in range(self._sidetone_combo.count()):
                if self._sidetone_combo.itemText(i) == saved_name:
                    selected_idx = i
                    break

        if selected_idx >= 0:
            self._sidetone_combo.setCurrentIndex(selected_idx)
        else:
            default_out = self._dm.default_output_device_index() if self._dm else None
            idx = self._sidetone_combo.findData(default_out) if default_out is not None else -1
            if idx >= 0:
                self._sidetone_combo.setCurrentIndex(idx)
            elif self._sidetone_combo.count() > 0:
                self._sidetone_combo.setCurrentIndex(0)
            if self._sidetone_combo.currentText():
                self._bridge.set("sidetone.saved_device_name", self._sidetone_combo.currentText())

        # Sync detected active sidetone device into configuration
        current_dev_idx = self.selected_sidetone_device()
        current_dev_name = self._sidetone_combo.currentText()
        if current_dev_idx is not None:
            self._bridge.set("sidetone.device_index", current_dev_idx)
            if current_dev_name:
                self._bridge.set("sidetone.saved_device_name", current_dev_name)

        self._sidetone_combo.blockSignals(False)
        self._is_populating_sidetone = False

    def selected_sidetone_device(self) -> int | None:
        idx = self._sidetone_combo.currentIndex()
        if idx >= 0:
            data = self._sidetone_combo.itemData(idx)
            if isinstance(data, int):
                return data
            name = self._sidetone_combo.itemText(idx)
            return self._dm.get_cached_catalog().name_to_output_index.get(name.lower()) if self._dm else None
        return None

    def _on_sidetone_device_changed(self) -> None:
        if self._is_populating_sidetone:
            return
        dev_idx = self.selected_sidetone_device()
        dev_name = self._sidetone_combo.currentText()
        if dev_name:
            self._bridge.set("sidetone.saved_device_name", dev_name)
        if dev_idx is not None:
            self._bridge.set("sidetone.device_index", dev_idx)

    def _populate_presets(self) -> None:
        self._preset_combo.blockSignals(True)
        self._preset_combo.clear()
        presets = self._bridge.list_presets()
        active = self._bridge.get_active_preset(self._bus_id)
        self._preset_combo.addItems(presets)
        idx = self._preset_combo.findText(active)
        if idx >= 0:
            self._preset_combo.setCurrentIndex(idx)
        elif self._preset_combo.count() > 0:
            self._preset_combo.setCurrentIndex(0)
        self._preset_combo.blockSignals(False)

    def _is_sidetone_active_for_bus(self) -> bool:
        enabled = bool(self._bridge.get("sidetone", "enabled"))
        source_bus = self._bridge.get("sidetone", "source_bus")
        return enabled and (source_bus == self._bus_id)

    def _update_sidetone_toggle(self) -> None:
        self._sidetone_toggle.set_checked_no_signal(self._is_sidetone_active_for_bus())

    def _on_mono_toggled(self, checked: bool) -> None:
        if self._bus_id:
            self._bridge.set(f"buses.{self._bus_id}.engine.force_mono", checked)

    def _on_sidetone_toggled(self, checked: bool) -> None:
        if checked:
            if self._bus_id:
                self._bridge.set("sidetone.source_bus", self._bus_id)
            self._bridge.set("sidetone.enabled", True)
        else:
            self._bridge.set("sidetone.enabled", False)

    def set_bus_id(self, bus_id: str) -> None:
        self._bus_id = bus_id
        self._populate_presets()
        if self._bus_id:
            mono_val = bool(self._bridge.get(f"buses.{self._bus_id}.engine", "force_mono"))
            self._mono_toggle.set_checked_no_signal(mono_val)
        self._update_sidetone_toggle()

    def _on_preset_changed(self) -> None:
        selected_name = self._preset_combo.currentText()
        if selected_name and selected_name != self._bridge.get_active_preset(self._bus_id):
            self._bridge.apply_preset(selected_name, bus_id=self._bus_id)

    def _on_edit_presets_clicked(self) -> None:
        dialog = PresetManagerDialog(self._bridge, self.window(), bus_id=self._bus_id)
        dialog.exec()

    def _on_config_changed(self, path: str, value: Any) -> None:
        if path == "device.host_api_name":
            self.refresh_sidetone_devices()
        elif self._bus_id and path == f"buses.{self._bus_id}.engine.force_mono":
            self._mono_toggle.set_checked_no_signal(bool(value))
        elif self._bus_id and path == f"buses.{self._bus_id}.engine":
            if isinstance(value, dict) and "force_mono" in value:
                self._mono_toggle.set_checked_no_signal(bool(value["force_mono"]))
        elif path == "sidetone.enabled" or path == "sidetone.source_bus":
            self._update_sidetone_toggle()
        elif path == "sidetone.volume":
            self._sidetone_volume.set_value(float(value))
        elif path == "sidetone.device_index":
            if not self._is_populating_sidetone and value is not None:
                idx = self._sidetone_combo.findData(int(value))
                if idx >= 0 and idx != self._sidetone_combo.currentIndex():
                    self._sidetone_combo.blockSignals(True)
                    self._sidetone_combo.setCurrentIndex(idx)
                    self._sidetone_combo.blockSignals(False)
        elif path == "active_preset" or (self._bus_id and path == f"buses.{self._bus_id}.active_preset"):
            self._populate_presets()
        elif path == "":
            if isinstance(value, dict):
                if self._bus_id:
                    bus_data = value.get("buses", {}).get(self._bus_id, {})
                    if isinstance(bus_data, dict):
                        eng = bus_data.get("engine", {})
                        if isinstance(eng, dict) and "force_mono" in eng:
                            self._mono_toggle.set_checked_no_signal(bool(eng["force_mono"]))
                st_conf = value.get("sidetone", {})
                if isinstance(st_conf, dict):
                    if "volume" in st_conf:
                        self._sidetone_volume.set_value(float(st_conf["volume"]))
            self._update_sidetone_toggle()
            self._populate_presets()

    def update_theme(self, theme_mode: str | None = None) -> None:
        """Refresh icons for the active theme."""
        self._icon_lbl.setPixmap(get_icon("fa5s.sliders-h", theme_mode=theme_mode).pixmap(QSize(14, 14)))
        self._edit_btn.setIcon(get_icon("fa5s.edit", theme_mode=theme_mode))


class DeviceSettingsPanel(QWidget):
    """Container grouping AudioDevicesCard (Left) and ControlsAndPresetsCard (Right) side-by-side."""

    device_changed = pyqtSignal(int)

    def __init__(
        self,
        device_manager: AudioDeviceManager,
        bridge: ConfigBridge,
        parent: QWidget | None = None,
        bus_id: str | None = None,
        watch_bridge: Any | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("DeviceSettingsPanel")
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)

        self._watch_bridge = watch_bridge or getattr(bridge, "watch_bridge", None)
        self._bus_id = bus_id or bridge.get_active_bus()
        self.device_card = AudioDevicesCard(
            device_manager, bridge, self, bus_id=self._bus_id, watch_bridge=self._watch_bridge
        )
        self.device_card.device_changed.connect(self.device_changed)
        self.controls_card = ControlsAndPresetsCard(
            bridge, device_manager, self, bus_id=self._bus_id, watch_bridge=self._watch_bridge
        )

        layout.addWidget(self.device_card, stretch=1)
        layout.addWidget(self.controls_card, stretch=1)

        self.sync_tab_order()

    def get_all_tab_widgets(self) -> list[QWidget]:
        """Return all focusable widgets across both child cards in visual reading order."""
        widgets: list[QWidget] = []
        if hasattr(self, "device_card") and self.device_card is not None:
            widgets.extend(self.device_card.collect_focusables())
        if hasattr(self, "controls_card") and self.controls_card is not None:
            widgets.extend(self.controls_card.collect_focusables())
        return widgets

    def sync_tab_order(self) -> None:
        """Chain Tab order across both device settings cards."""
        from ui.accessibility import DynamicFocusManager
        DynamicFocusManager.sync_tab_order(self.get_all_tab_widgets())

    def set_bus_id(self, bus_id: str) -> None:
        self._bus_id = bus_id
        self.device_card.set_bus_id(bus_id)
        self.controls_card.set_bus_id(bus_id)

    def refresh_devices(self) -> None:
        self.device_card.refresh_devices()
        self.controls_card.refresh_sidetone_devices()

    def selected_input(self) -> int | None:
        return self.device_card.selected_input_device()

    def selected_output(self) -> int | None:
        return self.device_card.selected_output_device()

    def update_theme(self, theme_mode: str | None = None) -> None:
        """Propagate theme update to both child cards."""
        self.device_card.update_theme(theme_mode)
        self.controls_card.update_theme(theme_mode)

# Alias for backwards compatibility
DevicePanel = DeviceSettingsPanel
