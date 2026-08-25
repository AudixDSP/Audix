"""Audio device selection panel with input / output dropdowns and persistent device selection."""
from __future__ import annotations

from typing import Any
from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from core.device_mgr import AudioDeviceManager
from ui.config_bridge import ConfigBridge


class DevicePanel(QWidget):
    """Input and output device combo-boxes with persistent device name recall
    and an engine start / restart button.

    Emits ``devices_selected(int, int)`` when the user clicks the button.
    """

    devices_selected = pyqtSignal(int, int)  # (input_index, output_index)

    def __init__(
        self,
        device_manager: AudioDeviceManager,
        bridge: ConfigBridge,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._dm = device_manager
        self._bridge = bridge
        self._inputs: dict[int, str] = {}
        self._outputs: dict[int, str] = {}
        self._is_populating = False

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)

        # ── input device ──────────────────────────────────────────────
        in_col = QVBoxLayout()
        in_col.setSpacing(2)
        in_lbl = QLabel("Input Device")
        in_lbl.setObjectName("DeviceLabel")
        in_col.addWidget(in_lbl)
        self._in_combo = QComboBox()
        self._in_combo.setMinimumWidth(220)
        self._in_combo.setMinimumHeight(32)
        self._in_combo.currentIndexChanged.connect(self._on_input_device_changed)
        in_col.addWidget(self._in_combo)
        layout.addLayout(in_col)

        # ── output device ─────────────────────────────────────────────
        out_col = QVBoxLayout()
        out_col.setSpacing(2)
        out_lbl = QLabel("Output Device")
        out_lbl.setObjectName("DeviceLabel")
        out_col.addWidget(out_lbl)
        self._out_combo = QComboBox()
        self._out_combo.setMinimumWidth(220)
        self._out_combo.setMinimumHeight(32)
        self._out_combo.currentIndexChanged.connect(self._on_output_device_changed)
        out_col.addWidget(self._out_combo)
        layout.addLayout(out_col)

        # ── start button ──────────────────────────────────────────────
        self._btn = QPushButton("\u25b6  Start Engine")
        self._btn.setObjectName("StartButton")
        self._btn.setMinimumHeight(44)
        self._btn.setMinimumWidth(150)
        self._btn.clicked.connect(self._on_click)
        layout.addWidget(self._btn)

        layout.addStretch()

        self._populate()
        self._bridge.config_changed.connect(self._on_config_changed)

    # -- device enumeration & persistent selection matching -----------------

    def _populate(self) -> None:
        self._is_populating = True
        host_idx = self._dm.default_host_api_index()
        self._inputs, self._outputs = self._dm.get_clean_device_list(host_idx)

        # 1. Populate Input Combo
        self._in_combo.blockSignals(True)
        self._in_combo.clear()
        for idx, name in self._inputs.items():
            self._in_combo.addItem(name, idx)

        # Match saved input device name or fallback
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

        # 2. Populate Output Combo
        self._out_combo.blockSignals(True)
        self._out_combo.clear()
        for idx, name in self._outputs.items():
            self._out_combo.addItem(name, idx)

        # Match saved output device name or fallback to default output device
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
        """Re-enumerate devices from the host API (e.g. after host API configuration change)."""
        self._populate()

    # -- persistent selection callbacks ------------------------------------

    def _on_input_device_changed(self) -> None:
        if self._is_populating:
            return
        selected_name = self._in_combo.currentText()
        if selected_name:
            self._bridge.set("device.saved_input_name", selected_name)

    def _on_output_device_changed(self) -> None:
        if self._is_populating:
            return
        selected_name = self._out_combo.currentText()
        if selected_name:
            self._bridge.set("device.saved_output_name", selected_name)

    def _on_config_changed(self, path: str, value: Any) -> None:
        if path == "device.host_api_name":
            self.refresh_devices()

    # -- interaction --------------------------------------------------------

    def _on_click(self) -> None:
        in_idx = self._in_combo.currentData()
        out_idx = self._out_combo.currentData()
        if in_idx is not None and out_idx is not None:
            # Save the selections immediately
            in_name = self._in_combo.currentText()
            out_name = self._out_combo.currentText()
            if in_name:
                self._bridge.set("device.saved_input_name", in_name)
            if out_name:
                self._bridge.set("device.saved_output_name", out_name)
            self.devices_selected.emit(in_idx, out_idx)

    def set_engine_running(self, running: bool) -> None:
        """Update the button label to reflect engine state."""
        if running:
            self._btn.setText("\u27f3  Restart Engine")
            self._btn.setObjectName("RestartButton")
        else:
            self._btn.setText("\u25b6  Start Engine")
            self._btn.setObjectName("StartButton")
        # Force QSS re-evaluation after objectName change.
        self._btn.style().unpolish(self._btn)
        self._btn.style().polish(self._btn)

    def selected_input(self) -> int | None:
        return self._in_combo.currentData()

    def selected_output(self) -> int | None:
        return self._out_combo.currentData()
