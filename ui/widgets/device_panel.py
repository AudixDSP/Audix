"""Audio device selection panel with input / output dropdowns."""
from __future__ import annotations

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
    """Input and output device combo-boxes with an engine start / restart
    button.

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

    # -- device enumeration -------------------------------------------------

    def _populate(self) -> None:
        host_idx = self._dm.default_host_api_index()
        self._inputs, self._outputs = self._dm.get_clean_device_list(host_idx)

        self._in_combo.clear()
        for idx, name in self._inputs.items():
            self._in_combo.addItem(name, idx)

        self._out_combo.clear()
        for idx, name in self._outputs.items():
            self._out_combo.addItem(name, idx)

    # -- interaction --------------------------------------------------------

    def _on_click(self) -> None:
        in_idx = self._in_combo.currentData()
        out_idx = self._out_combo.currentData()
        if in_idx is not None and out_idx is not None:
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
