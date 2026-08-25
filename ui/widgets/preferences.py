"""Preferences and audio engine settings panel for the Audix application."""
from __future__ import annotations

from typing import Any
import qtawesome as qta
from PyQt6.QtCore import QSize, Qt
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from core.device_mgr import AudioDeviceManager
from ui.config_bridge import ConfigBridge
from ui.theme import THEME_AUTO, THEME_DARK, THEME_LIGHT


class PreferencesPanel(QWidget):
    """Embeddable preferences widget for the main window navigation stack."""

    def __init__(
        self,
        bridge: ConfigBridge,
        device_manager: AudioDeviceManager | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._bridge = bridge
        self._dm = device_manager
        self._is_loading = False

        self.setAccessibleName("Preferences and Settings Panel")
        self._setup_ui()
        self._load_from_config()

        self._bridge.config_changed.connect(self._on_config_changed)

    def _setup_ui(self) -> None:
        outer_layout = QVBoxLayout(self)
        outer_layout.setContentsMargins(0, 0, 0, 0)

        # Scrollable container
        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setObjectName("RackContainer")

        container = QWidget()
        container.setObjectName("RackContainer")
        main_layout = QVBoxLayout(container)
        main_layout.setContentsMargins(24, 20, 24, 20)
        main_layout.setSpacing(18)

        # Page Header
        header_lbl = QLabel("Settings & Preferences")
        header_lbl.setStyleSheet("font-size: 20px; font-weight: 800; color: #e6edf3;")
        main_layout.addWidget(header_lbl)

        # ── 1. Audio Engine & Drivers Group ───────────────────────────
        engine_group = QGroupBox("Audio Engine & Drivers")
        engine_layout = QVBoxLayout(engine_group)
        engine_layout.setContentsMargins(16, 16, 16, 16)
        engine_layout.setSpacing(12)

        api_row = QHBoxLayout()
        api_label = QLabel("Host Audio API:")
        api_label.setFixedWidth(130)
        api_row.addWidget(api_label)

        self._host_api_combo = QComboBox()
        self._host_api_combo.setMinimumHeight(30)
        self._host_api_combo.setAccessibleName("Host Audio API")
        self._host_api_combo.setToolTip("Select audio driver host API (WASAPI, MME, DirectSound)")
        self._populate_host_apis()
        self._host_api_combo.currentIndexChanged.connect(self._on_host_api_changed)
        api_row.addWidget(self._host_api_combo, stretch=1)
        engine_layout.addLayout(api_row)

        hint_row = QHBoxLayout()
        hint_row.setSpacing(6)
        hint_icon = QLabel()
        hint_icon.setPixmap(qta.icon("fa5s.info-circle", color="#8b949e").pixmap(QSize(13, 13)))
        hint_row.addWidget(hint_icon)
        api_hint = QLabel("Changing the Host API reloads available audio endpoints and requires restarting the engine.")
        api_hint.setStyleSheet("color: #8b949e; font-size: 11px;")
        api_hint.setWordWrap(True)
        hint_row.addWidget(api_hint, stretch=1)
        engine_layout.addLayout(hint_row)

        # Canonical Engine Specs Info Box
        info_frame = QFrame()
        info_frame.setStyleSheet("background-color: rgba(233, 69, 96, 0.08); border: 1px solid rgba(233, 69, 96, 0.25); border-radius: 6px; padding: 8px;")
        info_layout = QHBoxLayout(info_frame)
        info_layout.setContentsMargins(8, 8, 8, 8)
        info_layout.setSpacing(8)

        bolt_icon = QLabel()
        bolt_icon.setPixmap(qta.icon("fa5s.bolt", color="#e94560").pixmap(QSize(14, 14)))
        info_layout.addWidget(bolt_icon)

        info_text = QLabel("<b>Canonical Real-Time DSP Engine:</b> 48.0 kHz / 32-bit Float / 10 ms (480-sample) fixed frames.")
        info_text.setStyleSheet("color: #e6edf3; font-size: 12px;")
        info_layout.addWidget(info_text, stretch=1)
        engine_layout.addWidget(info_frame)

        main_layout.addWidget(engine_group)

        # ── 2. Appearance / Theme Group ──────────────────────────────
        theme_group = QGroupBox("Appearance & Theming")
        theme_layout = QFormLayout(theme_group)
        theme_layout.setContentsMargins(16, 16, 16, 16)
        theme_layout.setSpacing(12)

        self._theme_combo = QComboBox()
        self._theme_combo.setAccessibleName("Application Color Theme")
        self._theme_combo.setToolTip("Select UI color appearance theme")
        self._theme_combo.addItem("Auto (Sync with OS)", THEME_AUTO)
        self._theme_combo.addItem("Dark Mode", THEME_DARK)
        self._theme_combo.addItem("Light Mode", THEME_LIGHT)
        self._theme_combo.currentIndexChanged.connect(self._on_theme_changed)

        theme_layout.addRow("Theme Mode:", self._theme_combo)
        main_layout.addWidget(theme_group)

        # ── 3. Behavior Settings Group ───────────────────────────────
        behavior_group = QGroupBox("Window & System Tray Behavior")
        behavior_layout = QVBoxLayout(behavior_group)
        behavior_layout.setContentsMargins(16, 16, 16, 16)
        behavior_layout.setSpacing(10)

        self._close_to_tray_cb = QCheckBox("Minimize to system tray on window close (X)")
        self._close_to_tray_cb.setAccessibleName("Close to System Tray Option")
        self._close_to_tray_cb.toggled.connect(
            lambda checked: self._bridge.set("ui.close_to_tray", checked)
        )
        behavior_layout.addWidget(self._close_to_tray_cb)

        self._start_minimized_cb = QCheckBox("Start Audix minimized to system tray")
        self._start_minimized_cb.setAccessibleName("Start Minimized Option")
        self._start_minimized_cb.toggled.connect(
            lambda checked: self._bridge.set("ui.start_minimized_to_tray", checked)
        )
        behavior_layout.addWidget(self._start_minimized_cb)

        main_layout.addWidget(behavior_group)

        # ── 4. Global Hotkeys Group ──────────────────────────────────
        hotkey_group = QGroupBox("Global Hotkeys")
        hotkey_layout = QVBoxLayout(hotkey_group)
        hotkey_layout.setContentsMargins(16, 16, 16, 16)
        hotkey_layout.setSpacing(8)

        hk_row = QHBoxLayout()
        hk_label = QLabel("Toggle Mic Mute:")
        hk_label.setFixedWidth(130)
        hk_row.addWidget(hk_label)

        self._hotkey_edit = QLineEdit()
        self._hotkey_edit.setPlaceholderText("e.g. ctrl+shift+m")
        self._hotkey_edit.setAccessibleName("Microphone Mute Global Hotkey")
        self._hotkey_edit.setToolTip("Set global keyboard shortcut to mute/unmute microphone")
        self._hotkey_edit.editingFinished.connect(self._on_hotkey_edited)
        hk_row.addWidget(self._hotkey_edit)
        hotkey_layout.addLayout(hk_row)

        hk_hint = QLabel("Global hotkeys work across all background applications and games.")
        hk_hint.setStyleSheet("color: #8b949e; font-size: 11px;")
        hk_hint.setWordWrap(True)
        hotkey_layout.addWidget(hk_hint)

        main_layout.addWidget(hotkey_group)

        # ── 5. Action Buttons ────────────────────────────────────────
        btn_row = QHBoxLayout()
        self._reset_btn = QPushButton(" Restore UI Defaults")
        self._reset_btn.setObjectName("SettingsButton")
        self._reset_btn.setIcon(qta.icon("fa5s.undo-alt", color="#e6edf3"))
        self._reset_btn.setIconSize(QSize(13, 13))
        self._reset_btn.setAccessibleName("Restore UI Default Settings")
        self._reset_btn.setToolTip("Reset user interface configurations back to factory defaults")
        self._reset_btn.clicked.connect(self._on_restore_defaults)
        btn_row.addWidget(self._reset_btn)

        btn_row.addStretch()
        main_layout.addLayout(btn_row)

        main_layout.addStretch()
        scroll.setWidget(container)
        outer_layout.addWidget(scroll)

    def _populate_host_apis(self) -> None:
        self._host_api_combo.clear()
        if self._dm is not None:
            host_apis = self._dm.list_host_apis()
            for api in host_apis:
                self._host_api_combo.addItem(api["name"], api["name"])
        else:
            self._host_api_combo.addItems(["WASAPI", "MME", "Windows DirectSound"])

    def _load_from_config(self) -> None:
        """Load current settings into the dialog controls."""
        self._is_loading = True

        # Host API
        current_api = str(self._bridge.get("device", "host_api_name", default="WASAPI"))
        for i in range(self._host_api_combo.count()):
            if current_api.lower() in self._host_api_combo.itemText(i).lower():
                self._host_api_combo.setCurrentIndex(i)
                break

        # Theme
        theme = str(self._bridge.get("ui", "theme", default=THEME_AUTO)).lower()
        idx = self._theme_combo.findData(theme)
        if idx >= 0:
            self._theme_combo.setCurrentIndex(idx)

        # Behavior
        close_to_tray = bool(self._bridge.get("ui", "close_to_tray", default=True))
        self._close_to_tray_cb.setChecked(close_to_tray)

        start_minimized = bool(self._bridge.get("ui", "start_minimized_to_tray", default=False))
        self._start_minimized_cb.setChecked(start_minimized)

        # Hotkeys
        hotkey = str(self._bridge.get("ui", "mute_hotkey", default="ctrl+shift+m"))
        self._hotkey_edit.setText(hotkey)

        self._is_loading = False

    def _on_host_api_changed(self) -> None:
        if self._is_loading:
            return
        selected_api = self._host_api_combo.currentText()
        if selected_api:
            self._bridge.set("device.host_api_name", selected_api)

    def _on_theme_changed(self) -> None:
        if self._is_loading:
            return
        selected_theme = self._theme_combo.currentData()
        self._bridge.set("ui.theme", selected_theme)

    def _on_hotkey_edited(self) -> None:
        text = self._hotkey_edit.text().strip().lower()
        if text:
            self._bridge.set("ui.mute_hotkey", text)

    def _on_restore_defaults(self) -> None:
        self._bridge.set("ui.theme", THEME_AUTO)
        self._bridge.set("ui.close_to_tray", True)
        self._bridge.set("ui.start_minimized_to_tray", False)
        self._bridge.set("ui.mute_hotkey", "ctrl+shift+m")
        self._load_from_config()

    def _on_config_changed(self, path: str, value: Any) -> None:
        if path == "" or path.startswith("ui.") or path.startswith("device."):
            self._load_from_config()


class PreferencesDialog(QDialog):
    """Preferences dialog wrapper for tray menu integration."""

    def __init__(
        self,
        bridge: ConfigBridge,
        device_manager: AudioDeviceManager | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Preferences — Audix")
        self.resize(540, 520)
        self.setWindowFlags(self.windowFlags() & ~Qt.WindowType.WindowContextHelpButtonHint)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 16)

        self._panel = PreferencesPanel(bridge, device_manager, self)
        layout.addWidget(self._panel)

        close_btn = QPushButton("Done")
        close_btn.setObjectName("SettingsButton")
        close_btn.setFixedWidth(90)
        close_btn.clicked.connect(self.accept)
        layout.addWidget(close_btn, alignment=Qt.AlignmentFlag.AlignRight)
