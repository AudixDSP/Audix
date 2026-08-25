"""Preferences and settings dialog for the Audix application."""
from __future__ import annotations

from typing import Any
from PyQt6.QtCore import Qt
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
    QVBoxLayout,
    QWidget,
)

from ui.config_bridge import ConfigBridge
from ui.theme import THEME_AUTO, THEME_DARK, THEME_LIGHT


class PreferencesDialog(QDialog):
    """Preferences and application settings configuration dialog."""

    def __init__(self, bridge: ConfigBridge, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._bridge = bridge

        self.setWindowTitle("Preferences — Audix")
        self.setFixedSize(500, 440)
        self.setWindowFlags(self.windowFlags() & ~Qt.WindowType.WindowContextHelpButtonHint)

        self._setup_ui()
        self._load_from_config()

        self._bridge.config_changed.connect(self._on_config_changed)

    def _setup_ui(self) -> None:
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(20, 20, 20, 20)
        main_layout.setSpacing(16)

        # ── 1. Appearance / Theme Group ──────────────────────────────
        theme_group = QGroupBox("Appearance")
        theme_layout = QFormLayout(theme_group)
        theme_layout.setContentsMargins(16, 16, 16, 16)
        theme_layout.setSpacing(12)

        self._theme_combo = QComboBox()
        self._theme_combo.addItem("Auto (Sync with OS)", THEME_AUTO)
        self._theme_combo.addItem("Dark Mode", THEME_DARK)
        self._theme_combo.addItem("Light Mode", THEME_LIGHT)
        self._theme_combo.currentIndexChanged.connect(self._on_theme_changed)

        theme_layout.addRow("Theme:", self._theme_combo)
        main_layout.addWidget(theme_group)

        # ── 2. Behavior Settings Group ───────────────────────────────
        behavior_group = QGroupBox("Window & System Tray Behavior")
        behavior_layout = QVBoxLayout(behavior_group)
        behavior_layout.setContentsMargins(16, 16, 16, 16)
        behavior_layout.setSpacing(10)

        self._close_to_tray_cb = QCheckBox("Minimize to system tray on window close (X)")
        self._close_to_tray_cb.toggled.connect(
            lambda checked: self._bridge.set("ui.close_to_tray", checked)
        )
        behavior_layout.addWidget(self._close_to_tray_cb)

        self._start_minimized_cb = QCheckBox("Start Audix minimized to system tray")
        self._start_minimized_cb.toggled.connect(
            lambda checked: self._bridge.set("ui.start_minimized_to_tray", checked)
        )
        behavior_layout.addWidget(self._start_minimized_cb)

        main_layout.addWidget(behavior_group)

        # ── 3. Global Hotkeys Group ──────────────────────────────────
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
        self._hotkey_edit.editingFinished.connect(self._on_hotkey_edited)
        hk_row.addWidget(self._hotkey_edit)
        hotkey_layout.addLayout(hk_row)

        hk_hint = QLabel("Global hotkeys work across all background applications and games.")
        hk_hint.setStyleSheet("color: #8b949e; font-size: 11px;")
        hk_hint.setWordWrap(True)
        hotkey_layout.addWidget(hk_hint)

        main_layout.addWidget(hotkey_group)

        # ── Bottom Action Buttons ────────────────────────────────────
        main_layout.addStretch()

        btn_row = QHBoxLayout()
        self._reset_btn = QPushButton("Restore UI Defaults")
        self._reset_btn.setObjectName("SettingsButton")
        self._reset_btn.clicked.connect(self._on_restore_defaults)
        btn_row.addWidget(self._reset_btn)

        btn_row.addStretch()

        self._close_btn = QPushButton("Done")
        self._close_btn.setObjectName("SettingsButton")
        self._close_btn.setMinimumWidth(80)
        self._close_btn.clicked.connect(self.accept)
        btn_row.addWidget(self._close_btn)

        main_layout.addLayout(btn_row)

    def _load_from_config(self) -> None:
        """Load current settings into the dialog controls."""
        theme = str(self._bridge.get("ui", "theme", default=THEME_AUTO)).lower()
        idx = self._theme_combo.findData(theme)
        if idx >= 0:
            self._theme_combo.blockSignals(True)
            self._theme_combo.setCurrentIndex(idx)
            self._theme_combo.blockSignals(False)

        close_to_tray = bool(self._bridge.get("ui", "close_to_tray", default=True))
        self._close_to_tray_cb.blockSignals(True)
        self._close_to_tray_cb.setChecked(close_to_tray)
        self._close_to_tray_cb.blockSignals(False)

        start_minimized = bool(self._bridge.get("ui", "start_minimized_to_tray", default=False))
        self._start_minimized_cb.blockSignals(True)
        self._start_minimized_cb.setChecked(start_minimized)
        self._start_minimized_cb.blockSignals(False)

        hotkey = str(self._bridge.get("ui", "mute_hotkey", default="ctrl+shift+m"))
        self._hotkey_edit.blockSignals(True)
        self._hotkey_edit.setText(hotkey)
        self._hotkey_edit.blockSignals(False)

    def _on_theme_changed(self) -> None:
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
        if path == "" or path.startswith("ui."):
            self._load_from_config()
