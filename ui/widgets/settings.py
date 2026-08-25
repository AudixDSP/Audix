"""Categorized Settings panel and dialog for the Audix application.

Organizes audio engine, appearance, system behavior, and global shortcuts into
distinct tabs with QtAwesome vector icons and live configuration bindings.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import qtawesome as qta
from PyQt6.QtCore import QSize, Qt, QUrl
from PyQt6.QtGui import QDesktopServices
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from core.device_mgr import AudioDeviceManager
from ui.config_bridge import ConfigBridge
from ui.theme import THEME_AUTO, THEME_DARK, THEME_LIGHT, apply_theme


class SettingsPanel(QWidget):
    """Modern categorized Settings widget with tabbed navigation and dynamic bindings."""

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

        self.setObjectName("SettingsPanel")
        self.setAccessibleName("Application Settings Panel")

        self._setup_ui()
        self._load_from_config()
        self._bridge.config_changed.connect(self._on_config_changed)

    def _setup_ui(self) -> None:
        outer_layout = QVBoxLayout(self)
        outer_layout.setContentsMargins(0, 0, 0, 0)
        outer_layout.setSpacing(0)

        # Scrollable container
        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setObjectName("RackContainer")

        container = QWidget()
        container.setObjectName("RackContainer")
        main_layout = QVBoxLayout(container)
        main_layout.setContentsMargins(24, 20, 24, 20)
        main_layout.setSpacing(16)

        # ── Page Header ───────────────────────────────────────────────
        header_row = QHBoxLayout()
        header_row.setSpacing(10)

        icon_lbl = QLabel()
        icon_lbl.setPixmap(qta.icon("fa5s.cog", color="#e6edf3").pixmap(QSize(22, 22)))
        header_row.addWidget(icon_lbl)

        header_lbl = QLabel("Settings")
        header_lbl.setStyleSheet("font-size: 20px; font-weight: 800; color: #e6edf3;")
        header_row.addWidget(header_lbl)
        header_row.addStretch()

        main_layout.addLayout(header_row)

        # ── Categorized Tab Widget ────────────────────────────────────
        self._tabs = QTabWidget()
        self._tabs.setObjectName("SettingsTabs")
        self._tabs.setIconSize(QSize(16, 16))
        self._tabs.setAccessibleName("Settings Categories")

        # 1. Audio Engine Tab
        self._tabs.addTab(
            self._create_audio_tab(),
            qta.icon("fa5s.sliders-h", color="#e6edf3"),
            "Audio Engine",
        )

        # 2. Appearance Tab
        self._tabs.addTab(
            self._create_appearance_tab(),
            qta.icon("fa5s.palette", color="#e6edf3"),
            "Appearance",
        )

        # 3. System Behavior Tab
        self._tabs.addTab(
            self._create_behavior_tab(),
            qta.icon("fa5s.desktop", color="#e6edf3"),
            "System Behavior",
        )

        # 4. Global Shortcuts Tab
        self._tabs.addTab(
            self._create_shortcuts_tab(),
            qta.icon("fa5s.keyboard", color="#e6edf3"),
            "Shortcuts",
        )

        main_layout.addWidget(self._tabs)

        # ── Bottom Action Toolbar ─────────────────────────────────────
        btn_row = QHBoxLayout()
        btn_row.setContentsMargins(0, 6, 0, 0)
        self._reset_btn = QPushButton(" Restore All Settings to Defaults")
        self._reset_btn.setObjectName("SettingsButton")
        self._reset_btn.setIcon(qta.icon("fa5s.undo-alt", color="#e6edf3"))
        self._reset_btn.setIconSize(QSize(13, 13))
        self._reset_btn.setAccessibleName("Restore Default Settings")
        self._reset_btn.setToolTip("Reset all application settings back to factory defaults")
        self._reset_btn.clicked.connect(self._on_restore_defaults)
        btn_row.addWidget(self._reset_btn)

        btn_row.addStretch()
        main_layout.addLayout(btn_row)

        main_layout.addStretch()
        scroll.setWidget(container)
        outer_layout.addWidget(scroll)

    # ── Tab 1: Audio Engine & DSP ─────────────────────────────────────

    def _create_audio_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(14)

        # Hardware & Driver Group
        driver_group = QGroupBox("Driver & Endpoint Configuration")
        driver_lay = QFormLayout(driver_group)
        driver_lay.setContentsMargins(14, 14, 14, 14)
        driver_lay.setSpacing(10)

        self._host_api_combo = QComboBox()
        self._host_api_combo.setMinimumHeight(30)
        self._host_api_combo.setAccessibleName("Host Audio API")
        self._host_api_combo.setToolTip("Select audio driver host API (WASAPI, MME, DirectSound)")
        self._populate_host_apis()
        self._host_api_combo.currentIndexChanged.connect(self._on_host_api_changed)
        driver_lay.addRow("Host Audio API:", self._host_api_combo)

        self._failover_poll_spin = QSpinBox()
        self._failover_poll_spin.setRange(200, 5000)
        self._failover_poll_spin.setSingleStep(100)
        self._failover_poll_spin.setSuffix(" ms")
        self._failover_poll_spin.setMinimumHeight(30)
        self._failover_poll_spin.setAccessibleName("Failover Poll Interval")
        self._failover_poll_spin.setToolTip("Polling frequency to detect disconnected audio endpoints and recover")
        self._failover_poll_spin.valueChanged.connect(
            lambda v: self._bridge.set("device.failover_poll_ms", int(v))
        )
        driver_lay.addRow("Failover Poll Interval:", self._failover_poll_spin)

        layout.addWidget(driver_group)

        # DSP Buffer & Latency Tuning Group
        buffer_group = QGroupBox("DSP Buffer & Latency Tuning")
        buffer_lay = QFormLayout(buffer_group)
        buffer_lay.setContentsMargins(14, 14, 14, 14)
        buffer_lay.setSpacing(10)

        self._queue_capacity_combo = QComboBox()
        self._queue_capacity_combo.setMinimumHeight(30)
        self._queue_capacity_combo.setAccessibleName("Queue Buffer Capacity")
        self._queue_capacity_combo.setToolTip("Queue frame capacity between capture and playback worker threads")
        for cap in (16, 32, 64, 128, 256):
            self._queue_capacity_combo.addItem(f"{cap} frames ({cap * 10} ms)", cap)
        self._queue_capacity_combo.currentIndexChanged.connect(self._on_queue_capacity_changed)
        buffer_lay.addRow("Queue Buffer Depth:", self._queue_capacity_combo)

        self._resampler_combo = QComboBox()
        self._resampler_combo.setMinimumHeight(30)
        self._resampler_combo.setAccessibleName("Resampling Quality Mode")
        self._resampler_combo.setToolTip("libsamplerate converter algorithm for non-48kHz input sources")
        self._resampler_combo.addItem("Sinc Fastest (Balanced, recommended)", "sinc_fastest")
        self._resampler_combo.addItem("Sinc Medium (High quality)", "sinc_medium")
        self._resampler_combo.addItem("Sinc Best (Mastering quality, higher CPU)", "sinc_best")
        self._resampler_combo.addItem("Linear Interpolation (Ultra-low CPU)", "linear")
        self._resampler_combo.addItem("Zero Order Hold (Minimal)", "zero_order_hold")
        self._resampler_combo.currentIndexChanged.connect(self._on_resampler_changed)
        buffer_lay.addRow("Resampling Algorithm:", self._resampler_combo)

        self._stream_latency_combo = QComboBox()
        self._stream_latency_combo.setMinimumHeight(30)
        self._stream_latency_combo.setAccessibleName("Stream Latency Mode")
        self._stream_latency_combo.setToolTip("PortAudio hardware stream latency buffer mode")
        self._stream_latency_combo.addItem("Low Latency (Interactive, default)", "low")
        self._stream_latency_combo.addItem("High Latency (Safe / High Buffer)", "high")
        self._stream_latency_combo.currentIndexChanged.connect(self._on_stream_latency_changed)
        buffer_lay.addRow("Hardware Latency Target:", self._stream_latency_combo)

        self._worker_timeout_spin = QSpinBox()
        self._worker_timeout_spin.setRange(10, 500)
        self._worker_timeout_spin.setSingleStep(10)
        self._worker_timeout_spin.setSuffix(" ms")
        self._worker_timeout_spin.setMinimumHeight(30)
        self._worker_timeout_spin.setAccessibleName("Worker Poll Timeout")
        self._worker_timeout_spin.setToolTip("Maximum idle timeout for background audio worker threads")
        self._worker_timeout_spin.valueChanged.connect(
            lambda v: self._bridge.set("audio.worker_poll_timeout_ms", int(v))
        )
        buffer_lay.addRow("Worker Poll Timeout:", self._worker_timeout_spin)

        layout.addWidget(buffer_group)

        # Engine Architecture Info Box
        info_frame = QFrame()
        info_frame.setStyleSheet(
            "background-color: rgba(233, 69, 96, 0.08); border: 1px solid rgba(233, 69, 96, 0.25); border-radius: 6px; padding: 8px;"
        )
        info_layout = QHBoxLayout(info_frame)
        info_layout.setContentsMargins(10, 8, 10, 8)
        info_layout.setSpacing(8)

        bolt_icon = QLabel()
        bolt_icon.setPixmap(qta.icon("fa5s.bolt", color="#e94560").pixmap(QSize(14, 14)))
        info_layout.addWidget(bolt_icon)

        info_text = QLabel("<b>Canonical DSP Pipeline:</b> 48.0 kHz / 32-bit Float / 10 ms (480-sample) fixed frames with lock-free ringbuffers.")
        info_text.setStyleSheet("color: #e6edf3; font-size: 12px;")
        info_layout.addWidget(info_text, stretch=1)
        layout.addWidget(info_frame)

        layout.addStretch()
        return tab

    # ── Tab 2: Appearance ─────────────────────────────────────────────

    def _create_appearance_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(14)

        theme_group = QGroupBox("Theme & Color Scheme")
        theme_lay = QFormLayout(theme_group)
        theme_lay.setContentsMargins(14, 14, 14, 14)
        theme_lay.setSpacing(10)

        self._theme_combo = QComboBox()
        self._theme_combo.setMinimumHeight(30)
        self._theme_combo.setAccessibleName("Theme Mode")
        self._theme_combo.setToolTip("Select application UI appearance theme")
        self._theme_combo.addItem("Auto (Sync with OS)", THEME_AUTO)
        self._theme_combo.addItem("Dark Mode (Default)", THEME_DARK)
        self._theme_combo.addItem("Light Mode", THEME_LIGHT)
        self._theme_combo.currentIndexChanged.connect(self._on_theme_changed)
        theme_lay.addRow("Theme Mode:", self._theme_combo)

        layout.addWidget(theme_group)

        # Aesthetic Preview Note
        note_frame = QFrame()
        note_frame.setStyleSheet(
            "background-color: rgba(255, 255, 255, 0.02); border: 1px solid rgba(255, 255, 255, 0.06); border-radius: 6px; padding: 10px;"
        )
        note_lay = QHBoxLayout(note_frame)
        note_lay.setContentsMargins(8, 6, 8, 6)
        note_lay.setSpacing(8)

        pal_icon = QLabel()
        pal_icon.setPixmap(qta.icon("fa5s.palette", color="#8b949e").pixmap(QSize(14, 14)))
        note_lay.addWidget(pal_icon)

        note_text = QLabel("Audix uses Windows 11 Fluent dark aesthetics with customizable accent colors and crisp typography.")
        note_text.setStyleSheet("color: #8b949e; font-size: 11px;")
        note_text.setWordWrap(True)
        note_lay.addWidget(note_text, stretch=1)
        layout.addWidget(note_frame)

        layout.addStretch()
        return tab

    # ── Tab 3: System Behavior ────────────────────────────────────────

    def _create_behavior_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(14)

        # Window & Tray Behavior Group
        tray_group = QGroupBox("Window & Tray Management")
        tray_lay = QVBoxLayout(tray_group)
        tray_lay.setContentsMargins(14, 14, 14, 14)
        tray_lay.setSpacing(10)

        self._close_to_tray_cb = QCheckBox("Minimize to system tray when closing the window (X)")
        self._close_to_tray_cb.setAccessibleName("Close to System Tray")
        self._close_to_tray_cb.toggled.connect(
            lambda checked: self._bridge.set("ui.close_to_tray", checked)
        )
        tray_lay.addWidget(self._close_to_tray_cb)

        self._start_minimized_cb = QCheckBox("Start Audix minimized to system tray on launch")
        self._start_minimized_cb.setAccessibleName("Start Minimized")
        self._start_minimized_cb.toggled.connect(
            lambda checked: self._bridge.set("ui.start_minimized_to_tray", checked)
        )
        tray_lay.addWidget(self._start_minimized_cb)

        layout.addWidget(tray_group)

        # Persistence & Storage Group
        storage_group = QGroupBox("Persistence & Storage Locations")
        storage_lay = QFormLayout(storage_group)
        storage_lay.setContentsMargins(14, 14, 14, 14)
        storage_lay.setSpacing(10)

        self._shutdown_timeout_spin = QSpinBox()
        self._shutdown_timeout_spin.setRange(500, 5000)
        self._shutdown_timeout_spin.setSingleStep(250)
        self._shutdown_timeout_spin.setSuffix(" ms")
        self._shutdown_timeout_spin.setMinimumHeight(30)
        self._shutdown_timeout_spin.setAccessibleName("Shutdown Timeout")
        self._shutdown_timeout_spin.setToolTip("Maximum timeout allowed to flush pending disk writes on shutdown")
        self._shutdown_timeout_spin.valueChanged.connect(
            lambda v: self._bridge.set("persistence.shutdown_timeout_ms", int(v))
        )
        storage_lay.addRow("Shutdown Flush Timeout:", self._shutdown_timeout_spin)

        # Quick Explorer Shortcuts
        btn_box = QHBoxLayout()
        btn_box.setSpacing(8)

        open_config_btn = QPushButton(" Open Config Folder")
        open_config_btn.setObjectName("SettingsButton")
        open_config_btn.setIcon(qta.icon("fa5s.folder-open", color="#e6edf3"))
        open_config_btn.setAccessibleName("Open Configuration Directory")
        open_config_btn.clicked.connect(self._on_open_config_dir)
        btn_box.addWidget(open_config_btn)

        open_presets_btn = QPushButton(" Open Presets Folder")
        open_presets_btn.setObjectName("SettingsButton")
        open_presets_btn.setIcon(qta.icon("fa5s.sliders-h", color="#e6edf3"))
        open_presets_btn.setAccessibleName("Open Presets Directory")
        open_presets_btn.clicked.connect(self._on_open_presets_dir)
        btn_box.addWidget(open_presets_btn)

        storage_lay.addRow("Storage Folders:", btn_box)
        layout.addWidget(storage_group)

        layout.addStretch()
        return tab

    # ── Tab 4: Global Shortcuts ───────────────────────────────────────

    def _create_shortcuts_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(14)

        hk_group = QGroupBox("Global Keyboard Shortcuts")
        hk_lay = QFormLayout(hk_group)
        hk_lay.setContentsMargins(14, 14, 14, 14)
        hk_lay.setSpacing(10)

        self._hotkey_edit = QLineEdit()
        self._hotkey_edit.setMinimumHeight(30)
        self._hotkey_edit.setPlaceholderText("e.g. ctrl+shift+m")
        self._hotkey_edit.setAccessibleName("Microphone Mute Hotkey")
        self._hotkey_edit.setToolTip("Global keyboard hotkey to mute/unmute microphone input")
        self._hotkey_edit.editingFinished.connect(self._on_hotkey_edited)
        hk_lay.addRow("Toggle Mic Mute:", self._hotkey_edit)

        layout.addWidget(hk_group)

        hint_frame = QFrame()
        hint_frame.setStyleSheet(
            "background-color: rgba(255, 255, 255, 0.02); border: 1px solid rgba(255, 255, 255, 0.06); border-radius: 6px; padding: 10px;"
        )
        hint_lay = QHBoxLayout(hint_frame)
        hint_lay.setContentsMargins(8, 6, 8, 6)
        hint_lay.setSpacing(8)

        info_ic = QLabel()
        info_ic.setPixmap(qta.icon("fa5s.info-circle", color="#8b949e").pixmap(QSize(14, 14)))
        hint_lay.addWidget(info_ic)

        hint_text = QLabel("Global hotkeys are registered system-wide and function across fullscreen games, Discord, and streaming apps.")
        hint_text.setStyleSheet("color: #8b949e; font-size: 11px;")
        hint_text.setWordWrap(True)
        hint_lay.addWidget(hint_text, stretch=1)
        layout.addWidget(hint_frame)

        layout.addStretch()
        return tab

    # ── Population & Data Binding ─────────────────────────────────────

    def _populate_host_apis(self) -> None:
        self._host_api_combo.clear()
        if self._dm is not None:
            host_apis = self._dm.list_host_apis()
            for api in host_apis:
                self._host_api_combo.addItem(api["name"], api["name"])
        else:
            self._host_api_combo.addItems(["WASAPI", "MME", "Windows DirectSound"])

    def _load_from_config(self) -> None:
        """Load current settings into the dialog controls without triggering write signals."""
        self._is_loading = True

        # Host API
        current_api = str(self._bridge.get("device", "host_api_name", default="WASAPI"))
        for i in range(self._host_api_combo.count()):
            if current_api.lower() in self._host_api_combo.itemText(i).lower():
                self._host_api_combo.setCurrentIndex(i)
                break

        # Device failover poll
        self._failover_poll_spin.setValue(int(self._bridge.get("device", "failover_poll_ms", default=1000)))

        # Queue capacity
        queue_cap = int(self._bridge.get("audio", "queue_capacity", default=64))
        idx = self._queue_capacity_combo.findData(queue_cap)
        if idx >= 0:
            self._queue_capacity_combo.setCurrentIndex(idx)

        # Resampler converter
        resampler = str(self._bridge.get("audio", "resampler_converter", default="sinc_fastest"))
        idx = self._resampler_combo.findData(resampler)
        if idx >= 0:
            self._resampler_combo.setCurrentIndex(idx)

        # Stream latency
        latency = str(self._bridge.get("audio", "stream_latency", default="low"))
        idx = self._stream_latency_combo.findData(latency)
        if idx >= 0:
            self._stream_latency_combo.setCurrentIndex(idx)

        # Worker timeout
        self._worker_timeout_spin.setValue(int(self._bridge.get("audio", "worker_poll_timeout_ms", default=100)))

        # Theme
        theme = str(self._bridge.get("ui", "theme", default=THEME_AUTO)).lower()
        idx = self._theme_combo.findData(theme)
        if idx >= 0:
            self._theme_combo.setCurrentIndex(idx)

        # Behavior
        self._close_to_tray_cb.setChecked(bool(self._bridge.get("ui", "close_to_tray", default=True)))
        self._start_minimized_cb.setChecked(bool(self._bridge.get("ui", "start_minimized_to_tray", default=False)))
        self._shutdown_timeout_spin.setValue(int(self._bridge.get("persistence", "shutdown_timeout_ms", default=2000)))

        # Hotkeys
        self._hotkey_edit.setText(str(self._bridge.get("ui", "mute_hotkey", default="ctrl+shift+m")))

        self._is_loading = False

    # ── Signal Handlers ───────────────────────────────────────────────

    def _on_host_api_changed(self) -> None:
        if self._is_loading:
            return
        selected_api = self._host_api_combo.currentText()
        if selected_api:
            self._bridge.set("device.host_api_name", selected_api)

    def _on_queue_capacity_changed(self) -> None:
        if self._is_loading:
            return
        cap = self._queue_capacity_combo.currentData()
        if cap is not None:
            self._bridge.set("audio.queue_capacity", int(cap))

    def _on_resampler_changed(self) -> None:
        if self._is_loading:
            return
        res = self._resampler_combo.currentData()
        if res:
            self._bridge.set("audio.resampler_converter", str(res))

    def _on_stream_latency_changed(self) -> None:
        if self._is_loading:
            return
        lat = self._stream_latency_combo.currentData()
        if lat:
            self._bridge.set("audio.stream_latency", str(lat))

    def _on_theme_changed(self) -> None:
        if self._is_loading:
            return
        mode = self._theme_combo.currentData()
        if mode:
            self._bridge.set("ui.theme", str(mode))
            top_level = self.window()
            if top_level is not None:
                apply_theme(top_level, str(mode))

    def _on_hotkey_edited(self) -> None:
        if self._is_loading:
            return
        text = self._hotkey_edit.text().strip().lower()
        if text:
            self._bridge.set("ui.mute_hotkey", text)

    def _on_restore_defaults(self) -> None:
        reply = QMessageBox.question(
            self,
            "Restore Defaults",
            "Are you sure you want to restore all application settings back to factory defaults?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply == QMessageBox.StandardButton.Yes:
            self._bridge._config.factory_reset()
            self._load_from_config()

    def _on_open_config_dir(self) -> None:
        cfg_path = self._bridge._config.path.parent
        cfg_path.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(cfg_path)))

    def _on_open_presets_dir(self) -> None:
        presets_path = self._bridge._config.path.parent / "presets"
        presets_path.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(presets_path)))

    def _on_config_changed(self, path: str, value: Any) -> None:
        if path == "":
            self._load_from_config()
            return
        if path == "ui.theme":
            mode = str(value).lower()
            idx = self._theme_combo.findData(mode)
            if idx >= 0 and self._theme_combo.currentIndex() != idx:
                self._is_loading = True
                self._theme_combo.setCurrentIndex(idx)
                self._is_loading = False


class SettingsDialog(QDialog):
    """Settings modal dialog wrapper."""

    def __init__(
        self,
        bridge: ConfigBridge,
        device_manager: AudioDeviceManager | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Settings — Audix")
        self.setMinimumSize(QSize(640, 520))
        self.setAccessibleName("Settings Dialog")

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(12)

        self._panel = SettingsPanel(bridge, device_manager, self)
        layout.addWidget(self._panel, stretch=1)

        btn_box = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        btn_box.rejected.connect(self.accept)
        layout.addWidget(btn_box)
