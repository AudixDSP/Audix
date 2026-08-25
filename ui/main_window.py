"""Audix main application window — assembles all UI components.

The window owns the lifecycle of the ``AudioEngine``, ``InputDeviceMonitor``,
the system tray integration, global hotkeys, hamburger sidebar navigation,
the background media player, and the associated audio streams.
All parameter mutations flow exclusively through ``ConfigBridge`` → ``ConfigManager.set()``
to respect the COW lock-free contract described in ARCHITECTURE.md §4.2.
"""
from __future__ import annotations

from typing import Any
import qtawesome as qta
from PyQt6.QtCore import QSize, Qt
from PyQt6.QtGui import QCloseEvent, QCursor, QGuiApplication, QHideEvent, QShowEvent
from PyQt6.QtWidgets import (
    QApplication,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from core.background_audio import BackgroundAudioController
from core.device_mgr import AudioDeviceManager
from core.device_monitor import InputDeviceMonitor
from core.engine import AudioEngine
from ui.config_bridge import ConfigBridge
from ui.hotkey_manager import HotkeyManager
from ui.theme import THEME_AUTO, apply_theme
from ui.tray_manager import TrayManager
from ui.widgets.dsp_rack import DSPRack
from ui.widgets.media_player import MediaPlayerPanel
from ui.widgets.settings import SettingsDialog, SettingsPanel
from ui.widgets.sidebar import RoutingSidebar
from utils.config import ConfigManager


class AudixMainWindow(QMainWindow):
    """Top-level window: narrow global header bar → hamburger sidebar + stacked central views."""

    def __init__(
        self,
        config: ConfigManager,
        device_manager: AudioDeviceManager | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._config = config
        self._dm = device_manager
        self._bridge = ConfigBridge(config)

        # Background Audio & Playlist Controller (persists across engine restarts)
        self._bg_audio = BackgroundAudioController(target_rate=48000, channels=2)
        initial_bg_vol = float(self._bridge.get("background_audio", "volume", default=1.0))
        self._bg_audio.set_volume(initial_bg_vol)

        # Lifecycle & state flags
        self._is_quitting = False
        self._has_shown_tray_hint = False
        self._pre_mute_gain = float(self._bridge.get("engine", "input_gain", default=1.0))
        if self._pre_mute_gain <= 0.0:
            self._pre_mute_gain = 1.0

        # Engine / stream lifecycle state
        self._engine: AudioEngine | None = None
        self._monitor: InputDeviceMonitor | None = None
        self._in_stream = None
        self._out_stream = None
        self._settings_dialog: SettingsDialog | None = None

        self.setWindowTitle("Audix \u2014 Real-Time Audio DSP")
        self.setMinimumSize(QSize(1100, 700))
        self.resize(1280, 800)

        # ── Setup Theme ───────────────────────────────────────────────
        self._theme_mode = str(self._bridge.get("ui", "theme", default=THEME_AUTO))
        apply_theme(self, self._theme_mode)

        # ── Central Layout ────────────────────────────────────────────
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # ── Global Permanent Header Bar ───────────────────────────────
        header_bar = QFrame()
        header_bar.setObjectName("TopBar")
        header_bar.setFixedHeight(54)
        header_bar.setAccessibleName("Application Header")
        header_lay = QHBoxLayout(header_bar)
        header_lay.setContentsMargins(20, 8, 20, 8)
        header_lay.setSpacing(14)

        # 1. Left: AUDIX Logo
        app_title = QLabel("AUDIX")
        app_title.setObjectName("AppTitle")
        header_lay.addWidget(app_title)

        # Centering stretch
        header_lay.addStretch(1)

        # 2. Center: Dynamic Preset Management Toolbar
        preset_box = QHBoxLayout()
        preset_box.setSpacing(6)
        preset_lbl = QLabel("Preset:")
        preset_lbl.setObjectName("DeviceLabel")
        preset_box.addWidget(preset_lbl)

        self._preset_combo = QComboBox()
        self._preset_combo.setObjectName("PresetCombo")
        self._preset_combo.setMinimumWidth(150)
        self._preset_combo.setMinimumHeight(32)
        self._preset_combo.setAccessibleName("Active Preset Profile")
        self._preset_combo.setToolTip("Select active DSP configuration preset")
        self._preset_combo.currentIndexChanged.connect(self._on_preset_combo_changed)
        preset_box.addWidget(self._preset_combo)

        # Save Button
        self._preset_save_btn = QPushButton(" Save")
        self._preset_save_btn.setObjectName("PresetActionButton")
        self._preset_save_btn.setIcon(qta.icon("fa5s.save", color="#e6edf3"))
        self._preset_save_btn.setIconSize(QSize(13, 13))
        self._preset_save_btn.setAccessibleName("Save Preset")
        self._preset_save_btn.setToolTip("Save current adjustments to active preset")
        self._preset_save_btn.setMinimumHeight(32)
        self._preset_save_btn.clicked.connect(self._on_preset_save_clicked)
        preset_box.addWidget(self._preset_save_btn)

        # Add New Preset Button
        self._preset_new_btn = QPushButton(" New")
        self._preset_new_btn.setObjectName("PresetActionButton")
        self._preset_new_btn.setIcon(qta.icon("fa5s.plus", color="#e6edf3"))
        self._preset_new_btn.setIconSize(QSize(13, 13))
        self._preset_new_btn.setAccessibleName("Create New Preset")
        self._preset_new_btn.setToolTip("Create a new preset profile from current settings")
        self._preset_new_btn.setMinimumHeight(32)
        self._preset_new_btn.clicked.connect(self._on_preset_new_clicked)
        preset_box.addWidget(self._preset_new_btn)

        # Delete Preset Button
        self._preset_delete_btn = QPushButton(" Delete")
        self._preset_delete_btn.setObjectName("PresetActionButton")
        self._preset_delete_btn.setIcon(qta.icon("fa5s.trash-alt", color="#e6edf3"))
        self._preset_delete_btn.setIconSize(QSize(13, 13))
        self._preset_delete_btn.setAccessibleName("Delete Preset")
        self._preset_delete_btn.setToolTip("Delete current preset profile")
        self._preset_delete_btn.setMinimumHeight(32)
        self._preset_delete_btn.clicked.connect(self._on_preset_delete_clicked)
        preset_box.addWidget(self._preset_delete_btn)

        header_lay.addLayout(preset_box)

        # Right stretch
        header_lay.addStretch(1)

        # 3. Right: Status Label + Start/Restart Engine Button
        status_box = QHBoxLayout()
        status_box.setSpacing(12)
        self._status = QLabel("Engine: Stopped")
        self._status.setObjectName("StatusLabel")
        self._status.setStyleSheet("color: #8b949e; font-weight: 600; font-size: 12px;")
        self._status.setAccessibleName("Engine Status")
        status_box.addWidget(self._status)

        self._start_btn = QPushButton(" Start Engine")
        self._start_btn.setObjectName("StartButton")
        self._start_btn.setIcon(qta.icon("fa5s.play", color="#ffffff"))
        self._start_btn.setIconSize(QSize(13, 13))
        self._start_btn.setAccessibleName("Start Audio Engine")
        self._start_btn.setToolTip("Start real-time audio DSP engine")
        self._start_btn.setMinimumHeight(34)
        self._start_btn.setMinimumWidth(130)
        self._start_btn.clicked.connect(self._on_start_click)
        status_box.addWidget(self._start_btn)
        header_lay.addLayout(status_box)

        root.addWidget(header_bar)

        # ── Populate Initial Presets ──────────────────────────────────
        self._populate_presets()
        self._bridge.preset_list_changed.connect(self._populate_presets)


        # ── Content Area: Collapsible Sidebar + Stacked Content Views ──
        content = QHBoxLayout()
        content.setContentsMargins(0, 0, 0, 0)
        content.setSpacing(0)

        # 1. Sidebar Navigation
        self._sidebar = RoutingSidebar()
        self._sidebar.page_changed.connect(self._on_navigation_page_changed)
        self._sidebar.bus_selected.connect(self._on_bus_selected)
        content.addWidget(self._sidebar)

        # 2. Stacked Content Views (0: DSP Rack, 1: Media Player, 2: Settings)
        self._stack = QStackedWidget()
        self._stack.setObjectName("ContentStack")

        # Page 0: DSP Rack (contains Input/Output settings cards & filter list)
        self._rack = DSPRack(self._bridge, self._dm)
        self._stack.addWidget(self._rack)

        # Page 1: Media Player Panel
        self._media_player = MediaPlayerPanel(self._bridge, self._bg_audio)
        self._stack.addWidget(self._media_player)

        # Page 2: Settings Panel
        self._settings_panel = SettingsPanel(self._bridge, self._dm)
        self._stack.addWidget(self._settings_panel)

        content.addWidget(self._stack, stretch=1)
        root.addLayout(content, stretch=1)

        # ── System Tray & Global Hotkeys ──────────────────────────────
        self._tray_manager = TrayManager(self)
        self._tray_manager.toggle_window_requested.connect(self.toggle_window_visibility)
        self._tray_manager.toggle_mute_requested.connect(self.toggle_mic_mute)
        self._tray_manager.open_settings_requested.connect(self.open_settings)
        self._tray_manager.quit_requested.connect(self.quit_application)
        self._tray_manager.show()

        # Update initial mute state in tray
        initial_gain = float(self._bridge.get("engine", "input_gain", default=1.0))
        self._tray_manager.update_mute_state(initial_gain == 0.0)

        # Global hotkey manager
        self._hotkey_manager = HotkeyManager(self)
        self._hotkey_manager.hotkey_triggered.connect(self.toggle_mic_mute)
        initial_hotkey = str(self._bridge.get("ui", "mute_hotkey", default="ctrl+shift+m"))
        self._hotkey_manager.register_hotkey(initial_hotkey)

        # ── Listener for Config and System Theme Changes ──────────────
        self._bridge.config_changed.connect(self._on_config_changed)
        app = QGuiApplication.instance()
        if app is not None and hasattr(app.styleHints(), "colorSchemeChanged"):
            app.styleHints().colorSchemeChanged.connect(self._on_system_color_scheme_changed)

    # ── Dynamic Preset Management ─────────────────────────────────────

    def _populate_presets(self) -> None:
        """Populate preset combo box with available profiles and select the active one."""
        self._preset_combo.blockSignals(True)
        presets = self._bridge.list_presets()
        active = self._bridge.get_active_preset()
        self._preset_combo.clear()
        self._preset_combo.addItems(presets)
        idx = self._preset_combo.findText(active)
        if idx >= 0:
            self._preset_combo.setCurrentIndex(idx)
        elif self._preset_combo.count() > 0:
            self._preset_combo.setCurrentIndex(0)
        self._preset_combo.blockSignals(False)

    def _on_preset_combo_changed(self, index: int) -> None:
        """Handle user selecting a different preset profile from dropdown."""
        selected_name = self._preset_combo.currentText()
        if selected_name and selected_name != self._bridge.get_active_preset():
            self._bridge.apply_preset(selected_name)
            self._tray_manager.show_message("Audix", f"Active preset: '{selected_name}'")

    def _on_preset_save_clicked(self) -> None:
        """Save current active slider/toggle parameters to the selected preset file."""
        active_name = self._preset_combo.currentText() or self._bridge.get_active_preset()
        saved = self._bridge.save_current_as_preset(active_name)
        self._tray_manager.show_message("Audix", f"Preset '{saved}' saved successfully.")

    def _on_preset_new_clicked(self) -> None:
        """Create a new custom preset profile from current settings."""
        name, ok = QInputDialog.getText(
            self,
            "Create New Preset Profile",
            "Enter a name for the new audio profile:",
            QLineEdit.EchoMode.Normal,
        )
        if ok and name.strip():
            clean = name.strip()
            existing = self._bridge.list_presets()
            if clean in existing:
                QMessageBox.warning(
                    self,
                    "Preset Exists",
                    f"A preset profile named '{clean}' already exists. Please choose a different name.",
                )
                return
            created = self._bridge.create_preset(clean)
            self._populate_presets()
            self._tray_manager.show_message("Audix", f"Preset profile '{created}' created.")

    def _on_preset_delete_clicked(self) -> None:
        """Delete the currently selected preset profile."""
        active_name = self._preset_combo.currentText() or self._bridge.get_active_preset()
        all_presets = self._bridge.list_presets()
        if len(all_presets) <= 1:
            QMessageBox.information(
                self,
                "Cannot Delete Preset",
                "At least one preset profile must remain active.",
            )
            return

        reply = QMessageBox.question(
            self,
            "Delete Preset Profile",
            f"Are you sure you want to permanently delete the preset profile '{active_name}'?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply == QMessageBox.StandardButton.Yes:
            fallback = self._bridge.delete_preset(active_name)
            self._populate_presets()
            self._tray_manager.show_message(
                "Audix",
                f"Preset '{active_name}' deleted. Active preset: '{fallback}'.",
            )

    # ── Navigation & Page Switching ───────────────────────────────────

    def _on_navigation_page_changed(self, page_index: int) -> None:
        """Switch stacked central content view between DSP Rack, Media Player, and Settings."""
        self._stack.setCurrentIndex(page_index)

    def _on_bus_selected(self, bus_name: str) -> None:
        """Handle routing bus item selection."""
        self._stack.setCurrentIndex(0)

    # ── Engine Start Click ────────────────────────────────────────────

    def _on_start_click(self) -> None:
        """Handle Start / Restart Engine button click from global header."""
        in_idx = self._rack.selected_input()
        out_idx = self._rack.selected_output()
        if in_idx is not None and out_idx is not None:
            self._start_engine(in_idx, out_idx)
        else:
            QMessageBox.warning(
                self,
                "Device Selection Required",
                "Please ensure valid audio input and output devices are selected in the DSP Rack settings.",
            )

    # ── Mute / Unmute Logic ───────────────────────────────────────────

    def toggle_mic_mute(self) -> None:
        """Toggle microphone gain between 0.0 (muted) and the prior active level."""
        current_gain = float(self._bridge.get("engine", "input_gain", default=1.0))
        if current_gain > 0.0:
            self._pre_mute_gain = current_gain
            self._bridge.set("engine.input_gain", 0.0)
            self._tray_manager.show_message("Audix", "Microphone Muted")
        else:
            restore_gain = getattr(self, "_pre_mute_gain", 1.0)
            if restore_gain <= 0.0:
                restore_gain = 1.0
            self._bridge.set("engine.input_gain", restore_gain)
            self._tray_manager.show_message("Audix", f"Microphone Unmuted ({restore_gain:.1f}x)")

    # ── Settings ──────────────────────────────────────────────────────

    def open_settings(self) -> None:
        """Navigate to the Settings view in the main window."""
        if not self.isVisible() or self.isMinimized():
            self.showNormal()
            self.activateWindow()
            self.raise_()
        self._sidebar.select_page(2)
        self._stack.setCurrentIndex(2)

    # ── Theming & Config Changes ──────────────────────────────────────

    def _on_system_color_scheme_changed(self) -> None:
        if self._theme_mode == THEME_AUTO:
            apply_theme(self, THEME_AUTO)

    def _on_config_changed(self, path: str, value: Any) -> None:
        if path == "ui.theme":
            self._theme_mode = str(value)
            apply_theme(self, self._theme_mode)
        elif path == "ui.mute_hotkey":
            self._hotkey_manager.register_hotkey(str(value))
        elif path == "engine.input_gain":
            is_muted = (float(value) == 0.0)
            self._tray_manager.update_mute_state(is_muted)
            if not is_muted:
                self._pre_mute_gain = float(value)
        elif path == "background_audio.volume":
            self._bg_audio.set_volume(float(value))

    # ── Window Visibility & System Tray Handling ──────────────────────

    def toggle_window_visibility(self) -> None:
        """Toggle between showing and hiding the main application window."""
        if self.isVisible() and not self.isMinimized():
            self.hide()
            self._tray_manager.update_window_state(False)
        else:
            self.showNormal()
            self.activateWindow()
            self.raise_()
            self._tray_manager.update_window_state(True)

    def showEvent(self, event: QShowEvent) -> None:  # noqa: N802
        super().showEvent(event)
        self._tray_manager.update_window_state(True)

    def hideEvent(self, event: QHideEvent) -> None:  # noqa: N802
        super().hideEvent(event)
        self._tray_manager.update_window_state(False)

    # ── Engine Lifecycle ──────────────────────────────────────────────

    def _set_engine_running_ui(self, running: bool) -> None:
        """Update button label, icon, and styling based on engine running state."""
        if running:
            self._start_btn.setText(" Restart Engine")
            self._start_btn.setIcon(qta.icon("fa5s.redo-alt", color="#ffffff"))
            self._start_btn.setObjectName("RestartButton")
            self._start_btn.setAccessibleName("Restart Audio Engine")
            self._start_btn.setToolTip("Restart real-time audio DSP engine")
        else:
            self._start_btn.setText(" Start Engine")
            self._start_btn.setIcon(qta.icon("fa5s.play", color="#ffffff"))
            self._start_btn.setObjectName("StartButton")
            self._start_btn.setAccessibleName("Start Audio Engine")
            self._start_btn.setToolTip("Start real-time audio DSP engine")
        self._start_btn.style().unpolish(self._start_btn)
        self._start_btn.style().polish(self._start_btn)

    def _start_engine(self, input_dev: int, output_dev: int) -> None:
        """Create streams, build the engine, and start processing."""
        self._stop_engine()
        try:
            frame_ms = self._config.get("audio", "frame_ms")
            sc = self._dm.get_stream_config(input_dev, output_dev, frame_ms)

            # Pass the persistent BackgroundAudioController to the engine
            self._engine = AudioEngine(sc, self._config, background_audio=self._bg_audio)

            self._monitor = InputDeviceMonitor(
                self._dm,
                input_dev,
                sc,
                self._engine,
                poll_interval_ms=self._config.get("device", "failover_poll_ms"),
            )

            self._in_stream, self._out_stream = self._dm.create_streams(
                input_dev,
                output_dev,
                sc,
                self._engine.input_callback,
                self._engine.output_callback,
                input_finished_callback=self._monitor.on_stream_finished,
            )

            self._engine.replace_input_stream(self._in_stream)
            self._monitor.start()
            # Start output before input to avoid initial underflows.
            self._out_stream.start()
            self._in_stream.start()

            self._status.setText("Engine: Running")
            self._status.setStyleSheet("color: #2ea043; font-weight: bold; font-size: 12px;")
            self._set_engine_running_ui(True)

        except Exception as exc:
            self._status.setText("Engine: Error")
            self._status.setStyleSheet("color: #e94560; font-weight: bold; font-size: 12px;")
            self._set_engine_running_ui(False)
            QMessageBox.critical(
                self,
                "Engine Error",
                f"Failed to start audio engine:\n\n{exc}",
            )

    def _stop_engine(self) -> None:
        """Tear down the running engine and release all associated resources."""
        if self._monitor:
            try:
                self._monitor.stop()
            except Exception:
                pass
            self._monitor = None

        if self._out_stream is not None:
            try:
                self._out_stream.stop()
            except Exception:
                pass
            try:
                self._out_stream.close()
            except Exception:
                pass
            self._out_stream = None

        if self._engine is not None:
            try:
                self._engine.stop()
            except Exception:
                pass
            self._engine = None

        self._in_stream = None
        self._status.setText("Engine: Stopped")
        self._status.setStyleSheet("color: #8b949e; font-weight: 600; font-size: 12px;")
        self._set_engine_running_ui(False)

    # ── Application Shutdown ──────────────────────────────────────────

    def quit_application(self) -> None:
        """Explicitly shut down the entire application from menu/tray."""
        self._is_quitting = True
        self.close()
        app = QApplication.instance()
        if app is not None:
            app.quit()

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802
        """Intercept window close: minimize to tray or perform full shutdown."""
        if self._is_quitting:
            self._cleanup_and_shutdown()
            event.accept()
            return

        close_to_tray = bool(self._bridge.get("ui", "close_to_tray", default=True))
        if close_to_tray:
            event.ignore()
            self.hide()
            self._tray_manager.update_window_state(False)
            if not self._has_shown_tray_hint:
                self._has_shown_tray_hint = True
                self._tray_manager.show_message(
                    "Audix",
                    "Audix is running in the background. Click the tray icon to open.",
                )
        else:
            self._is_quitting = True
            self._cleanup_and_shutdown()
            event.accept()

    def _cleanup_and_shutdown(self) -> None:
        """Perform orderly shutdown of background workers, audio threads, and config."""
        if self._hotkey_manager:
            self._hotkey_manager.close()
        self._stop_engine()
        self._bg_audio.close()
        if self._tray_manager:
            self._tray_manager.hide()
        self._config.close()

