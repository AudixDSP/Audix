"""Audix main application window — assembles all UI components.

The window owns the lifecycle of the ``AudioEngine``, ``InputDeviceMonitor``,
the system tray integration, global hotkeys, hamburger sidebar navigation,
the background media player, and the associated audio streams.
All parameter mutations flow exclusively through ``ConfigBridge`` → ``ConfigManager.set()``
to respect the COW lock-free contract described in ARCHITECTURE.md §4.2.
"""
from __future__ import annotations

from typing import Any
from PyQt6.QtCore import QSize, Qt
from PyQt6.QtGui import QCloseEvent, QGuiApplication, QHideEvent, QShowEvent
from PyQt6.QtWidgets import (
    QApplication,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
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
from ui.widgets.device_panel import DevicePanel
from ui.widgets.dsp_rack import DSPRack
from ui.widgets.master_controls import MasterControls
from ui.widgets.media_player import MediaPlayerPanel
from ui.widgets.preferences import PreferencesDialog, PreferencesPanel
from ui.widgets.sidebar import RoutingSidebar
from utils.config import ConfigManager


class AudixMainWindow(QMainWindow):
    """Top-level window: top bar → master bar → hamburger sidebar + stacked central views."""

    def __init__(
        self,
        config: ConfigManager,
        device_manager: AudioDeviceManager,
    ) -> None:
        super().__init__()
        self._config = config
        self._dm = device_manager
        self._bridge = ConfigBridge(config, self)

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
        self._prefs_dialog: PreferencesDialog | None = None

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

        # ── Top Bar (title + device selection) ────────────────────────
        top_bar = QFrame()
        top_bar.setObjectName("TopBar")
        top_bar.setFixedHeight(120)
        top_lay = QVBoxLayout(top_bar)
        top_lay.setContentsMargins(16, 8, 16, 8)
        top_lay.setSpacing(8)

        title_row = QHBoxLayout()
        app_title = QLabel("AUDIX")
        app_title.setObjectName("AppTitle")
        title_row.addWidget(app_title)

        title_row.addStretch()

        self._status = QLabel("Engine: Stopped")
        self._status.setObjectName("StatusLabel")
        title_row.addWidget(self._status)
        top_lay.addLayout(title_row)

        self._device_panel = DevicePanel(device_manager, self._bridge)
        self._device_panel.devices_selected.connect(self._start_engine)
        top_lay.addWidget(self._device_panel)

        root.addWidget(top_bar)

        # ── Master Controls Bar ───────────────────────────────────────
        master_bar = QFrame()
        master_bar.setObjectName("MasterBar")
        master_bar.setFixedHeight(60)
        master_lay = QHBoxLayout(master_bar)
        master_lay.setContentsMargins(16, 4, 16, 4)
        self._master = MasterControls(self._bridge)
        master_lay.addWidget(self._master)
        root.addWidget(master_bar)

        # ── Content Area: Collapsible Sidebar + Stacked Content Views ──
        content = QHBoxLayout()
        content.setContentsMargins(0, 0, 0, 0)
        content.setSpacing(0)

        # 1. Sidebar Navigation
        self._sidebar = RoutingSidebar()
        self._sidebar.page_changed.connect(self._on_navigation_page_changed)
        self._sidebar.bus_selected.connect(self._on_bus_selected)
        content.addWidget(self._sidebar)

        # 2. Stacked Content Views (0: DSP Rack, 1: Media Player, 2: Preferences)
        self._stack = QStackedWidget()
        self._stack.setObjectName("ContentStack")

        # Page 0: DSP Rack
        self._rack = DSPRack(self._bridge)
        self._stack.addWidget(self._rack)

        # Page 1: Media Player Panel
        self._media_player = MediaPlayerPanel(self._bridge, self._bg_audio)
        self._stack.addWidget(self._media_player)

        # Page 2: Preferences Panel
        self._prefs_panel = PreferencesPanel(self._bridge, self._dm)
        self._stack.addWidget(self._prefs_panel)

        content.addWidget(self._stack, stretch=1)
        root.addLayout(content, stretch=1)

        # ── System Tray & Global Hotkeys ──────────────────────────────
        self._tray_manager = TrayManager(self)
        self._tray_manager.toggle_window_requested.connect(self.toggle_window_visibility)
        self._tray_manager.toggle_mute_requested.connect(self.toggle_mic_mute)
        self._tray_manager.open_preferences_requested.connect(self.open_preferences)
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

    # ── Navigation & Page Switching ───────────────────────────────────

    def _on_navigation_page_changed(self, page_index: int) -> None:
        """Switch stacked central content view between DSP Rack, Media Player, and Preferences."""
        self._stack.setCurrentIndex(page_index)

    def _on_bus_selected(self, bus_name: str) -> None:
        """Handle routing bus item selection."""
        self._stack.setCurrentIndex(0)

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

    # ── Preferences ───────────────────────────────────────────────────

    def open_preferences(self) -> None:
        """Navigate to the Preferences view in the main window."""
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

            self._status.setText("Engine: Running \u2713")
            self._status.setStyleSheet("color: #2ea043; font-weight: bold;")
            self._device_panel.set_engine_running(True)

        except Exception as exc:
            self._status.setText("Engine: Error")
            self._status.setStyleSheet("color: #e94560; font-weight: bold;")
            QMessageBox.critical(
                self,
                "Engine Error",
                f"Failed to start audio engine:\n\n{exc}",
            )

    def _stop_engine(self) -> None:
        """Tear down the running engine and release all associated resources."""
        if self._monitor:
            self._monitor.stop()
            self._monitor = None

        # Stop output stream first (engine.stop() handles input stream).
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
            self._engine.stop()
            self._engine = None

        self._in_stream = None

        self._device_panel.set_engine_running(False)
        self._status.setText("Engine: Stopped")
        self._status.setStyleSheet("color: #8b949e;")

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
