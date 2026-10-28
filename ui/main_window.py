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
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from core.background_audio import BackgroundAudioController
from core.device_mgr import AudioDeviceManager
from core.device_monitor import InputDeviceMonitor
from core.engine import AudioEngine
from core.sidetone import SidetoneMonitor
from core.vst3_manager import VST3Manager
from ui.accessibility import AccessibilityManager, announce
from ui.config_bridge import ConfigBridge
from ui.engine_controller import EngineController

class _EngineRegistryProxy:
    """Thread-safe dictionary-like compatibility proxy for EngineLifecycle registries."""

    def __init__(self, controller: EngineController, registry_type: str) -> None:
        self._controller = controller
        self._type = registry_type

    def __getitem__(self, bus_id: str) -> Any:
        val = self.get(bus_id)
        if val is None:
            raise KeyError(bus_id)
        return val

    def get(self, bus_id: str, default: Any = None) -> Any:
        if self._type == "engine":
            val = self._controller.get_engine(bus_id)
        elif self._type == "monitor":
            val = self._controller.get_monitor(bus_id)
        elif self._type == "in_stream":
            val = self._controller.get_in_stream(bus_id)
        elif self._type == "out_stream":
            val = self._controller.get_out_stream(bus_id)
        else:
            val = None
        return val if val is not None else default

    def __contains__(self, bus_id: object) -> bool:
        if not isinstance(bus_id, str):
            return False
        return self._controller.is_bus_running(bus_id)

    def keys(self) -> list[str]:
        return self._controller.running_bus_ids()

    def values(self) -> list[Any]:
        return [self[k] for k in self.keys()]

    def items(self) -> list[tuple[str, Any]]:
        return [(k, self[k]) for k in self.keys()]

    def __len__(self) -> int:
        return len(self._controller.running_bus_ids())

    def pop(self, bus_id: str, default: Any = None) -> Any:
        val = self.get(bus_id)
        return val if val is not None else default

from ui.hotkey_manager import HotkeyManager
from ui.theme import THEME_AUTO, apply_theme, get_icon
from ui.tray_manager import TrayManager
from ui.widgets.animated_stack import AnimatedStackedWidget
from ui.widgets.bus_tab_bar import BusTabBar
from ui.widgets.dsp_rack import DSPCore
from ui.widgets.media_player import MediaPlayerPanel
from ui.widgets.settings import SettingsDialog, SettingsPanel
from ui.widgets.sidebar import RoutingSidebar
from ui.vst3_bridge import VST3Bridge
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
        self._dm = device_manager or AudioDeviceManager.get_instance(config)
        self._bridge = ConfigBridge(config)
        self._sidetone_monitor = SidetoneMonitor(self._dm, self._config)

        # Background audio hotplug subscription
        self._dm.subscribe_device_changes(self._on_devices_changed)
        self._dm.start_monitoring(interval_s=1.0)

        # Background Audio & Playlist Controller (persists across engine restarts)
        self._bg_audio = BackgroundAudioController(
            target_rate=48000,
            channels=2,
            config=self._config,
            device_manager=self._dm,
        )
        initial_bg_vol = float(self._bridge.get("background_audio", "volume"))
        self._bg_audio.set_volume(initial_bg_vol)
        initial_mon_vol = float(self._bridge.get("background_audio", "monitor_volume"))
        self._bg_audio.set_monitor_volume(initial_mon_vol)
        if self._bridge.get("background_audio", "monitor_enabled"):
            self._bg_audio.set_monitor_enabled(
                True, self._bridge.get("background_audio", "monitor_device_index")
            )

        # Lifecycle & state flags
        self._is_quitting = False
        self._has_shown_tray_hint = False

        # Persistent VST3 Rack & Plugin Managers (with Qt main thread runner for JUCE compatibility)
        self._vst3_bridge = VST3Bridge(parent=self)
        self._vst3_managers: dict[str, VST3Manager] = {}

        # Dedicated audio engine lifecycle controller running off the UI thread
        self._engine_controller = EngineController(
            config=self._config,
            device_manager=self._dm,
            background_audio=self._bg_audio,
            sidetone_monitor=self._sidetone_monitor,
            parent=self,
        )
        self._engine_controller.started.connect(self._on_engine_started)
        self._engine_controller.failed.connect(self._on_engine_failed)
        self._engine_controller.stopped.connect(self._on_engine_stopped)

        # Backwards-compatible accessors for engine/monitor/stream maps
        self._bus_engines = _EngineRegistryProxy(self._engine_controller, "engine")
        self._bus_monitors = _EngineRegistryProxy(self._engine_controller, "monitor")
        self._bus_in_streams = _EngineRegistryProxy(self._engine_controller, "in_stream")
        self._bus_out_streams = _EngineRegistryProxy(self._engine_controller, "out_stream")
        self._settings_dialog: SettingsDialog | None = None

        self.setWindowTitle("Audix \u2014 Real-Time Audio DSP")
        self.setMinimumSize(QSize(860, 560))
        self.resize(1280, 800)

        # ── Setup Theme ───────────────────────────────────────────────
        self._theme_mode = str(self._bridge.get("ui", "theme"))
        self._show_focus_indicator = bool(self._bridge.get("ui", "accessibility", "show_focus_indicator"))
        apply_theme(self, self._theme_mode, self._show_focus_indicator)

        # ── Central Layout ────────────────────────────────────────────
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # ── Global Permanent Header Bar ───────────────────────────────
        header_bar = QFrame()
        header_bar.setObjectName("TopBar")
        header_bar.setAccessibleName("")
        header_bar.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        header_lay = QHBoxLayout(header_bar)
        header_lay.setContentsMargins(20, 8, 20, 8)
        header_lay.setSpacing(14)

        # 1. Left: AUDIX Logo
        app_title = QLabel("AUDIX")
        app_title.setObjectName("AppTitle")
        header_lay.addWidget(app_title)

        header_lay.addSpacing(16)

        # 1.5. Bus Tab Bar (Placed next to AUDIX title)
        self._bus_tab_bar = BusTabBar(self._bridge, self)
        self._bus_tab_bar.bus_selected.connect(self._on_bus_selected)
        self._bus_tab_bar.bus_added.connect(self._on_bus_added)
        self._bus_tab_bar.bus_deleted.connect(self._on_bus_deleted)
        header_lay.addWidget(self._bus_tab_bar)

        # Centering stretch
        header_lay.addStretch(1)

        # 2. Right: Dynamic Engine Controls
        status_box = QHBoxLayout()
        status_box.setSpacing(10)
        self._status = QLabel()  # Internal state tracking without visual/accessibility clutter

        # Engine controls container (Fixed width 150px to prevent layout shift)
        self._engine_btn_stack = QStackedWidget()
        self._engine_btn_stack.setFixedSize(150, 34)
        self._engine_btn_stack.setContentsMargins(0, 0, 0, 0)

        # Page 0: Stopped State (Single Start Engine button: 150px)
        self._start_btn = QPushButton(" Start Engine")
        self._start_btn.setObjectName("StartButton")
        self._start_btn.setIcon(qta.icon("fa5s.play", color="#ffffff"))
        self._start_btn.setIconSize(QSize(13, 13))
        self._start_btn.setFixedSize(150, 34)
        self._start_btn.clicked.connect(self._on_start_click)
        self._engine_btn_stack.addWidget(self._start_btn)

        # Page 1: Running State (Stop button 110px + Restart icon button 34px + spacing 6px = 150px)
        running_widget = QWidget()
        running_lay = QHBoxLayout(running_widget)
        running_lay.setContentsMargins(0, 0, 0, 0)
        running_lay.setSpacing(6)

        self._stop_btn = QPushButton(" Stop")
        self._stop_btn.setObjectName("StopButton")
        self._stop_btn.setIcon(qta.icon("fa5s.stop", color="#ffffff"))
        self._stop_btn.setIconSize(QSize(12, 12))
        self._stop_btn.setFixedSize(110, 34)
        self._stop_btn.clicked.connect(self._on_stop_click)
        running_lay.addWidget(self._stop_btn)

        self._restart_btn = QPushButton()
        self._restart_btn.setObjectName("RestartButton")
        self._restart_btn.setIcon(qta.icon("fa5s.redo-alt", color="#58a6ff"))
        self._restart_btn.setIconSize(QSize(13, 13))
        self._restart_btn.setAccessibleName("Restart Audio Engine")
        self._restart_btn.setFixedSize(34, 34)
        self._restart_btn.clicked.connect(self._on_restart_click)
        running_lay.addWidget(self._restart_btn)

        self._engine_btn_stack.addWidget(running_widget)
        self._engine_btn_stack.setCurrentIndex(0)

        status_box.addWidget(self._engine_btn_stack)
        header_lay.addLayout(status_box)

        root.addWidget(header_bar)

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
        self._stack = AnimatedStackedWidget()
        self._stack.setObjectName("ContentStack")
        self._stack.setAccessibleName("Main Content")

        # Page 0: DSP Core (contains Input/Output settings cards & filter chain)
        self._rack = DSPCore(
            self._bridge,
            self._dm,
            get_vst3_manager=self._get_vst3_manager,
        )
        self._rack.setAccessibleName("DSP Core")
        self._rack.device_changed.connect(self._on_device_changed)
        self._stack.addWidget(self._rack)

        # Page 1: Media Player Panel
        self._media_player = MediaPlayerPanel(self._bridge, self._bg_audio)
        self._media_player.setAccessibleName("Media Player")
        self._stack.addWidget(self._media_player)

        # Page 2: Settings Panel
        self._settings_panel = SettingsPanel(self._bridge, self._dm)
        self._settings_panel.setAccessibleName("Settings")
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
        initial_muted = bool(self._bridge.get("engine", "mic_muted"))
        self._tray_manager.update_mute_state(initial_muted)

        # Global hotkey manager
        self._hotkey_manager = HotkeyManager(self)
        self._hotkey_manager.hotkey_triggered.connect(self.toggle_mic_mute)
        initial_hotkey = str(self._bridge.get("ui", "mute_hotkey"))
        self._hotkey_manager.register_hotkey(initial_hotkey)

        # Accessibility Manager (handles global tooltip filtering and screen reader optimizations)
        self._accessibility_mgr = AccessibilityManager(self._bridge, self)

        # ── Listener for Config and System Theme Changes ──────────────
        self._bridge.config_changed.connect(self._on_config_changed)
        app = QGuiApplication.instance()
        if app is not None and hasattr(app.styleHints(), "colorSchemeChanged"):
            app.styleHints().colorSchemeChanged.connect(self._on_system_color_scheme_changed)

    # ── VST3 Manager Resolution ───────────────────────────────────────

    def _get_vst3_manager(self, bus_id: str) -> VST3Manager:
        """Fetch or lazily instantiate the VST3Manager for a given bus."""
        if bus_id not in self._vst3_managers:
            self._vst3_managers[bus_id] = VST3Manager(
                self._config,
                bus_id=bus_id,
                main_thread_runner=lambda fn: self._vst3_bridge.execute_on_main.emit(fn),
            )
        return self._vst3_managers[bus_id]

    # ── Navigation & Page Switching ───────────────────────────────────

    def _on_navigation_page_changed(self, page_index: int) -> None:
        """Switch stacked central content view with smooth cross-fade animation."""
        if hasattr(self._stack, "slide_to_index"):
            self._stack.slide_to_index(page_index)
        else:
            self._stack.setCurrentIndex(page_index)

    def _on_bus_selected(self, bus_id: str) -> None:
        """Handle routing bus tab selection."""
        self._rack.switch_bus(bus_id)
        self._refresh_engine_status_ui(bus_id)
        if hasattr(self._stack, "slide_to_index"):
            self._stack.slide_to_index(0)
        else:
            self._stack.setCurrentIndex(0)

    def _on_bus_added(self, bus_id: str) -> None:
        """Handle newly added bus."""
        self._rack.switch_bus(bus_id)
        self._status.setText("Engine: Stopped")
        self._status.setStyleSheet("color: #8b949e; font-weight: 600; font-size: 12px;")
        self._set_engine_running_ui(False)

    def _on_bus_deleted(self, bus_id: str) -> None:
        """Handle deleted bus by stopping its engine synchronously before config deletion."""
        self._stop_engine_sync(bus_id=bus_id)
        if hasattr(self, "_bus_tab_bar"):
            self._bus_tab_bar.set_bus_running(bus_id, False)
        mgr = self._vst3_managers.pop(bus_id, None)
        if mgr is not None:
            mgr.close()
        active_bus = self._bridge.get_active_bus()
        self._rack.switch_bus(active_bus)
        self._refresh_engine_status_ui(active_bus)

    def _refresh_engine_status_ui(self, bus_id: str) -> None:
        """Refresh header engine status label and running UI for the given bus."""
        is_running = self._engine_controller.is_bus_running(bus_id)
        self._set_engine_running_ui(is_running)
        if is_running:
            self._status.setText("Engine: Running")
            self._status.setStyleSheet("color: #2ea043; font-weight: bold; font-size: 12px;")
        else:
            self._status.setText("Engine: Stopped")
            self._status.setStyleSheet("color: #8b949e; font-weight: 600; font-size: 12px;")

    # ── Engine Start / Restart Click ──────────────────────────────────

    def _on_start_click(self) -> None:
        """Handle Start Engine button click from global header."""
        in_idx = self._rack.selected_input()
        out_idx = self._rack.selected_output()
        active_bus = self._bridge.get_active_bus()
        if in_idx is not None and out_idx is not None:
            self._start_engine(in_idx, out_idx, bus_id=active_bus)
        else:
            QMessageBox.warning(
                self,
                "Device Selection Required",
                "Please ensure valid audio input and output devices are selected in the DSP Core settings.",
            )

    def _on_restart_click(self) -> None:
        """Handle Restart Engine button click from global header."""
        in_idx = self._rack.selected_input()
        out_idx = self._rack.selected_output()
        active_bus = self._bridge.get_active_bus()
        if in_idx is not None and out_idx is not None:
            self._start_engine(in_idx, out_idx, bus_id=active_bus)
        else:
            QMessageBox.warning(
                self,
                "Device Selection Required",
                "Please ensure valid audio input and output devices are selected in the DSP Core settings.",
            )

    def _on_stop_click(self) -> None:
        """Handle Stop Engine button click from global header."""
        active_bus = self._bridge.get_active_bus()
        self._stop_engine(bus_id=active_bus)

    def _on_device_changed(self, _dev_idx: int) -> None:
        """Automatically hot-swap audio stream when input/output device selection changes while active bus engine is running."""
        active_bus = self._bridge.get_active_bus()
        if active_bus in self._bus_engines:
            in_idx = self._rack.selected_input()
            out_idx = self._rack.selected_output()
            if in_idx is not None and out_idx is not None:
                self._start_engine(in_idx, out_idx, bus_id=active_bus)

    # ── Mute / Unmute Logic ───────────────────────────────────────────
 
    def toggle_mic_mute(self) -> None:
        """Toggle global engine.mic_muted master mute affecting all buses without mutating gain settings."""
        current_muted = bool(self._bridge.get("engine", "mic_muted"))
        new_muted = not current_muted
        self._bridge.set("engine.mic_muted", new_muted)
        if new_muted:
            announce("Microphone Turned Off", self)
            if self._bridge.get("ui", "notifications", "mic_mute_toggle"):
                self._tray_manager.show_message("Audix", "Microphone Muted")
        else:
            announce("Microphone Turned On", self)
            if self._bridge.get("ui", "notifications", "mic_mute_toggle"):
                self._tray_manager.show_message("Audix", "Microphone Unmuted")

    # ── Settings ──────────────────────────────────────────────────────

    def open_settings(self) -> None:
        """Navigate to the Settings view in the main window."""
        if not self.isVisible() or self.isMinimized():
            self.showNormal()
            self.activateWindow()
            self.raise_()
        self._sidebar.select_page(2)
        if hasattr(self._stack, "slide_to_index"):
            self._stack.slide_to_index(2)
        else:
            self._stack.setCurrentIndex(2)

    # ── Theming & Config Changes ──────────────────────────────────────

    def _on_system_color_scheme_changed(self) -> None:
        if self._theme_mode == THEME_AUTO:
            apply_theme(self, THEME_AUTO, self._show_focus_indicator)
            self.update_theme(THEME_AUTO)

    def update_theme(self, theme_mode: str | None = None) -> None:
        """Propagate theme update across all navigation, cards, and child widgets."""
        if hasattr(self, "_restart_btn"):
            self._restart_btn.setIcon(get_icon("fa5s.redo-alt", color="#58a6ff", theme_mode=theme_mode))
        if hasattr(self, "_sidebar") and hasattr(self._sidebar, "update_theme"):
            self._sidebar.update_theme(theme_mode)
        if hasattr(self, "_rack") and hasattr(self._rack, "update_theme"):
            self._rack.update_theme(theme_mode)
        if hasattr(self, "_media_player") and hasattr(self._media_player, "update_theme"):
            self._media_player.update_theme(theme_mode)
        if hasattr(self, "_settings_panel") and hasattr(self._settings_panel, "update_theme"):
            self._settings_panel.update_theme(theme_mode)
        if hasattr(self, "_tray_manager") and hasattr(self._tray_manager, "update_theme"):
            self._tray_manager.update_theme(theme_mode)
        if hasattr(self, "_bus_tab_bar") and hasattr(self._bus_tab_bar, "update_theme"):
            self._bus_tab_bar.update_theme(theme_mode)
        if getattr(self, "_settings_dialog", None) is not None and hasattr(self._settings_dialog, "update_theme"):
            self._settings_dialog.update_theme(theme_mode)

    def _on_config_changed(self, path: str, value: Any) -> None:
        if path == "":
            existing = set(self._config.get_buses().keys())
            for bus_id in list(self._bus_engines.keys()):
                if bus_id not in existing:
                    self._stop_engine(bus_id=bus_id)
            for bus_id in list(self._vst3_managers.keys()):
                if bus_id not in existing:
                    mgr = self._vst3_managers.pop(bus_id, None)
                    if mgr is not None:
                        mgr.close()
            active = self._bridge.get_active_bus()
            self._refresh_engine_status_ui(active)
            muted = bool(self._bridge.get("engine", "mic_muted"))
            self._tray_manager.update_mute_state(muted)
        elif path == "ui.theme":
            self._theme_mode = str(value)
            apply_theme(self, self._theme_mode, self._show_focus_indicator)
            self.update_theme(self._theme_mode)
        elif path == "ui.accessibility.show_focus_indicator":
            self._show_focus_indicator = bool(value)
            apply_theme(self, self._theme_mode, self._show_focus_indicator)
        elif path == "ui.mute_hotkey":
            self._hotkey_manager.register_hotkey(str(value))
        elif path == "engine.mic_muted":
            self._tray_manager.update_mute_state(bool(value))

    # ── Window Visibility & System Tray Handling ──────────────────────

    def toggle_window_visibility(self) -> None:
        """Toggle between showing and hiding the main application window."""
        if self.isVisible() and not self.isMinimized():
            self.hide()
            self._tray_manager.update_window_state(False)
        else:
            if self.isMaximized():
                self.showMaximized()
            else:
                self.showNormal()
            self.activateWindow()
            self.raise_()
            self._tray_manager.update_window_state(True)

    def start_in_tray(self) -> None:
        """Initialize the application in background/tray mode without opening the main window."""
        self.hide()
        if self._tray_manager is not None:
            self._tray_manager.update_window_state(False)

    def showEvent(self, event: QShowEvent) -> None:  # noqa: N802
        super().showEvent(event)
        self._tray_manager.update_window_state(True)

    def hideEvent(self, event: QHideEvent) -> None:  # noqa: N802
        super().hideEvent(event)
        self._tray_manager.update_window_state(False)

    # ── Engine Lifecycle ──────────────────────────────────────────────

    def _set_engine_running_ui(self, running: bool) -> None:
        """Update dynamic engine controls based on engine running state."""
        if running:
            self._engine_btn_stack.setCurrentIndex(1)
        else:
            self._engine_btn_stack.setCurrentIndex(0)

    def _start_engine(self, input_dev: int, output_dev: int, bus_id: str | None = None) -> None:
        """Enqueue an asynchronous engine start request on the engine-lifecycle thread."""
        if bus_id is None:
            bus_id = self._bridge.get_active_bus()

        # Resolve Qt objects on the UI thread before enqueueing
        vst3_manager = self._get_vst3_manager(bus_id)

        self._engine_controller.start(bus_id, input_dev, output_dev, vst3_manager=vst3_manager)

    def _stop_engine(self, bus_id: str | None = None) -> None:
        """Enqueue an asynchronous engine stop request on the engine-lifecycle thread."""
        if not bus_id or not isinstance(bus_id, str):
            bus_id = self._bridge.get_active_bus()

        self._engine_controller.stop(bus_id, wait=False)

    def _stop_engine_sync(self, bus_id: str, timeout: float = 3.0) -> bool:
        """Synchronously stop the specified bus engine, blocking caller until completed or timed out."""
        result = self._engine_controller.stop(bus_id, wait=True, timeout=timeout)
        if hasattr(self, "_bus_tab_bar"):
            self._bus_tab_bar.set_bus_running(bus_id, False)
        active_bus = self._bridge.get_active_bus()
        if bus_id == active_bus:
            self._refresh_engine_status_ui(active_bus)
        return result

    def _stop_all_engines(self, wait: bool = False, timeout: float = 5.0) -> bool:
        """Tear down all running bus engines."""
        return self._engine_controller.stop_all(wait=wait, timeout=timeout)

    def _on_engine_started(self, bus_id: str) -> None:
        """Qt signal handler invoked when EngineLifecycle starts a bus engine successfully."""
        if hasattr(self, "_bus_tab_bar"):
            self._bus_tab_bar.set_bus_running(bus_id, True)

        active_bus = self._bridge.get_active_bus()
        if bus_id == active_bus:
            self._refresh_engine_status_ui(active_bus)

    def _on_engine_failed(self, bus_id: str, error_message: str) -> None:
        """Qt signal handler invoked when EngineLifecycle fails to start a bus engine."""
        if hasattr(self, "_bus_tab_bar"):
            self._bus_tab_bar.set_bus_running(bus_id, False)

        active_bus = self._bridge.get_active_bus()
        if bus_id == active_bus:
            self._status.setText("Engine: Error")
            self._status.setStyleSheet("color: #e94560; font-weight: bold; font-size: 12px;")
            self._set_engine_running_ui(False)
            announce("Engine Error", self._status)

        QMessageBox.critical(
            self,
            "Engine Error",
            f"Failed to start audio engine for bus '{bus_id}':\n\n{error_message}",
        )

    def _on_engine_stopped(self, bus_id: str) -> None:
        """Qt signal handler invoked when EngineLifecycle stops a bus engine."""
        if hasattr(self, "_bus_tab_bar"):
            self._bus_tab_bar.set_bus_running(bus_id, False)

        active_bus = self._bridge.get_active_bus()
        if bus_id == active_bus:
            self._refresh_engine_status_ui(active_bus)

    # ── Application Shutdown ──────────────────────────────────────────

    def quit_application(self) -> None:
        """Explicitly shut down the entire application from menu/tray."""
        self._is_quitting = True
        self.close()
        app = QApplication.instance()
        if app is not None:
            app.quit()

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802
        """Intercept window close: minimize to tray or perform full graceful shutdown."""
        if self._is_quitting:
            self._cleanup_and_shutdown()
            event.accept()
            return

        close_to_tray = bool(self._bridge.get("ui", "close_to_tray"))
        tray_available = self._tray_manager.is_available() if self._tray_manager is not None else False

        if close_to_tray and tray_available:
            event.ignore()
            self.hide()
            self._tray_manager.update_window_state(False)
            if not self._has_shown_tray_hint:
                self._has_shown_tray_hint = True
                if self._bridge.get("ui", "notifications", "tray_minimize"):
                    self._tray_manager.show_message(
                        "Audix",
                        "Audix is running in the background. Click the tray icon to open.",
                    )
        else:
            self._is_quitting = True
            self._cleanup_and_shutdown()
            event.accept()
            app = QApplication.instance()
            if app is not None:
                app.quit()

    def _on_devices_changed(self) -> None:
        """Triggered from background device monitor thread when devices are plugged or unplugged."""
        from PyQt6.QtCore import QTimer
        QTimer.singleShot(0, self._refresh_ui_device_lists)

    def _refresh_ui_device_lists(self) -> None:
        """Refresh device selector dropdowns across active UI views dynamically on hotplug."""
        if self._is_quitting:
            return
        if hasattr(self, "_dsp_rack") and self._dsp_rack is not None:
            self._dsp_rack.refresh_devices()
        if hasattr(self, "_settings_panel") and self._settings_panel is not None:
            self._settings_panel.refresh_devices()
        if self._settings_dialog is not None and self._settings_dialog.isVisible():
            self._settings_dialog.refresh_devices()

    def _cleanup_and_shutdown(self) -> None:
        """Perform orderly shutdown of background workers, audio threads, and config."""
        self._dm.stop_monitoring()
        self._dm.unsubscribe_device_changes(self._on_devices_changed)
        if self._hotkey_manager:
            self._hotkey_manager.close()
        shutdown_timeout_ms = self._config.get("persistence", "shutdown_timeout_ms")
        shutdown_timeout_s = max(0.5, shutdown_timeout_ms / 1000.0)
        self._stop_all_engines(wait=True, timeout=shutdown_timeout_s)
        self._engine_controller.close(wait=True, timeout=shutdown_timeout_s)
        self._sidetone_monitor.close()
        self._bg_audio.close()
        for mgr in list(self._vst3_managers.values()):
            mgr.close()
        self._vst3_managers.clear()
        if self._tray_manager:
            self._tray_manager.close()
        self._config.close()

