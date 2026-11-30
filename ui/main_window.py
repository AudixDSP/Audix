"""Audix main application window — assembles all UI components.

The window owns the lifecycle of the ``AudioEngine``, ``InputDeviceMonitor``,
the system tray integration, global hotkeys, hamburger sidebar navigation,
the background media player, and the associated audio streams.
All parameter mutations flow exclusively through ``ConfigBridge`` → ``ConfigManager.set()``
to respect the COW lock-free contract described in ARCHITECTURE.md §4.2.
"""

from __future__ import annotations

import contextlib
from typing import Any

import qtawesome as qta
from PyQt6.QtCore import QSize
from PyQt6.QtGui import QCloseEvent, QGuiApplication, QHideEvent, QShowEvent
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

from core.app_context import AppContext
from core.calibration_session import CalibrationTap
from dsp.filters.vst3 import VST3Manager
from ui.accessibility import AccessibilityManager, announce
from ui.config_bridge import ConfigBridge
from ui.engine_controller import EngineController
from ui.hotkey_manager import HotkeyManager
from ui.protocols import SlideNavigable, Themable
from ui.system_watch_bridge import SystemWatchBridge
from ui.theme import THEME_AUTO, apply_theme, get_icon
from ui.tray_manager import TrayManager
from ui.vst3_bridge import VST3Bridge
from ui.widgets.animated_stack import AnimatedStackedWidget
from ui.widgets.auxiliary import AuxiliaryInputsPanel
from ui.widgets.bus_tab_bar import BusTabBar
from ui.widgets.calibration_wizard import CalibrationWizardDialog
from ui.widgets.dsp_rack import DSPRack
from ui.widgets.routing_matrix import RoutingMatrixPanel
from ui.widgets.settings import SettingsPanel
from ui.widgets.sidebar import Sidebar


class AudixMainWindow(QMainWindow):
    """Top-level window: narrow global header bar → hamburger sidebar + stacked central views."""

    def __init__(
        self,
        app_context: AppContext,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._context = app_context
        self._config = app_context.config
        self._dm = app_context.device_manager
        self._bg_audio = app_context.background_audio
        self._sidetone_monitor = app_context.sidetone_monitor
        self._watch_bridge = SystemWatchBridge(app_context.system_watch, parent=self)
        self._bridge = ConfigBridge(self._config, parent=self, watch_bridge=self._watch_bridge)

        # Lifecycle & state flags
        self._is_quitting = False
        self._has_shown_tray_hint = False
        self._cleaned_up = False

        # Persistent VST3 Rack & Plugin Managers (with Qt main thread runner for JUCE compatibility)
        self._vst3_bridge = VST3Bridge(parent=self)
        self._vst3_managers: dict[str, VST3Manager] = {}

        # Dedicated audio engine lifecycle controller running off the UI thread
        self._engine_controller = EngineController(
            config=self._config,
            device_manager=self._dm,
            background_audio=self._bg_audio,
            sidetone_monitor=self._sidetone_monitor,
            watch_service=app_context.system_watch,
            parent=self,
        )
        self._engine_controller.started.connect(self._on_engine_started)
        self._engine_controller.failed.connect(self._on_engine_failed)
        self._engine_controller.stopped.connect(self._on_engine_stopped)

        app_name = str(self._config.get("application", "name"))
        self.setWindowTitle(f"{app_name} \u2014 Real-Time Audio DSP")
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
        app_name = str(self._config.get("application", "name"))
        app_title = QLabel(app_name.upper())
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
        self._sidebar = Sidebar()
        self._sidebar.page_changed.connect(self._on_navigation_page_changed)
        content.addWidget(self._sidebar)

        # 2. Stacked Content Views (0: DSP Rack, 1: Auxiliary Inputs, 2: Routing Matrix, 3: Settings)
        self._stack = AnimatedStackedWidget()
        self._stack.setObjectName("ContentStack")
        self._stack.setAccessibleName("Main Content")

        # Page 0: DSP Core (contains Input/Output settings cards & filter chain)
        self._rack = DSPRack(
            self._bridge,
            self._dm,
            get_vst3_manager=self._get_vst3_manager,
            on_open_calibration=self._on_open_calibration,
            watch_bridge=self._watch_bridge,
        )
        self._rack.setAccessibleName("DSP Core")
        self._rack.device_changed.connect(self._on_device_changed)
        self._stack.addWidget(self._rack)

        # Page 1: Auxiliary Inputs Panel
        self._auxiliary_panel = AuxiliaryInputsPanel(self._bridge, self._bg_audio, watch_bridge=self._watch_bridge)
        self._stack.addWidget(self._auxiliary_panel)

        # Page 2: Routing Matrix Panel
        self._routing_matrix_panel = RoutingMatrixPanel(
            self._bridge,
            self._context.routing_matrix,
            device_manager=self._dm,
            watch_bridge=self._watch_bridge,
        )
        self._stack.addWidget(self._routing_matrix_panel)

        # Page 3: Settings Panel
        self._settings_panel = SettingsPanel(self._bridge, self._dm, watch_bridge=self._watch_bridge)
        self._settings_panel.setAccessibleName("Settings")
        self._stack.addWidget(self._settings_panel)

        content.addWidget(self._stack, stretch=1)
        root.addLayout(content, stretch=1)

        # ── System Tray & Global Hotkeys ──────────────────────────────
        self._tray_manager = TrayManager(self, app_name=app_name)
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
        if isinstance(app, QGuiApplication) and (hints := app.styleHints()) is not None and hasattr(hints, "colorSchemeChanged"):
            hints.colorSchemeChanged.connect(self._on_system_color_scheme_changed)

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

    # ── Auto-Calibrate Wizard ─────────────────────────────────────────

    def _on_open_calibration(self, bus_id: str) -> None:
        """Launch the Auto-Calibrate Microphone & Room wizard for the specified bus."""
        engine = self._engine_controller.get_engine(bus_id)
        tap: CalibrationTap | None = None
        if engine is not None and engine.running.is_set():
            is_mono = bool(engine.force_mono or engine.input_channels == 1 or engine.output_channels == 1)
            tap_channels = 1 if is_mono else max(1, int(engine.channels))
            target_rate = int(self._config.get("audio", "target_rate"))
            frame_ms = int(self._config.get("audio", "frame_ms"))
            tap = CalibrationTap(
                capacity=256,
                frame_samples=target_rate * frame_ms // 1000,
                channels=tap_channels,
            )
            engine.attach_calibration_tap(tap)

        try:
            dialog = CalibrationWizardDialog(
                config_manager=self._config,
                bus_id=bus_id,
                tap=tap,
                device_manager=self._dm,
                input_device=self._rack.selected_input(),
                parent=self,
            )
            dialog.exec()
        finally:
            if engine is not None and tap is not None:
                engine.detach_calibration_tap()

    # ── Navigation & Page Switching ───────────────────────────────────

    def _on_navigation_page_changed(self, page_index: int) -> None:
        """Switch stacked central content view with smooth cross-fade animation."""
        self._auxiliary_panel.set_active(page_index == 1)
        if isinstance(self._stack, SlideNavigable):
            self._stack.slide_to_index(page_index)
        else:
            self._stack.setCurrentIndex(page_index)

    def _on_bus_selected(self, bus_id: str) -> None:
        """Handle routing bus tab selection."""
        self._rack.switch_bus(bus_id)
        self._refresh_engine_status_ui(bus_id)
        self._sidebar.select_page(0)
        self._auxiliary_panel.set_active(False)
        if isinstance(self._stack, SlideNavigable):
            self._stack.slide_to_index(0)
        else:
            self._stack.setCurrentIndex(0)

    def _on_bus_added(self, bus_id: str) -> None:
        """Handle newly added bus."""
        self._rack.switch_bus(bus_id)
        self._set_engine_running_ui(False)
        self._sidebar.select_page(0)
        self._auxiliary_panel.set_active(False)
        if isinstance(self._stack, SlideNavigable):
            self._stack.slide_to_index(0)
        else:
            self._stack.setCurrentIndex(0)

    def _on_bus_deleted(self, bus_id: str) -> None:
        """Handle deleted bus by stopping its engine synchronously before config deletion."""
        self._stop_engine_sync(bus_id=bus_id)
        self._bus_tab_bar.set_bus_running(bus_id, False)
        mgr = self._vst3_managers.pop(bus_id, None)
        if mgr is not None:
            mgr.close()
        if bus_id in self._bridge.get_buses():
            self._bridge.delete_bus(bus_id)
        active_bus = self._bridge.get_active_bus()
        self._rack.switch_bus(active_bus)
        self._refresh_engine_status_ui(active_bus)

    def _refresh_engine_status_ui(self, bus_id: str) -> None:
        """Refresh header engine running UI for the given bus."""
        is_running = self._engine_controller.is_bus_running(bus_id)
        self._set_engine_running_ui(is_running)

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
        """Restart the active bus engine."""
        self._on_start_click()

    def _on_stop_click(self) -> None:
        """Handle Stop Engine button click from global header."""
        active_bus = self._bridge.get_active_bus()
        self._stop_engine(bus_id=active_bus)

    def _on_device_changed(self, _dev_idx: int) -> None:
        """Automatically hot-swap audio stream when input/output device selection changes while active bus engine is running."""
        active_bus = self._bridge.get_active_bus()
        if self._engine_controller.is_bus_running(active_bus):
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
        app_name = str(self._config.get("application", "name"))
        if new_muted:
            announce("Microphone Turned Off", self)
            if self._bridge.get("ui", "notifications", "mic_mute_toggle"):
                self._tray_manager.show_message(app_name, "Microphone Muted")
        else:
            announce("Microphone Turned On", self)
            if self._bridge.get("ui", "notifications", "mic_mute_toggle"):
                self._tray_manager.show_message(app_name, "Microphone Unmuted")

    # ── Settings ──────────────────────────────────────────────────────

    def open_settings(self) -> None:
        """Navigate to the Settings view in the main window."""
        if not self.isVisible() or self.isMinimized():
            self.showNormal()
            self.activateWindow()
            self.raise_()
        self._sidebar.select_page(3)
        self._auxiliary_panel.set_active(False)
        if isinstance(self._stack, SlideNavigable):
            self._stack.slide_to_index(3)
        else:
            self._stack.setCurrentIndex(3)

    # ── Theming & Config Changes ──────────────────────────────────────

    def _on_system_color_scheme_changed(self) -> None:
        if self._theme_mode == THEME_AUTO:
            apply_theme(self, THEME_AUTO, self._show_focus_indicator)
            self.update_theme(THEME_AUTO)

    def update_theme(self, theme_mode: str | None = None) -> None:
        """Propagate theme update across all navigation, cards, and child widgets."""
        if self._restart_btn is not None:
            self._restart_btn.setIcon(get_icon("fa5s.redo-alt", color="#58a6ff", theme_mode=theme_mode))
        for component in (
            self._sidebar,
            self._rack,
            self._auxiliary_panel,
            self._routing_matrix_panel,
            self._settings_panel,
            self._tray_manager,
            self._bus_tab_bar,
        ):
            if isinstance(component, Themable):
                component.update_theme(theme_mode)

    def _on_config_changed(self, path: str, value: Any) -> None:
        if path == "":
            existing = set(self._config.get_buses().keys())
            for bus_id in list(self._engine_controller.running_bus_ids()):
                if bus_id not in existing:
                    self._stop_engine_sync(bus_id)
            for bus_id in list(self._vst3_managers.keys()):
                if bus_id not in existing:
                    mgr = self._vst3_managers.pop(bus_id, None)
                    if mgr is not None:
                        mgr.close()
            active = self._bridge.get_active_bus()
            if self._rack.active_bus_id != active:
                self._rack.switch_bus(active)
            elif self._rack.device_settings is not None:
                self._rack.device_settings.set_bus_id(active)
            self._refresh_engine_status_ui(active)
            self._theme_mode = str(self._bridge.get("ui", "theme"))
            self._show_focus_indicator = bool(self._bridge.get("ui", "accessibility", "show_focus_indicator"))
            apply_theme(self, self._theme_mode, self._show_focus_indicator)
            self.update_theme(self._theme_mode)
            self._hotkey_manager.register_hotkey(str(self._bridge.get("ui", "mute_hotkey")))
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

    def showEvent(self, a0: QShowEvent | None) -> None:  # noqa: N802
        super().showEvent(a0)
        self._tray_manager.update_window_state(True)

    def hideEvent(self, a0: QHideEvent | None) -> None:  # noqa: N802
        super().hideEvent(a0)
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
        self._bus_tab_bar.set_bus_running(bus_id, True)

        active_bus = self._bridge.get_active_bus()
        if bus_id == active_bus:
            self._refresh_engine_status_ui(active_bus)

    def _on_engine_failed(self, bus_id: str, error_message: str) -> None:
        """Qt signal handler invoked when EngineLifecycle fails to start a bus engine."""
        self._bus_tab_bar.set_bus_running(bus_id, False)

        active_bus = self._bridge.get_active_bus()
        if bus_id == active_bus:
            self._set_engine_running_ui(False)
            announce("Engine Error", self)

        QMessageBox.critical(
            self,
            "Engine Error",
            f"Failed to start audio engine for bus '{bus_id}':\n\n{error_message}",
        )

    def _on_engine_stopped(self, bus_id: str) -> None:
        """Qt signal handler invoked when EngineLifecycle stops a bus engine."""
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

    def closeEvent(self, a0: QCloseEvent | None) -> None:  # noqa: N802
        """Intercept window close: minimize to tray or perform full graceful shutdown."""
        event = a0
        if event is None:
            return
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
                    app_name = str(self._config.get("application", "name"))
                    self._tray_manager.show_message(
                        app_name,
                        f"{app_name} is running in the background. Click the tray icon to open.",
                    )
        else:
            self._is_quitting = True
            self._cleanup_and_shutdown()
            event.accept()
            app = QApplication.instance()
            if app is not None:
                app.quit()

    def _cleanup_and_shutdown(self) -> None:
        """Perform orderly shutdown of background workers, audio threads, and config."""
        if self._cleaned_up:
            return
        self._cleaned_up = True
        self._bridge.close()
        self._auxiliary_panel.cleanup()
        self._routing_matrix_panel.cleanup()
        app = QGuiApplication.instance()
        if isinstance(app, QGuiApplication) and (hints := app.styleHints()) is not None and hasattr(hints, "colorSchemeChanged"):
            with contextlib.suppress(TypeError, RuntimeError):
                hints.colorSchemeChanged.disconnect(self._on_system_color_scheme_changed)
        if self._accessibility_mgr is not None:
            self._accessibility_mgr.close()
        self._watch_bridge.close()
        if self._hotkey_manager:
            self._hotkey_manager.close()
        shutdown_timeout_ms = self._config.get("persistence", "shutdown_timeout_ms")
        shutdown_timeout_s = max(0.5, shutdown_timeout_ms / 1000.0)
        self._stop_all_engines(wait=True, timeout=shutdown_timeout_s)
        self._engine_controller.close(wait=True, timeout=shutdown_timeout_s)
        for mgr in list(self._vst3_managers.values()):
            mgr.close()
        self._vst3_managers.clear()
        if self._tray_manager:
            self._tray_manager.close()
        self._context.close()
        from dsp.prepare_executor import shutdown_prepare_executor

        shutdown_prepare_executor(wait=True)

    @property
    def rack(self) -> DSPRack:
        """Return the main DSP rack container."""
        return self._rack

    @property
    def engine_controller(self) -> EngineController:
        return self._engine_controller

    @property
    def config_bridge(self) -> ConfigBridge:
        return self._bridge
