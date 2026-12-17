"""Audix main application window — assembles all UI components.

The window coordinates the ``EngineController``, ``SystemWatchBridge``,
system tray integration, global hotkeys, hamburger sidebar navigation,
DSP rack, auxiliary inputs, routing matrix, and settings views.
All parameter mutations flow exclusively through ``ConfigBridge`` → ``ConfigManager.set()``
to respect the COW lock-free contract described in ARCHITECTURE.md §4.2.
"""

from __future__ import annotations

import contextlib
import ctypes
import sys
from typing import Any

from PyQt6.QtCore import QSize, Qt, QTimer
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
from ui.protocols import Themable
from ui.system_watch_bridge import SystemWatchBridge
from ui.theme import THEME_AUTO, apply_theme, get_icon, get_theme_color, render_svg_pixmap
from ui.tray_manager import TrayManager, create_app_icon
from ui.vst3_bridge import VST3Bridge
from ui.widgets.animated_stack import AnimatedStackedWidget
from ui.widgets.auxiliary import AuxiliaryInputsPanel
from ui.widgets.bus_tab_bar import BusTabBar
from ui.widgets.calibration_wizard import CalibrationWizardDialog
from ui.widgets.dsp_rack import DSPRack
from ui.widgets.routing_matrix import RoutingMatrixPanel
from ui.widgets.settings import SettingsPanel
from ui.widgets.sidebar import Sidebar
from ui.widgets.update_dialog import UpdateCheckWorker, UpdateDialog
from utils.logger import get_logger
from utils.paths import app_logo_svg_path

_logger = get_logger(__name__)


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
        bg_audio = app_context.background_audio
        sidetone_monitor = app_context.sidetone_monitor
        self._watch_bridge = SystemWatchBridge(app_context.system_watch, parent=self)
        self._bridge = ConfigBridge(self._config, parent=self, watch_bridge=self._watch_bridge)

        # Lifecycle & state flags
        self._is_quitting = False
        self._has_shown_tray_hint = False
        self._has_shown_once = False
        self._cleaned_up = False
        self._update_check_worker: UpdateCheckWorker | None = None

        # Persistent VST3 Rack & Plugin Managers (with Qt main thread runner for JUCE compatibility)
        self._vst3_bridge = VST3Bridge(parent=self)
        self._vst3_managers: dict[str, VST3Manager] = {}

        # Dedicated audio engine lifecycle controller running off the UI thread
        self._engine_controller = EngineController(
            config=self._config,
            device_manager=self._dm,
            background_audio=bg_audio,
            sidetone_monitor=sidetone_monitor,
            watch_service=app_context.system_watch,
            parent=self,
        )
        self._engine_controller.started.connect(self._on_engine_started)
        self._engine_controller.failed.connect(self._on_engine_failed)
        self._engine_controller.stopped.connect(self._on_engine_stopped)

        app_name = str(self._config.get("application", "name"))
        self.setWindowTitle(f"{app_name} \u2014 Real-Time Audio DSP")
        self.setWindowIcon(QApplication.windowIcon())
        self.setMinimumSize(QSize(860, 560))
        self.resize(1280, 800)

        # ── Setup Theme ───────────────────────────────────────────────
        self._theme_mode = str(self._bridge.get("ui", "theme"))
        apply_theme(self._theme_mode)

        # ── Central Layout ────────────────────────────────────────────
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # ── Global Permanent Header Bar ───────────────────────────────
        header_bar = QFrame()
        header_bar.setObjectName("TopBar")
        header_bar.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        header_lay = QHBoxLayout(header_bar)
        header_lay.setContentsMargins(18, 4, 20, 4)
        header_lay.setSpacing(14)

        # 1. Left: AUDIX Logo ([A] logo + "UDIX" unified wordmark)
        brand_widget = QWidget()
        brand_widget.setObjectName("AppBrand")
        brand_widget.setToolTip(app_name)
        brand_widget.setAccessibleName(app_name)
        brand_box = QHBoxLayout(brand_widget)
        brand_box.setContentsMargins(8, 4, 12, 4)
        brand_box.setSpacing(8)

        app_logo = QLabel()
        app_logo.setObjectName("AppLogo")
        app_logo.setFixedSize(40, 40)
        app_logo.setPixmap(render_svg_pixmap(app_logo_svg_path(), size=40, dpr=self.devicePixelRatioF()))
        app_logo.setAccessibleName("")
        brand_box.addWidget(app_logo, alignment=Qt.AlignmentFlag.AlignVCenter)

        title_text = app_name.upper().removeprefix("A")
        app_title = QLabel(title_text)
        app_title.setObjectName("AppTitle")
        app_title.setAccessibleName(app_name)
        brand_box.addWidget(app_title, alignment=Qt.AlignmentFlag.AlignVCenter)
        header_lay.addWidget(brand_widget)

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

        # Engine controls container (Minimum width 150px to prevent layout shift and text clipping)
        self._engine_btn_stack = QStackedWidget()
        self._engine_btn_stack.setMinimumWidth(150)
        self._engine_btn_stack.setFixedHeight(34)
        self._engine_btn_stack.setContentsMargins(0, 0, 0, 0)

        # Page 0: Stopped State (Single Start Engine button)
        self._start_btn = QPushButton(" Start Engine")
        self._start_btn.setObjectName("StartButton")
        self._start_btn.setIcon(get_icon("fa5s.play", color="#ffffff"))
        self._start_btn.setIconSize(QSize(13, 13))
        self._start_btn.setMinimumWidth(150)
        self._start_btn.setFixedHeight(34)
        self._start_btn.clicked.connect(self._on_start_click)
        self._engine_btn_stack.addWidget(self._start_btn)

        # Page 1: Running State (Stop button 110px + Restart icon button 34px + spacing 6px = 150px)
        running_widget = QWidget()
        running_lay = QHBoxLayout(running_widget)
        running_lay.setContentsMargins(0, 0, 0, 0)
        running_lay.setSpacing(6)

        self._stop_btn = QPushButton(" Stop")
        self._stop_btn.setObjectName("StopButton")
        self._stop_btn.setIcon(get_icon("fa5s.stop", color="#ffffff"))
        self._stop_btn.setIconSize(QSize(12, 12))
        self._stop_btn.setFixedSize(110, 34)
        self._stop_btn.clicked.connect(self._on_stop_click)
        running_lay.addWidget(self._stop_btn)

        self._restart_btn = QPushButton()
        self._restart_btn.setObjectName("RestartButton")
        self._restart_btn.setIcon(get_icon("fa5s.redo-alt", color=get_theme_color("accent_secondary")))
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
        self._auxiliary_panel = AuxiliaryInputsPanel(self._bridge, bg_audio, watch_bridge=self._watch_bridge)
        self._stack.addWidget(self._auxiliary_panel)

        # Page 2: Routing Matrix Panel
        self._routing_matrix_panel = RoutingMatrixPanel(
            self._bridge,
            self._context.routing_matrix,
            watch_bridge=self._watch_bridge,
            device_manager=self._dm,
        )
        self._stack.addWidget(self._routing_matrix_panel)

        # Page 3: Settings Panel
        self._settings_panel = SettingsPanel(self._bridge)
        self._settings_panel.setAccessibleName("Settings")
        self._settings_panel.update_install_requested.connect(self.quit_application)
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

        # Update initial mute state in tray and taskbar/window icon
        initial_muted = bool(self._bridge.get("engine", "mic_muted"))
        self._apply_mute_icon_state(initial_muted)

        # Global hotkey manager
        self._hotkey_manager = HotkeyManager(self)
        self._hotkey_manager.hotkey_triggered.connect(self.toggle_mic_mute)
        initial_hotkey = str(self._bridge.get("ui", "mute_hotkey"))
        self._hotkey_manager.register_hotkey(initial_hotkey)

        # Accessibility Manager (handles global keyboard button navigation filtering)
        self._accessibility_mgr = AccessibilityManager(self)

        # ── Listener for Config and System Theme Changes ──────────────
        self._bridge.config_changed.connect(self._on_config_changed)
        app = QGuiApplication.instance()
        if isinstance(app, QGuiApplication) and (hints := app.styleHints()) is not None:
            hints.colorSchemeChanged.connect(self._on_system_color_scheme_changed)

        if bool(self._bridge.get("ui", "check_for_updates")):
            QTimer.singleShot(1500, self._start_startup_update_check)

    # ── Automatic Startup Update Check ────────────────────────────────

    def _start_startup_update_check(self) -> None:
        if self._is_quitting or self._cleaned_up:
            return
        if self._update_check_worker is not None and self._update_check_worker.isRunning():
            return
        worker = UpdateCheckWorker(parent=self)
        self._update_check_worker = worker
        worker.update_available.connect(self._on_startup_update_available)
        worker.up_to_date.connect(lambda _ver: self._clear_startup_update_worker())
        worker.check_failed.connect(self._on_startup_update_failed)
        worker.start()

    def _clear_startup_update_worker(self) -> None:
        self._update_check_worker = None

    def _on_startup_update_available(self, release: Any) -> None:
        self._update_check_worker = None
        if self._is_quitting or self._cleaned_up:
            return
        dialog = UpdateDialog(release, parent=self if self.isVisible() else None)
        dialog.install_launched.connect(self.quit_application)
        dialog.exec()

    def _on_startup_update_failed(self, error_msg: str) -> None:
        self._update_check_worker = None
        _logger.debug("Automatic startup update check skipped/failed: %s", error_msg)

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
        self._stack.slide_to_index(page_index)

    def _on_bus_selected(self, bus_id: str) -> None:
        """Handle routing bus tab selection."""
        self._rack.switch_bus(bus_id)
        self._refresh_engine_status_ui(bus_id)
        self._sidebar.select_page(0)
        self._auxiliary_panel.set_active(False)
        self._stack.slide_to_index(0)

    def _on_bus_added(self, bus_id: str) -> None:
        """Handle newly added bus."""
        self._rack.switch_bus(bus_id)
        self._set_engine_running_ui(False)
        self._sidebar.select_page(0)
        self._auxiliary_panel.set_active(False)
        self._stack.slide_to_index(0)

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
            announce("Microphone Turned Off")
            if self._bridge.get("ui", "notifications", "mic_mute_toggle"):
                self._tray_manager.show_message(app_name, "Microphone Muted")
        else:
            announce("Microphone Turned On")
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
        self._stack.slide_to_index(3)

    # ── Theming & Config Changes ──────────────────────────────────────

    def _on_system_color_scheme_changed(self) -> None:
        if self._theme_mode == THEME_AUTO:
            apply_theme(THEME_AUTO)
            self.update_theme(THEME_AUTO)

    def update_theme(self, theme_mode: str | None = None) -> None:
        """Propagate theme update across all navigation, cards, and child widgets."""
        self._restart_btn.setIcon(get_icon("fa5s.redo-alt", color=get_theme_color("accent_secondary", theme_mode=theme_mode)))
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
            self._refresh_engine_status_ui(active)
            self._theme_mode = str(self._bridge.get("ui", "theme"))
            apply_theme(self._theme_mode)
            self.update_theme(self._theme_mode)
            self._hotkey_manager.register_hotkey(str(self._bridge.get("ui", "mute_hotkey")))
            muted = bool(self._bridge.get("engine", "mic_muted"))
            self._apply_mute_icon_state(muted)
        elif path == "ui.theme":
            self._theme_mode = str(value)
            apply_theme(self._theme_mode)
            self.update_theme(self._theme_mode)
        elif path == "ui.mute_hotkey":
            self._hotkey_manager.register_hotkey(str(value))
        elif path == "engine.mic_muted":
            self._apply_mute_icon_state(bool(value))

    def _apply_mute_icon_state(self, muted: bool) -> None:
        """Synchronize tray icon, window icon, and application taskbar icon with mic mute state."""
        self._tray_manager.update_mute_state(muted)
        icon = create_app_icon(is_muted=muted)
        self.setWindowIcon(icon)
        app = QApplication.instance()
        if isinstance(app, QApplication):
            app.setWindowIcon(icon)

    # ── Window Visibility & System Tray Handling ──────────────────────

    def bring_to_front(self) -> None:
        """Restore, show, and focus the main window (including from tray or minimized)."""
        if self.isMinimized():
            self.setWindowState(self.windowState() & ~Qt.WindowState.WindowMinimized)
        if self.isMaximized() or not self._has_shown_once:
            self._has_shown_once = True
            self.showMaximized()
        else:
            self.showNormal()
        self.raise_()
        self.activateWindow()
        if sys.platform == "win32":
            ctypes.windll.user32.SetForegroundWindow(int(self.winId()))
        self._tray_manager.update_window_state(True)

    def toggle_window_visibility(self) -> None:
        """Toggle between showing and hiding the main application window."""
        if self.isVisible() and not self.isMinimized():
            self.hide()
            self._tray_manager.update_window_state(False)
        else:
            self.bring_to_front()

    def start_in_tray(self) -> None:
        """Initialize the application in background/tray mode without opening the main window."""
        self.hide()
        self._tray_manager.update_window_state(False)

    def showEvent(self, a0: QShowEvent | None) -> None:  # noqa: N802
        super().showEvent(a0)
        self._has_shown_once = True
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
        if not bus_id:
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
            announce("Engine Error")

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
        tray_available = self._tray_manager.is_available()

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
        self._rack.cleanup()
        self._auxiliary_panel.cleanup()
        self._routing_matrix_panel.cleanup()
        self._settings_panel.cleanup()
        if self._update_check_worker is not None and self._update_check_worker.isRunning():
            self._update_check_worker.wait(1500)
        app = QGuiApplication.instance()
        if isinstance(app, QGuiApplication) and (hints := app.styleHints()) is not None:
            with contextlib.suppress(TypeError, RuntimeError):
                hints.colorSchemeChanged.disconnect(self._on_system_color_scheme_changed)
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
