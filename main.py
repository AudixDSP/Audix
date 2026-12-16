"""Application bootstrap: composition root and GUI launcher."""

from __future__ import annotations

import ctypes
import sys

if sys.platform == "win32":
    ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("Audix.AudioDSP.App")

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QFont, QIcon
from PyQt6.QtWidgets import QApplication, QMessageBox

from core.app_context import AppContext
from core.auxiliary import BackgroundAudioController
from core.device_manager import AudioDeviceManager
from core.routing import AudioRoutingMatrix
from core.sidetone import SidetoneMonitor
from ui.single_instance import SingleInstanceGuard
from utils.config import ConfigManager
from utils.logger import get_logger, setup_logging
from utils.paths import app_icon_ico_path, user_config_path, user_logs_dir

_logger = get_logger(__name__)


def _show_fatal_error(title: str, message: str) -> None:
    """Display a modal error dialog to the user on fatal startup failure."""
    QMessageBox.critical(None, title, message)


def _create_app_context(config: ConfigManager) -> AppContext:
    """Initialize process RT scheduling, device manager, watchers, and audio services."""
    from core import rt_sched
    from core.system_watch import (
        AudioDevicesWatcher,
        AudioSessionsWatcher,
        SystemWatchService,
        create_platform_wake_hint_provider,
    )
    from dsp.prepare_executor import PrepareExecutor

    rt_sched.apply_process_settings(config.get("performance"))
    workers = config.get("performance", "prepare_workers")
    if workers is not None:
        PrepareExecutor.configure(int(workers))

    device_manager = AudioDeviceManager(config)
    sidetone_monitor = SidetoneMonitor(device_manager, config)

    system_watch = SystemWatchService(wake_hints=create_platform_wake_hint_provider())
    system_watch.register_watcher(AudioDevicesWatcher(device_manager=device_manager))
    system_watch.register_watcher(AudioSessionsWatcher())
    system_watch.start()

    target_rate = int(config.get("audio", "target_rate"))
    routing_matrix = AudioRoutingMatrix(
        target_rate=target_rate,
        channels=2,
        config=config,
    )
    background_audio = BackgroundAudioController(
        target_rate=target_rate,
        channels=2,
        config=config,
        device_manager=device_manager,
        watch_service=system_watch,
        routing_matrix=routing_matrix,
    )
    if config.get("background_audio", "monitor_enabled"):
        background_audio.set_monitor_enabled(True, config.get("background_audio", "monitor_device_index"))

    return AppContext(
        config=config,
        device_manager=device_manager,
        routing_matrix=routing_matrix,
        background_audio=background_audio,
        sidetone_monitor=sidetone_monitor,
        system_watch=system_watch,
    )


def main() -> None:
    # Ensure smooth crisp rendering on high-DPI Windows displays before QApplication construction
    QApplication.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    app = QApplication(sys.argv)
    icon_path = app_icon_ico_path()
    if icon_path.exists():
        app.setWindowIcon(QIcon(str(icon_path)))
    app.setFont(QFont("Segoe UI", 10))
    app.setQuitOnLastWindowClosed(False)

    single_instance = SingleInstanceGuard()
    if single_instance.try_activate_existing():
        sys.exit(0)

    # Setup logging immediately before any component initialization
    setup_logging()

    from ui.qt_logging import install_qt_message_handler

    install_qt_message_handler()

    try:
        config = ConfigManager.load()
    except Exception as exc:
        _logger.exception("Failed to load configuration: %s", exc)
        cfg_file = user_config_path("Audix")
        _show_fatal_error(
            "Audix — Configuration Error",
            f"Could not load application configuration:\n\n{exc}\n\n"
            f"Check or remove the configuration file and relaunch:\n{cfg_file}\n\n"
            f"Details have been written to:\n{user_logs_dir() / 'audix.log'}",
        )
        sys.exit(1)

    setup_logging(config)

    app_context: AppContext | None = None
    try:
        app_context = _create_app_context(config)

        from ui.main_window import AudixMainWindow

        app_name = str(config.get("application", "name"))
        app.setApplicationName(app_name)
        app.setApplicationDisplayName(f"{app_name} \u2014 Real-Time Audio DSP")

        app.aboutToQuit.connect(app_context.close)
        app.aboutToQuit.connect(single_instance.close)

        window = AudixMainWindow(app_context)
        single_instance.activation_requested.connect(window.bring_to_front)
        single_instance.start_listening()

        if bool(config.get("ui", "start_minimized_to_tray")):
            window.start_in_tray()
        else:
            window.bring_to_front()
    except Exception as exc:
        _logger.exception("Fatal error during application startup: %s", exc)
        single_instance.close()
        if app_context is not None:
            app_context.close()
        _show_fatal_error(
            "Audix — Startup Error",
            f"Audix failed to start:\n\n{exc}\n\n"
            f"Details have been written to:\n{user_logs_dir() / 'audix.log'}",
        )
        sys.exit(1)

    try:
        exit_code = app.exec()
    finally:
        from dsp.prepare_executor import shutdown_prepare_executor

        shutdown_prepare_executor(wait=True)

    sys.exit(exit_code)


if __name__ == "__main__":
    main()
