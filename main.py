"""Application bootstrap: composition root and GUI launcher."""
from __future__ import annotations

import os
import sys

# Force Qt to eagerly initialize its Windows accessibility/UIA bridge on startup
os.environ["QT_ACCESSIBILITY"] = "1"

from utils.logger import setup_logging

# Setup logging immediately before any component initialization
setup_logging()

from core.app_context import AppContext
from core.background_audio import BackgroundAudioController
from core.device_mgr import AudioDeviceManager
from core.sidetone import SidetoneMonitor
from utils.config import ConfigManager


def main() -> None:
    try:
        config = ConfigManager.load()
    except Exception as exc:
        print(f"Configuration Error: {exc}")
        sys.exit(1)

    setup_logging(config)

    from core import rt_sched
    rt_sched.apply_process_settings(config.get("performance"))
    from dsp.base_filter import PrepareExecutor
    workers = config.get("performance", "prepare_workers")
    if workers is not None:
        PrepareExecutor.configure(int(workers))

    device_manager = AudioDeviceManager(config)
    sidetone_monitor = SidetoneMonitor(device_manager, config)

    from core.system_watch import (
        AudioDevicesWatcher,
        AudioSessionsWatcher,
        SystemWatchService,
        create_platform_wake_hint_provider,
    )

    system_watch = SystemWatchService(wake_hints=create_platform_wake_hint_provider())
    system_watch.register_watcher(AudioDevicesWatcher(device_manager=device_manager))
    system_watch.register_watcher(AudioSessionsWatcher())
    system_watch.start()

    target_rate = int(config.get("audio", "target_rate"))
    background_audio = BackgroundAudioController(
        target_rate=target_rate,
        channels=2,
        config=config,
        device_manager=device_manager,
        watch_service=system_watch,
    )
    initial_bg_vol = float(config.get("background_audio", "volume"))
    background_audio.set_volume(initial_bg_vol)
    initial_mon_vol = float(config.get("background_audio", "monitor_volume"))
    background_audio.set_monitor_volume(initial_mon_vol)
    if config.get("background_audio", "monitor_enabled"):
        background_audio.set_monitor_enabled(
            True, config.get("background_audio", "monitor_device_index")
        )

    app_context = AppContext(
        config=config,
        device_manager=device_manager,
        background_audio=background_audio,
        sidetone_monitor=sidetone_monitor,
        system_watch=system_watch,
    )

    # --- GUI mode ----------------------------------------------------------
    from PyQt6.QtCore import Qt
    from PyQt6.QtGui import QFont
    from PyQt6.QtWidgets import QApplication

    from ui.qt_logging import install_qt_message_handler
    install_qt_message_handler()
    from ui.main_window import AudixMainWindow

    # Ensure smooth crisp rendering on high-DPI Windows displays
    if hasattr(Qt, "HighDpiScaleFactorRoundingPolicy"):
        QApplication.setHighDpiScaleFactorRoundingPolicy(
            Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
        )

    app = QApplication(sys.argv)
    app_name = str(config.get("application", "name"))
    app.setApplicationName(app_name)
    app.setApplicationDisplayName(f"{app_name} \u2014 Real-Time Audio DSP")
    app.setFont(QFont("Segoe UI", 10))
    app.setQuitOnLastWindowClosed(False)

    app.aboutToQuit.connect(app_context.close)

    window = AudixMainWindow(app_context)

    try:
        start_minimized = bool(config.get("ui", "start_minimized_to_tray"))
    except Exception:
        start_minimized = False

    if not start_minimized:
        window.showMaximized()
        window.raise_()
        window.activateWindow()
    else:
        window.start_in_tray()

    try:
        exit_code = app.exec()
    finally:
        from dsp.base_filter import shutdown_prepare_executor
        shutdown_prepare_executor(wait=True)

    sys.exit(exit_code)


if __name__ == "__main__":
    main()
