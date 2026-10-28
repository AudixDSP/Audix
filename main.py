"""Application bootstrap: assemble the device manager and launch the GUI."""
import os
import sys

# Force Qt to eagerly initialize its Windows accessibility/UIA bridge on startup
os.environ["QT_ACCESSIBILITY"] = "1"

from core.device_mgr import AudioDeviceManager
from utils.config import ConfigManager


def main() -> None:
    try:
        config = ConfigManager.load()
    except Exception as exc:
        print(f"Configuration Error: {exc}")
        sys.exit(1)

    from core import rt_sched
    rt_sched.apply_process_settings(config.get("performance"))
    from dsp.base_filter import PrepareExecutor
    workers = config.get("performance", "prepare_workers")
    if workers is not None:
        PrepareExecutor.configure(int(workers))

    device_manager = AudioDeviceManager.get_instance(config)

    # --- GUI mode ----------------------------------------------------------
    from PyQt6.QtCore import Qt
    from PyQt6.QtGui import QFont
    from PyQt6.QtWidgets import QApplication

    from ui.main_window import AudixMainWindow

    # Ensure smooth crisp rendering on high-DPI Windows displays
    if hasattr(Qt, "HighDpiScaleFactorRoundingPolicy"):
        QApplication.setHighDpiScaleFactorRoundingPolicy(
            Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
        )

    app = QApplication(sys.argv)
    app.setApplicationName("Audix")
    app.setApplicationDisplayName("Audix — Real-Time Audio DSP")
    app.setFont(QFont("Segoe UI", 10))
    app.setQuitOnLastWindowClosed(False)
    app.aboutToQuit.connect(config.close)

    window = AudixMainWindow(config, device_manager)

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

    sys.exit(app.exec())


if __name__ == "__main__":
    main()

