"""Application bootstrap: assemble the device manager and launch the GUI.

The original CLI flow (``ui.cli``) is retained below for reference but
disabled in favour of the PyQt ``QApplication`` event loop.
"""
import os
import sys

# Force Qt to eagerly initialize its Windows accessibility/UIA bridge on startup
os.environ["QT_ACCESSIBILITY"] = "1"

from core.device_mgr import AudioDeviceManager
from utils.config import ConfigManager

# --- CLI mode (disabled; retained for reference) --------------------------
# from core.device_monitor import InputDeviceMonitor
# from core.engine import AudioEngine
# from ui.cli import run_cli, select_devices


def main() -> None:
    try:
        config = ConfigManager.load()
    except Exception as exc:
        print(f"Configuration Error: {exc}")
        sys.exit(1)

    device_manager = AudioDeviceManager(config)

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
        window.toggle_window_visibility()  # Ensure initial state is properly reflected

    sys.exit(app.exec())

    # --- CLI mode (disabled; retained for reference) -----------------------
    # engine = None
    # monitor = None
    # try:
    #     input_device, output_device = select_devices(device_manager, config)
    #     stream_config = device_manager.get_stream_config(
    #         input_device, output_device, config.get("audio", "frame_ms")
    #     )
    #     engine = AudioEngine(stream_config, config)
    #     monitor = InputDeviceMonitor(
    #         device_manager, input_device, stream_config, engine,
    #         poll_interval_ms=config.get("device", "failover_poll_ms"),
    #     )
    #     input_stream, output_stream = device_manager.create_streams(
    #         input_device, output_device, stream_config,
    #         engine.input_callback, engine.output_callback,
    #         input_finished_callback=monitor.on_stream_finished,
    #     )
    #     engine.replace_input_stream(input_stream)
    #     monitor.start()
    #     with input_stream, output_stream:
    #         run_cli(engine, config, monitor=monitor)
    # except (KeyboardInterrupt, EOFError):
    #     print("\nTermination requested.")
    # except Exception as exc:
    #     print(f"Error: {exc}")
    # finally:
    #     if monitor:
    #         monitor.stop()
    #     if engine:
    #         engine.stop()
    #     config.close()
    # print("Exited.")


if __name__ == "__main__":
    main()
