"""Audix main application window — assembles all UI components.

The window owns the lifecycle of the ``AudioEngine``, ``InputDeviceMonitor``,
and the associated audio streams.  All parameter mutations flow exclusively
through ``ConfigBridge`` → ``ConfigManager.set()`` to respect the COW
lock-free contract described in ARCHITECTURE.md §4.2.
"""
from __future__ import annotations

from PyQt6.QtCore import QSize
from PyQt6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QVBoxLayout,
    QWidget,
)

from core.device_mgr import AudioDeviceManager
from core.device_monitor import InputDeviceMonitor
from core.engine import AudioEngine
from ui.config_bridge import ConfigBridge
from ui.theme import AUDIX_STYLESHEET
from ui.widgets.device_panel import DevicePanel
from ui.widgets.dsp_rack import DSPRack
from ui.widgets.master_controls import MasterControls
from ui.widgets.sidebar import RoutingSidebar
from utils.config import ConfigManager


class AudixMainWindow(QMainWindow):
    """Top-level window: top bar → master bar → sidebar + DSP rack."""

    def __init__(
        self,
        config: ConfigManager,
        device_manager: AudioDeviceManager,
    ) -> None:
        super().__init__()
        self._config = config
        self._dm = device_manager
        self._bridge = ConfigBridge(config, self)

        # Engine / stream lifecycle state.
        self._engine: AudioEngine | None = None
        self._monitor: InputDeviceMonitor | None = None
        self._in_stream = None
        self._out_stream = None

        self.setWindowTitle("Audix \u2014 Real-Time Audio DSP")
        self.setMinimumSize(QSize(1100, 700))
        self.resize(1280, 800)
        self.setStyleSheet(AUDIX_STYLESHEET)

        # ── central layout ────────────────────────────────────────────
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # ── top bar (title + device selection) ────────────────────────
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

        # ── master controls bar ───────────────────────────────────────
        master_bar = QFrame()
        master_bar.setObjectName("MasterBar")
        master_bar.setFixedHeight(60)
        master_lay = QHBoxLayout(master_bar)
        master_lay.setContentsMargins(16, 4, 16, 4)
        self._master = MasterControls(self._bridge)
        master_lay.addWidget(self._master)
        root.addWidget(master_bar)

        # ── content area (sidebar + DSP rack) ─────────────────────────
        content = QHBoxLayout()
        content.setContentsMargins(0, 0, 0, 0)
        content.setSpacing(0)
        self._sidebar = RoutingSidebar()
        content.addWidget(self._sidebar)
        self._rack = DSPRack(self._bridge)
        content.addWidget(self._rack)
        root.addLayout(content, stretch=1)

    # ── engine lifecycle ──────────────────────────────────────────────

    def _start_engine(self, input_dev: int, output_dev: int) -> None:
        """Create streams, build the engine, and start processing."""
        self._stop_engine()
        try:
            frame_ms = self._config.get("audio", "frame_ms")
            sc = self._dm.get_stream_config(input_dev, output_dev, frame_ms)

            self._engine = AudioEngine(sc, self._config)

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

        # input stream is closed by engine.stop(); just clear reference.
        self._in_stream = None

        self._device_panel.set_engine_running(False)
        self._status.setText("Engine: Stopped")
        self._status.setStyleSheet("color: #8b949e;")

    # ── graceful shutdown ─────────────────────────────────────────────

    def closeEvent(self, event) -> None:  # noqa: N802
        """Stop the engine and flush config persistence before quitting."""
        self._stop_engine()
        self._config.close()
        event.accept()
