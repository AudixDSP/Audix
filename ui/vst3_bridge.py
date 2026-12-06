"""Thread-safe bridge: marshals callbacks to the Qt main thread."""

from __future__ import annotations

from typing import Any

from PyQt6.QtCore import QObject, pyqtSignal

from utils.logger import get_logger


class VST3Bridge(QObject):
    """Thread-safe bridge that marshals execution to the Qt main thread."""

    execute_on_main = pyqtSignal(object)

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.execute_on_main.connect(self._run_on_main)

    def _run_on_main(self, fn: Any) -> None:
        try:
            fn()
        except Exception as exc:
            logger = get_logger("ui.vst3_bridge")
            logger.error("Error executing callback on main Qt thread: %s", exc, exc_info=True)
