"""Thread-safe bridge: marshals callbacks to the Qt main thread."""

from __future__ import annotations

from typing import Any

from PyQt6.QtCore import QObject, pyqtSignal

from dsp.filters.vst3 import VST3Manager
from utils.logger import get_logger


class VST3Bridge(QObject):
    """Thread-safe bridge that marshals execution to the Qt main thread."""

    execute_on_main = pyqtSignal(object)

    def __init__(self, manager: VST3Manager | None = None, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._manager = manager
        self.execute_on_main.connect(self._run_on_main)
        if manager is not None:
            self.bind_manager(manager)

    def bind_manager(self, manager: VST3Manager) -> None:
        self._manager = manager
        manager.set_main_thread_runner(lambda fn: self.execute_on_main.emit(fn))

    @property
    def vst3_manager(self) -> VST3Manager | None:
        """Return the underlying VST3Manager instance."""
        return self._manager

    @property
    def manager(self) -> VST3Manager | None:
        return self._manager

    def _run_on_main(self, fn: Any) -> None:
        try:
            fn()
        except Exception as exc:
            logger = get_logger("ui.vst3_bridge")
            logger.error("Error executing callback on main Qt thread: %s", exc, exc_info=True)
