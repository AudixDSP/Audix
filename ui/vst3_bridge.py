"""Thread-safe bridge: marshals VST3Manager callbacks to the Qt main thread."""
from __future__ import annotations

from typing import Any

from PyQt6.QtCore import QObject, pyqtSignal

from core.vst3_manager import VST3Manager
from utils.logger import get_logger


class VST3Bridge(QObject):
    """Thread-safe bridge that marshals manager callbacks to the Qt main thread."""

    rack_changed = pyqtSignal()
    load_completed = pyqtSignal(bool, str)
    execute_on_main = pyqtSignal(object)

    def __init__(self, manager: VST3Manager | None = None, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._manager = manager
        self.execute_on_main.connect(self._run_on_main)
        if manager is not None:
            self.bind_manager(manager)

    def bind_manager(self, manager: VST3Manager) -> None:
        if self._manager is not None and self._manager is not manager:
            self._manager.unsubscribe_changes(self._on_rack_changed)
        self._manager = manager
        manager.subscribe_changes(self._on_rack_changed)
        manager.set_main_thread_runner(lambda fn: self.execute_on_main.emit(fn))

    def _on_rack_changed(self) -> None:
        self.rack_changed.emit()

    def _run_on_main(self, fn: Any) -> None:
        try:
            fn()
        except Exception as exc:
            logger = get_logger("ui.vst3_bridge")
            logger.error("Error executing callback on main Qt thread: %s", exc, exc_info=True)
