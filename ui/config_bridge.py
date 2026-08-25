"""Thread-safe bridge between ConfigManager and Qt GUI widgets.

ConfigManager.subscribe() listeners may fire from ANY thread (the caller of
``config.set()``).  This bridge converts those callbacks into **queued**
Qt signals so that every connected slot executes on the main GUI thread,
preserving Qt's single-threaded widget-update invariant.
"""
from __future__ import annotations

from typing import Any

from PyQt6.QtCore import QObject, pyqtSignal

from utils.config import ConfigManager


class ConfigBridge(QObject):
    """Translates ConfigManager notifications into Qt-safe signals.

    *Usage in widgets*::

        bridge.config_changed.connect(self._on_config_changed)      # read
        bridge.set("dsp.highpass.cutoff_hz", 120.0)                  # write
    """

    # Emitted on every ``ConfigManager.set()`` or ``factory_reset()``.
    # ``path`` is the dot-delimited key (empty string ``""`` on full reset).
    config_changed = pyqtSignal(str, object)

    def __init__(self, config: ConfigManager, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._config = config
        config.subscribe(self._on_config_change)

    # -- listener (may fire from ANY thread) --------------------------------

    def _on_config_change(self, path: str, value: Any) -> None:
        """ConfigManager listener → emits a **queued** Qt signal."""
        self.config_changed.emit(path, value)

    # -- convenience wrappers (call from GUI thread) ------------------------

    def set(self, path: str, value: Any) -> None:
        """Dispatch a configuration mutation via ``ConfigManager.set()``."""
        self._config.set(path, value)

    def get(self, *path: str, default: Any = None) -> Any:
        """Read a configuration value via ``ConfigManager.get()`` with optional fallback."""
        try:
            return self._config.get(*path)
        except (KeyError, TypeError, IndexError):
            return default
