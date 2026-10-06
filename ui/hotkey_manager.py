"""Global background hotkey management decoupled from audio and UI event loops."""
from __future__ import annotations

from typing import Callable
from PyQt6.QtCore import QObject, pyqtSignal

from utils.logger import get_logger

try:
    import keyboard
except ImportError:
    keyboard = None


class HotkeyManager(QObject):
    """Listens for global OS-level hotkeys in a non-blocking background thread
    and dispatches Qt signals to the main GUI thread.
    """

    hotkey_triggered = pyqtSignal()

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._logger = get_logger(__name__)
        self._current_hotkey: str | None = None
        self._hotkey_hook = None

    def register_hotkey(self, hotkey_str: str) -> bool:
        """Register or replace a global hotkey string (e.g. 'ctrl+shift+alt+m')."""
        self.unregister_hotkey()

        if not hotkey_str or not hotkey_str.strip():
            return True

        if keyboard is None:
            self._logger.warning("Keyboard library is not available for global hotkeys.")
            return False

        normalized = hotkey_str.strip().lower()
        try:
            # keyboard.add_hotkey spawns a background listener thread.
            self._hotkey_hook = keyboard.add_hotkey(
                normalized,
                self._on_hotkey_pressed,
                suppress=False,
                trigger_on_release=False,
            )
            self._current_hotkey = normalized
            self._logger.info(f"Registered global hotkey: {normalized}")
            return True
        except Exception as exc:
            self._logger.error(f"Failed to register global hotkey '{hotkey_str}': {exc}")
            self._current_hotkey = None
            self._hotkey_hook = None
            return False

    def unregister_hotkey(self) -> None:
        """Remove the currently registered global hotkey."""
        if self._hotkey_hook is not None and keyboard is not None:
            try:
                keyboard.remove_hotkey(self._hotkey_hook)
            except Exception as exc:
                self._logger.debug(f"Error unregistering hotkey hook: {exc}")
            self._hotkey_hook = None

        if self._current_hotkey is not None and keyboard is not None:
            try:
                keyboard.remove_hotkey(self._current_hotkey)
            except Exception:
                pass
            self._current_hotkey = None

    def _on_hotkey_pressed(self) -> None:
        """Callback invoked on keyboard library worker thread → emits Qt signal."""
        self.hotkey_triggered.emit()

    @property
    def current_hotkey(self) -> str | None:
        return self._current_hotkey

    def close(self) -> None:
        """Unregister all hotkeys on application shutdown."""
        self.unregister_hotkey()
