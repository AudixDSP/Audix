"""Global background hotkey management using native OS APIs decoupled from audio and UI event loops."""

from __future__ import annotations

import sys
from collections.abc import Callable
from typing import Any

from PyQt6.QtCore import QAbstractNativeEventFilter, QByteArray, QObject, pyqtSignal
from PyQt6.QtWidgets import QApplication
from PyQt6.sip import voidptr

from utils.logger import get_logger

_logger = get_logger(__name__)

_VK_MAP: dict[str, int] = {}

if sys.platform == "win32":
    import ctypes
    from ctypes import wintypes

    user32 = ctypes.windll.user32
    user32.RegisterHotKey.argtypes = [wintypes.HWND, ctypes.c_int, wintypes.UINT, wintypes.UINT]
    user32.RegisterHotKey.restype = wintypes.BOOL
    user32.UnregisterHotKey.argtypes = [wintypes.HWND, ctypes.c_int]
    user32.UnregisterHotKey.restype = wintypes.BOOL

    # Virtual-Key codes mapping
    _VK_MAP = {
        "backspace": 0x08,
        "tab": 0x09,
        "clear": 0x0C,
        "enter": 0x0D,
        "return": 0x0D,
        "pause": 0x13,
        "capslock": 0x14,
        "escape": 0x1B,
        "esc": 0x1B,
        "space": 0x20,
        "pageup": 0x21,
        "pagedown": 0x22,
        "end": 0x23,
        "home": 0x24,
        "left": 0x25,
        "up": 0x26,
        "right": 0x27,
        "down": 0x28,
        "select": 0x29,
        "print": 0x2A,
        "printscreen": 0x2C,
        "prtsc": 0x2C,
        "insert": 0x2D,
        "delete": 0x2E,
        "del": 0x2E,
        "help": 0x2F,
        "f1": 0x70,
        "f2": 0x71,
        "f3": 0x72,
        "f4": 0x73,
        "f5": 0x74,
        "f6": 0x75,
        "f7": 0x76,
        "f8": 0x77,
        "f9": 0x78,
        "f10": 0x79,
        "f11": 0x7A,
        "f12": 0x7B,
        "-": 0xBD,
        "=": 0xBB,
        "[": 0xDB,
        "]": 0xDD,
        "\\": 0xDC,
        ";": 0xBA,
        "'": 0xDE,
        ",": 0xBC,
        ".": 0xBE,
        "/": 0xBF,
        "`": 0xC0,
    }

    _MOD_ALT = 0x0001
    _MOD_CONTROL = 0x0002
    _MOD_SHIFT = 0x0004
    _MOD_WIN = 0x0008
    _MOD_NOREPEAT = 0x4000
    _WM_HOTKEY = 0x0312
else:
    user32 = None
    wintypes: Any = None
    _MOD_ALT = 0x0001
    _MOD_CONTROL = 0x0002
    _MOD_SHIFT = 0x0004
    _MOD_WIN = 0x0008
    _MOD_NOREPEAT = 0x4000
    _WM_HOTKEY = 0x0312


class _WindowsHotkeyEventFilter(QAbstractNativeEventFilter):
    """Event filter intercepting native Windows WM_HOTKEY messages on the Qt application event loop."""

    def __init__(self, callback: Callable[[int], bool]) -> None:
        super().__init__()
        self._callback = callback

    def nativeEventFilter(self, eventType: QByteArray | bytes | bytearray | memoryview, message: voidptr | None) -> tuple[bool, voidptr]:  # noqa: N802
        if sys.platform == "win32" and wintypes is not None and message is not None and eventType in (b"windows_generic_MSG", "windows_generic_MSG"):
            try:
                msg = wintypes.MSG.from_address(int(message))
                if msg.message == _WM_HOTKEY:
                    hotkey_id = int(msg.wParam)
                    if self._callback(hotkey_id):
                        return True, voidptr(0)
            except Exception as exc:
                _logger.debug("Error processing native Windows hotkey event: %s", exc)
        return False, voidptr(0)


class HotkeyManager(QObject):
    """Listens for global OS-level hotkeys via native RegisterHotKey API and QAbstractNativeEventFilter."""

    hotkey_triggered = pyqtSignal()
    _HOTKEY_ID = 0xBEEF

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._logger = get_logger(__name__)
        self._current_hotkey: str | None = None
        self._is_registered = False
        self._native_filter: _WindowsHotkeyEventFilter | None = None

        if sys.platform == "win32":
            self._native_filter = _WindowsHotkeyEventFilter(self._on_native_hotkey)
            app = QApplication.instance()
            if app is not None:
                app.installNativeEventFilter(self._native_filter)

    def _parse_hotkey(self, hotkey_str: str) -> tuple[int, int] | None:
        """Parse hotkey string (e.g. 'ctrl+shift+alt+m') into (modifiers, vk_code)."""
        parts = [p.strip().lower() for p in hotkey_str.split("+") if p.strip()]
        if not parts:
            return None

        mods = _MOD_NOREPEAT
        key_code = None

        for part in parts:
            if part in ("ctrl", "control"):
                mods |= _MOD_CONTROL
            elif part == "alt":
                mods |= _MOD_ALT
            elif part == "shift":
                mods |= _MOD_SHIFT
            elif part in ("win", "windows", "super"):
                mods |= _MOD_WIN
            elif part in _VK_MAP:
                key_code = _VK_MAP[part]
            elif len(part) == 1 and part.isascii() and part.isalnum():
                # Alphanumeric character (ASCII code = Virtual Key code for A-Z, 0-9)
                key_code = ord(part.upper())
            else:
                self._logger.warning(f"Unrecognized key token in hotkey string: '{part}'")
                return None

        if key_code is None:
            return None

        return mods, key_code

    def register_hotkey(self, hotkey_str: str) -> bool:
        """Register or replace a global hotkey string (e.g. 'ctrl+shift+alt+m')."""
        self.unregister_hotkey()

        if not hotkey_str or not hotkey_str.strip():
            return True

        if sys.platform != "win32" or user32 is None:
            self._logger.warning("Native global hotkeys are currently implemented for Windows.")
            return False

        normalized = hotkey_str.strip().lower()
        parsed = self._parse_hotkey(normalized)
        if parsed is None:
            self._logger.error(f"Failed to parse hotkey combination: '{hotkey_str}'")
            return False

        mods, vk = parsed
        try:
            # Register hotkey at system level without any keyboard hooks
            success = user32.RegisterHotKey(None, self._HOTKEY_ID, mods, vk)
            if success:
                self._is_registered = True
                self._current_hotkey = normalized
                return True
            else:
                self._logger.error(f"RegisterHotKey returned 0 for '{hotkey_str}'. Key combination may already be reserved.")
                return False
        except Exception as exc:
            self._logger.error(f"Failed to register global hotkey '{hotkey_str}': {exc}")
            return False

    def unregister_hotkey(self) -> None:
        """Remove the currently registered global hotkey."""
        if self._is_registered and sys.platform == "win32" and user32 is not None:
            try:
                user32.UnregisterHotKey(None, self._HOTKEY_ID)
            except Exception as exc:
                self._logger.debug(f"Error unregistering native hotkey: {exc}")
            self._is_registered = False

        self._current_hotkey = None

    def _on_native_hotkey(self, hotkey_id: int) -> bool:
        """Callback invoked when WM_HOTKEY message matches."""
        if hotkey_id == self._HOTKEY_ID:
            self.hotkey_triggered.emit()
            return True
        return False

    @property
    def current_hotkey(self) -> str | None:
        return self._current_hotkey

    def close(self) -> None:
        """Unregister all hotkeys and clean up native filters on application shutdown."""
        self.unregister_hotkey()
        if self._native_filter is not None:
            app = QApplication.instance()
            if app is not None:
                try:
                    app.removeNativeEventFilter(self._native_filter)
                except Exception as exc:
                    _logger.debug("Failed removing native event filter: %s", exc)
            self._native_filter = None
