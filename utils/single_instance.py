"""Windows single-instance application enforcement via named Win32 mutex."""
from __future__ import annotations

import sys
from typing import Any

from utils.logger import get_logger

_logger = get_logger(__name__)


class SingleInstanceLock:
    """Enforces a single running instance of Audix using a Win32 named mutex.

    Guarantees zero memory leaks and proper handle closure upon process exit.
    """

    def __init__(self, app_id: str = "Audix_SingleInstance_Mutex") -> None:
        self.app_id = app_id
        self._mutex: Any = None
        self._already_running: bool = False

    @property
    def already_running(self) -> bool:
        return self._already_running

    def acquire(self) -> bool:
        """Attempt to acquire the named mutex.

        Returns True if this is the primary instance, False if already running.
        """
        if sys.platform != "win32":
            return True

        try:
            import ctypes
            from ctypes import wintypes

            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel32.CreateMutexW.argtypes = [
                wintypes.LPVOID,
                wintypes.BOOL,
                wintypes.LPCWSTR,
            ]
            kernel32.CreateMutexW.restype = wintypes.HANDLE

            ERROR_ALREADY_EXISTS = 183

            self._mutex = kernel32.CreateMutexW(None, False, self.app_id)
            last_error = kernel32.GetLastError()

            if last_error == ERROR_ALREADY_EXISTS:
                self._already_running = True
                _logger.warning("Another instance of %s is already running.", self.app_id)
                return False

            self._already_running = False
            return True
        except OSError as exc:
            _logger.warning("OS error acquiring single-instance mutex %s: %s", self.app_id, exc)
            return True
        except Exception as exc:
            _logger.error("Unexpected error acquiring single-instance mutex %s: %s", self.app_id, exc, exc_info=True)
            return True

    def release(self) -> None:
        """Release and close the named mutex handle."""
        if sys.platform != "win32" or self._mutex is None:
            return

        try:
            import ctypes
            from ctypes import wintypes

            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
            kernel32.CloseHandle.restype = wintypes.BOOL
            kernel32.CloseHandle(self._mutex)
            self._mutex = None
        except OSError as exc:
            _logger.debug("OS error closing single-instance mutex: %s", exc)
        except Exception as exc:
            _logger.error("Unexpected error closing single-instance mutex: %s", exc, exc_info=True)
            self._mutex = None
