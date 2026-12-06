"""Windows COM initialization helper ensuring consistent Multi-Threaded Apartment (MTA) threading model."""

from __future__ import annotations

import sys
import threading

from utils.logger import get_logger

_logger = get_logger(__name__)

_thread_local = threading.local()

RPC_E_CHANGED_MODE = -2147417850  # 0x80010106
_RPC_CHANGED_MODE_CODES = (RPC_E_CHANGED_MODE, 0x80010106)


def init_mta_com() -> bool:
    """Initialize COM on the calling thread as Multi-Threaded Apartment (MTA).

    Invariants:
    - Runs comtypes.CoInitializeEx(comtypes.COINIT_MULTITHREADED) once per thread.
    - Idempotent: tolerates RPC_E_CHANGED_MODE if COM was already initialized on this thread.
    - Never calls CoUninitialize per poll/query, keeping COM alive for the thread lifetime
      and preventing premature teardown while COM references may still exist.
    - No-op on non-Windows platforms.
    """
    if sys.platform != "win32":
        return False

    if getattr(_thread_local, "com_initialized", False):
        return True

    try:
        import comtypes

        try:
            comtypes.CoInitializeEx(comtypes.COINIT_MULTITHREADED)
            _thread_local.com_initialized = True
            return True
        except OSError as exc:
            winerror = getattr(exc, "winerror", None)
            if winerror in _RPC_CHANGED_MODE_CODES:
                # COM already initialized in a different mode on this thread; tolerate
                _thread_local.com_initialized = True
                return True
            _logger.warning("CoInitializeEx failed: %s", exc)
            return False
    except Exception as exc:
        _logger.warning("Failed importing or initializing comtypes MTA COM: %s", exc)
        return False
