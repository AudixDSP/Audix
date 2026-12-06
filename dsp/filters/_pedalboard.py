"""Lazy, cached Pedalboard loader shared by IR Convolution and VST3 filters."""

from __future__ import annotations

import threading
from typing import Any

_pedalboard: Any = None
_pedalboard_attempted = False
_pedalboard_lock = threading.Lock()


def get_pedalboard() -> Any:
    """Import and cache ``pedalboard`` on first use, returning None if unavailable."""
    global _pedalboard, _pedalboard_attempted
    with _pedalboard_lock:
        if not _pedalboard_attempted:
            _pedalboard_attempted = True
            try:
                import pedalboard

                _pedalboard = pedalboard
            except Exception:
                _pedalboard = None
        return _pedalboard
