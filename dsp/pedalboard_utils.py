"""Shared thread-safe Pedalboard loader and asset name sanitization helpers."""

from __future__ import annotations

import re
import threading
from typing import Any

from utils.logger import get_logger

_logger = get_logger(__name__)
_PEDALBOARD_LOCK = threading.Lock()
_PEDALBOARD_MODULE: Any = None


def get_pedalboard() -> Any:
    """Lazily import and cache the pedalboard module in a thread-safe manner."""
    global _PEDALBOARD_MODULE
    if _PEDALBOARD_MODULE is not None:
        return _PEDALBOARD_MODULE
    with _PEDALBOARD_LOCK:
        if _PEDALBOARD_MODULE is not None:
            return _PEDALBOARD_MODULE
        try:
            import pedalboard

            _PEDALBOARD_MODULE = pedalboard
        except Exception as exc:
            _logger.debug("Pedalboard unavailable: %s", exc)
            return None
        return _PEDALBOARD_MODULE


def sanitize_asset_name(name: str, default: str = "unnamed") -> str:
    """Sanitize a filename stem for safe cross-platform asset storage."""
    clean = re.sub(r'[\\/*?:"<>|]', "", name)
    clean = re.sub(r"\s+", " ", clean).strip(" .")
    return clean if clean else default
