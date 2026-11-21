"""Platform wake hint providers for OS event notifications."""

from __future__ import annotations

import sys

from core.system_watch.platform.base import PlatformWakeHintProvider
from core.system_watch.platform.com import init_mta_com
from core.system_watch.platform.null import NullWakeHintProvider
from utils.logger import get_logger

_logger = get_logger(__name__)


def create_platform_wake_hint_provider() -> PlatformWakeHintProvider:
    """Factory creating the appropriate OS wake hint provider."""
    if sys.platform == "win32":
        try:
            from core.system_watch.platform.windows import WindowsWakeHintProvider

            return WindowsWakeHintProvider()
        except Exception as exc:
            _logger.debug("Failed loading WindowsWakeHintProvider, falling back to Null: %s", exc)
    return NullWakeHintProvider()


__all__ = [
    "PlatformWakeHintProvider",
    "NullWakeHintProvider",
    "create_platform_wake_hint_provider",
    "init_mta_com",
]
