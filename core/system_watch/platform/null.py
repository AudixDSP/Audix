"""Null/no-op platform wake hint provider for non-Windows or headless environments."""

from __future__ import annotations

from typing import TYPE_CHECKING

from core.system_watch.platform.base import PlatformWakeHintProvider

if TYPE_CHECKING:
    from core.system_watch.service import SystemWatchService


class NullWakeHintProvider(PlatformWakeHintProvider):
    """No-op provider when native platform notifications are unavailable or unsupported."""

    def start(self, service: SystemWatchService) -> None:
        pass

    def stop(self) -> None:
        pass
