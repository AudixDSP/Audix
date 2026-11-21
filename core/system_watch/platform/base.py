"""Base interface for OS-level wake hint event providers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from core.system_watch.service import SystemWatchService


class PlatformWakeHintProvider(ABC):
    """Abstract platform provider that listens for OS hardware and session events.

    Wake hints act strictly as accelerated triggers for the scheduler to take an immediate snapshot;
    correctness never depends on hints because polling runs as the safety net.
    """

    @abstractmethod
    def start(self, service: SystemWatchService) -> None:
        """Start listening for platform events and report hints to the service."""
        ...

    @abstractmethod
    def stop(self) -> None:
        """Stop listening and clean up all OS event subscriptions."""
        ...
