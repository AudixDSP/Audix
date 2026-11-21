"""Watcher interface for system state observation."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Generic, Mapping, TypeVar

T = TypeVar("T")


class Watcher(ABC, Generic[T]):
    """Abstract watcher producing immutable snapshots of system state.

    Snapshots are always executed off the UI, audio-callback, and mixer threads.
    Blocking operations (e.g. OS COM queries, device enumeration) are permitted inside snapshot().
    """

    @property
    @abstractmethod
    def key(self) -> str:
        """Unique identifier key for this watcher (e.g. 'audio_devices')."""
        ...

    @property
    @abstractmethod
    def base_poll_interval(self) -> float:
        """Base polling interval in seconds used as the safety net schedule."""
        ...

    @abstractmethod
    def snapshot(self) -> Mapping[str, T]:
        """Produce an immutable mapping of stable_id -> frozen-dataclass items.

        Must be thread-safe and safe to execute on the background scheduler thread.
        """
        ...
