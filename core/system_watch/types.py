"""Strongly-typed data structures, change sets, and handles for system watch monitoring."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Generic, Mapping, TypeVar

T = TypeVar("T")

WATCHER_AUDIO_DEVICES = "audio_devices"
WATCHER_AUDIO_SESSIONS = "audio_sessions"


@dataclass(frozen=True)
class AudioDeviceItem:
    """Immutable record representing a physical or virtual audio endpoint."""

    id: str
    name: str
    is_input: bool
    is_output: bool
    is_loopback: bool = False
    is_default_input: bool = False
    is_default_output: bool = False
    channels: int = 2
    state: str = "active"  # "active", "disabled", "unplugged", "not_present"
    portaudio_index: int | None = None


@dataclass(frozen=True)
class AudioSessionItem:
    """Immutable record representing an active application audio session."""

    process_name: str
    display_name: str
    root_pid: int
    exe_path: str


@dataclass(frozen=True)
class ChangeSet(Generic[T]):
    """Generic diff result comparing previous and current snapshots."""

    added: Mapping[str, T] = field(default_factory=dict)
    removed: Mapping[str, T] = field(default_factory=dict)
    updated: Mapping[str, tuple[T, T]] = field(default_factory=dict)  # (old_item, new_item)
    current: Mapping[str, T] = field(default_factory=dict)

    @property
    def has_changes(self) -> bool:
        """Return True if any items were added, removed, or updated."""
        return bool(self.added or self.removed or self.updated)


class Subscription:
    """Handle representing an active watcher subscription.

    Supports explicit unsubscribe and the context manager protocol.
    """

    def __init__(self, key: str, unsubscribe_fn: Callable[[], None]) -> None:
        self._key = key
        self._unsubscribe_fn = unsubscribe_fn
        self._active = True

    @property
    def key(self) -> str:
        """The watcher key this subscription belongs to."""
        return self._key

    @property
    def active(self) -> bool:
        """True if the subscription has not been unsubscribed."""
        return self._active

    def unsubscribe(self) -> None:
        """Terminate the subscription and stop receiving updates."""
        if self._active:
            self._active = False
            self._unsubscribe_fn()

    def __enter__(self) -> Subscription:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.unsubscribe()
