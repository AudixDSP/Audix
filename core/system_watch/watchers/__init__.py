"""Built-in concrete system watchers."""

from __future__ import annotations

from core.system_watch.watchers.devices import AudioDevicesWatcher
from core.system_watch.watchers.sessions import AudioSessionsWatcher

__all__ = [
    "AudioDevicesWatcher",
    "AudioSessionsWatcher",
]
