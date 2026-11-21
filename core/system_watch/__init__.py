"""Centralized, application-wide system watch service."""

from __future__ import annotations

from core.system_watch.diff import compute_changeset
from core.system_watch.platform import (
    NullWakeHintProvider,
    PlatformWakeHintProvider,
    create_platform_wake_hint_provider,
)
from core.system_watch.service import SystemWatchService
from core.system_watch.types import (
    WATCHER_AUDIO_DEVICES,
    WATCHER_AUDIO_SESSIONS,
    AudioDeviceItem,
    AudioSessionItem,
    ChangeSet,
    Subscription,
)
from core.system_watch.watcher import Watcher
from core.system_watch.watchers.devices import AudioDevicesWatcher
from core.system_watch.watchers.sessions import AudioSessionsWatcher

__all__ = [
    "SystemWatchService",
    "Watcher",
    "ChangeSet",
    "Subscription",
    "AudioDeviceItem",
    "AudioSessionItem",
    "WATCHER_AUDIO_DEVICES",
    "WATCHER_AUDIO_SESSIONS",
    "AudioDevicesWatcher",
    "AudioSessionsWatcher",
    "PlatformWakeHintProvider",
    "NullWakeHintProvider",
    "create_platform_wake_hint_provider",
    "compute_changeset",
]
