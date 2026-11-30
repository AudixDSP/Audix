"""Auxiliary background audio subsystem (media player, app audio, ducking, monitoring)."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from core.auxiliary.app_source import AppAudioSource, AppCaptureChannel
    from core.auxiliary.audio_source import AudioSource
    from core.auxiliary.controller import BackgroundAudioController
    from core.auxiliary.ducking import DuckingProcessor
    from core.auxiliary.file_source import FileAudioSource, LoadedTrackAudio, PlaylistItem, RepeatMode
    from core.auxiliary.media_monitor import MediaMonitor
    from core.auxiliary.process_discovery import (
        AudioProcessInfo,
        enumerate_audio_processes,
        is_app_audio_supported,
    )

_EXPORTS: dict[str, str] = {
    "AppAudioSource": "core.auxiliary.app_source",
    "AppCaptureChannel": "core.auxiliary.app_source",
    "AudioProcessInfo": "core.auxiliary.process_discovery",
    "AudioSource": "core.auxiliary.audio_source",
    "BackgroundAudioController": "core.auxiliary.controller",
    "DuckingProcessor": "core.auxiliary.ducking",
    "FileAudioSource": "core.auxiliary.file_source",
    "LoadedTrackAudio": "core.auxiliary.file_source",
    "MediaMonitor": "core.auxiliary.media_monitor",
    "PlaylistItem": "core.auxiliary.file_source",
    "RepeatMode": "core.auxiliary.file_source",
    "enumerate_audio_processes": "core.auxiliary.process_discovery",
    "is_app_audio_supported": "core.auxiliary.process_discovery",
}

__all__ = [
    "AppAudioSource",
    "AppCaptureChannel",
    "AudioProcessInfo",
    "AudioSource",
    "BackgroundAudioController",
    "DuckingProcessor",
    "FileAudioSource",
    "LoadedTrackAudio",
    "MediaMonitor",
    "PlaylistItem",
    "RepeatMode",
    "enumerate_audio_processes",
    "is_app_audio_supported",
]


def __getattr__(name: str) -> Any:
    module_name = _EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = importlib.import_module(module_name)
    value = getattr(module, name)
    globals()[name] = value
    return value
