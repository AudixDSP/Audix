"""Auxiliary background audio subsystem (media player, app audio, ducking, monitoring)."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from core.auxiliary.controller import BackgroundAudioController
    from core.auxiliary.file_source import RepeatMode

_EXPORTS: dict[str, str] = {
    "BackgroundAudioController": "core.auxiliary.controller",
    "RepeatMode": "core.auxiliary.file_source",
}

__all__ = [
    "BackgroundAudioController",
    "RepeatMode",
]


def __getattr__(name: str) -> Any:
    module_name = _EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = importlib.import_module(module_name)
    value = getattr(module, name)
    globals()[name] = value
    return value
