"""Unified native library resolution and loader with explicit diagnostic paths."""
from __future__ import annotations

import ctypes
import os
from pathlib import Path

from utils.paths import bundled_root

# Canonical Windows library mapping: lib_name -> dll_filename
_LIBRARY_TABLE: dict[str, str] = {
    "rnnoise": "rnnoise.dll",
    "df": "df.dll",
    "deepfilter": "df.dll",
    "webrtc_audio_processing": "webrtc_audio_processing.dll",
}


def get_native_library_path(name: str) -> Path:
    """Resolve the Windows x64 filesystem path for a canonical native library.

    Raises:
        ValueError: If the library name is unrecognized.
    """
    key = name.lower()
    if key not in _LIBRARY_TABLE:
        raise ValueError(
            f"Unknown native library '{name}'. Known libraries: {list(_LIBRARY_TABLE.keys())}"
        )

    win_file = _LIBRARY_TABLE[key]
    rel_path = Path("bin") / "win_x64" / win_file
    return bundled_root() / rel_path


def load_native_library(name: str) -> ctypes.CDLL:
    """Load a native shared library via ctypes with explicit diagnostic validation.

    Raises:
        FileNotFoundError: If the library file is missing at the resolved path.
        OSError: If the operating system fails to load the shared library.
    """
    path = get_native_library_path(name)
    resolved_path = path.resolve()
    if not path.is_file():
        raise FileNotFoundError(
            f"Native library '{name}' not found at: {resolved_path}"
        )

    try:
        return ctypes.CDLL(os.fspath(path))
    except (OSError, Exception) as exc:
        raise OSError(
            f"Failed to load native library '{name}' from {resolved_path}: {exc}"
        ) from exc
