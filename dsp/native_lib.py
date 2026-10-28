"""Unified native library resolution and loader with explicit diagnostic paths."""
from __future__ import annotations

import ctypes
import os
from pathlib import Path
import platform
from typing import Dict

from utils.paths import bundled_root

# Canonical library mapping: (lib_name) -> (win_file, mac_file, linux_file)
_LIBRARY_TABLE: Dict[str, tuple[str, str, str]] = {
    "rnnoise": ("rnnoise.dll", "librnnoise.dylib", "librnnoise.so"),
    "df": ("df.dll", "libdf.dylib", "libdf.so"),
    "deepfilter": ("df.dll", "libdf.dylib", "libdf.so"),
    "webrtc_audio_processing": (
        "webrtc_audio_processing.dll",
        "libwebrtc_audio_processing.dylib",
        "libwebrtc_audio_processing.so",
    ),
}


def get_native_library_path(name: str) -> Path:
    """Resolve the platform-specific filesystem path for a canonical native library.

    Raises:
        ValueError: If the library name is unrecognized.
        RuntimeError: If the operating system is unsupported.
    """
    key = name.lower()
    if key not in _LIBRARY_TABLE:
        raise ValueError(
            f"Unknown native library '{name}'. Known libraries: {list(_LIBRARY_TABLE.keys())}"
        )

    win_file, mac_file, linux_file = _LIBRARY_TABLE[key]
    system = platform.system().lower()
    arch = platform.machine().lower()

    if system == "windows":
        rel_path = Path("bin") / "win_x64" / win_file
    elif system == "darwin":
        rel_path = Path("bin") / "mac" / mac_file
    elif system == "linux":
        is_arm = arch in ("aarch64", "arm64", "armv8l") or "arm" in arch
        arch_dir = "arm64" if is_arm else "x64"
        rel_path = Path("bin") / "linux" / arch_dir / linux_file
    else:
        raise RuntimeError(f"Unsupported operating system '{system}' for native library '{name}'.")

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
