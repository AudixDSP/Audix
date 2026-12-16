"""Centralized platform path resolution and atomic file persistence utilities."""

from __future__ import annotations

import copy
import json
import os
import sys
import time
from functools import lru_cache
from pathlib import Path
from typing import Any


def bundled_root() -> Path:
    """Return the source root, or PyInstaller's unpacked resource directory."""
    if getattr(sys, "frozen", False):
        return Path(getattr(sys, "_MEIPASS", Path(sys.executable).parent))
    return Path(__file__).resolve().parents[1]


@lru_cache(maxsize=1)
def _load_default_config_cached() -> dict[str, Any]:
    default_cfg = bundled_root() / "config-default.json"
    with default_cfg.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Default configuration must be a JSON object: {default_cfg}")
    return data


def load_default_config() -> dict[str, Any]:
    """Load and return a fresh deep copy of bundled config-default.json."""
    return copy.deepcopy(_load_default_config_cached())


@lru_cache(maxsize=1)
def get_application_name() -> str:
    """Retrieve application name strictly from bundled config-default.json."""
    return str(_load_default_config_cached()["application"]["name"])


def _user_data_base() -> Path:
    """Return the platform-specific base directory for user application data."""
    if sys.platform == "win32":
        return Path(os.environ.get("APPDATA") or (Path.home() / "AppData" / "Roaming"))
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support"
    return Path(os.environ.get("XDG_CONFIG_HOME") or (Path.home() / ".config"))


def app_data_dir() -> Path:
    """Return the platform-specific user application data directory (side-effect free)."""
    return _user_data_base() / get_application_name()


def user_config_path(application_name: str) -> Path:
    """Resolve the writable user configuration file location (side-effect free)."""
    return _user_data_base() / application_name / "config.json"


def user_ir_dir() -> Path:
    """Return the user-writable IR profiles directory (side-effect free)."""
    return app_data_dir() / "ir_profiles"


def user_vst3_dir() -> Path:
    """Return the user-writable VST3 plugins directory (side-effect free)."""
    return app_data_dir() / "vst3"


def numba_cache_dir() -> Path:
    """Return the user-writable Numba JIT cache directory (side-effect free)."""
    return app_data_dir() / "numba_cache"


def user_logs_dir() -> Path:
    """Return the user-writable application logs directory (side-effect free)."""
    return app_data_dir() / "logs"


def user_voiceprints_dir() -> Path:
    """Return the user-writable speaker voiceprints directory (side-effect free)."""
    return app_data_dir() / "voiceprints"


def user_models_dir() -> Path:
    """Return the user-writable DSP models directory (side-effect free)."""
    return app_data_dir() / "models"


def bundled_ir_dir() -> Path:
    """Return the read-only bundled IR profiles directory (side-effect free)."""
    return bundled_root() / "assets" / "ir_profiles"


def bundled_vst3_dir() -> Path:
    """Return the read-only bundled VST3 plugins directory (side-effect free)."""
    return bundled_root() / "assets" / "vst3"


def ensure_dir(path: Path) -> Path:
    """Explicitly create directory with parent hierarchy if it does not exist."""
    path.mkdir(parents=True, exist_ok=True)
    return path


def atomic_replace(source: Path, destination: Path, max_attempts: int = 4, retry_delay_s: float = 0.02) -> None:
    """Atomically replace destination with source, retrying on transient Windows PermissionErrors."""
    ensure_dir(destination.parent)
    for attempt in range(max_attempts):
        try:
            source.replace(destination)
            return
        except PermissionError:
            if attempt < max_attempts - 1:
                time.sleep(retry_delay_s * (attempt + 1))
            else:
                raise


def bundled_models_dir() -> Path:
    """Return the bundled DSP model assets directory."""
    return bundled_root() / "assets" / "models"


def bundled_icons_dir() -> Path:
    """Return the read-only bundled application icons directory (side-effect free)."""
    return bundled_root() / "assets" / "icons"


def app_logo_svg_path() -> Path:
    """Return the path to the primary vector application logo SVG."""
    return bundled_icons_dir() / "audix_logo.svg"


def app_icon_ico_path() -> Path:
    """Return the path to the multi-resolution Windows application ICO."""
    return bundled_icons_dir() / "app_icon.ico"
