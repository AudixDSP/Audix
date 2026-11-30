"""Centralized platform path resolution and atomic file persistence utilities."""

from __future__ import annotations

import json
import os
import sys
import time
from functools import lru_cache
from pathlib import Path


def bundled_root() -> Path:
    """Return the source root, or PyInstaller's unpacked resource directory."""
    if getattr(sys, "frozen", False):
        return Path(getattr(sys, "_MEIPASS", Path(sys.executable).parent))
    return Path(__file__).resolve().parents[1]


@lru_cache(maxsize=1)
def get_application_name() -> str:
    """Retrieve application name strictly from bundled config-default.json."""
    default_cfg = bundled_root() / "config-default.json"
    with default_cfg.open("r", encoding="utf-8") as f:
        data = json.load(f)
    return str(data["application"]["name"])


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


def user_config_path(application_name: str | None = None) -> Path:
    """Resolve the writable user configuration file location (side-effect free)."""
    if application_name is not None:
        return _user_data_base() / application_name / "config.json"
    return app_data_dir() / "config.json"


def user_ir_dir() -> Path:
    """Return the user-writable IR profiles directory (side-effect free)."""
    return app_data_dir() / "ir_profiles"


def user_vst3_dir() -> Path:
    """Return the user-writable VST3 plugins directory (side-effect free)."""
    return app_data_dir() / "vst3"


def numba_cache_dir() -> Path:
    """Return the user-writable Numba JIT cache directory (side-effect free)."""
    return app_data_dir() / "numba_cache"


def user_presets_dir() -> Path:
    """Return the user-writable preset profiles directory (side-effect free)."""
    return app_data_dir() / "presets"


def user_logs_dir() -> Path:
    """Return the user-writable application logs directory (side-effect free)."""
    return app_data_dir() / "logs"


def user_voiceprints_dir() -> Path:
    """Return the user-writable speaker voiceprints directory (side-effect free)."""
    return app_data_dir() / "voiceprints"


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


def ensure_app_data_dir() -> Path:
    """Explicitly create user application data directory."""
    return ensure_dir(app_data_dir())


def ensure_user_ir_dir() -> Path:
    """Explicitly create user IR profiles directory."""
    return ensure_dir(user_ir_dir())


def ensure_user_vst3_dir() -> Path:
    """Explicitly create user VST3 directory."""
    return ensure_dir(user_vst3_dir())


def ensure_user_logs_dir() -> Path:
    """Explicitly create user logs directory."""
    return ensure_dir(user_logs_dir())


def ensure_numba_cache_dir() -> Path:
    """Explicitly create user Numba cache directory."""
    return ensure_dir(numba_cache_dir())


def ensure_user_presets_dir() -> Path:
    """Explicitly create user presets directory."""
    return ensure_dir(user_presets_dir())


def ensure_user_voiceprints_dir() -> Path:
    """Explicitly create user voiceprints directory."""
    return ensure_dir(user_voiceprints_dir())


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
