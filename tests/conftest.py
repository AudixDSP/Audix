"""Pytest shared fixtures and runtime environment isolation for Audix test suite."""

from __future__ import annotations

import contextlib
import json
import os
from collections.abc import Generator
from pathlib import Path
from typing import Any

import numpy as np
import pytest

# Ensure offscreen Qt platform before any PyQt modules are imported
os.environ["QT_QPA_PLATFORM"] = "offscreen"

# Pre-warm scipy.signal on the main thread so proctap worker threads don't trigger lazy-import race conditions
with contextlib.suppress(ImportError):
    import scipy.signal  # noqa: F401


@pytest.fixture(autouse=True)
def isolate_host_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Isolate host user directories so tests never read or write real %APPDATA% configs."""
    fake_appdata = tmp_path / "fake_appdata"
    fake_appdata.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("APPDATA", str(fake_appdata))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(fake_appdata))
    monkeypatch.setenv("HOME", str(tmp_path / "fake_home"))


@pytest.fixture
def default_config_data() -> dict[str, Any]:
    """Return parsed default configuration dict directly from config-default.json."""
    from utils.paths import bundled_root

    default_path = bundled_root() / "config-default.json"
    with default_path.open("r", encoding="utf-8") as f:
        return json.load(f)


@pytest.fixture
def test_config(tmp_path: Path, default_config_data: dict[str, Any]) -> Generator[Any]:
    """Create a fully isolated ConfigManager instance backed by a temporary file."""
    from utils.config import ConfigManager
    from utils.preset_manager import PresetManager

    config_path = tmp_path / "config.json"
    preset_mgr = PresetManager(tmp_path / "presets")
    cfg = ConfigManager(default_config_data, config_path, preset_mgr=preset_mgr)
    try:
        yield cfg
    finally:
        cfg.close()


@pytest.fixture
def sine_frame_mono() -> np.ndarray:
    """Return a 480-sample, 1 kHz sine wave at 48 kHz, float32, mono (shape: 480, 1)."""
    t = np.arange(480, dtype=np.float32) / 48000.0
    signal = 0.5 * np.sin(2.0 * np.pi * 1000.0 * t, dtype=np.float32)
    return signal.reshape(480, 1)


@pytest.fixture
def sine_frame_stereo() -> np.ndarray:
    """Return a 480-sample, 1 kHz sine wave at 48 kHz, float32, stereo (shape: 480, 2)."""
    t = np.arange(480, dtype=np.float32) / 48000.0
    signal = 0.5 * np.sin(2.0 * np.pi * 1000.0 * t, dtype=np.float32)
    stereo = np.column_stack((signal, signal))
    return stereo.astype(np.float32)


@pytest.fixture
def silent_frame_mono() -> np.ndarray:
    """Return a 480-sample silence frame, mono (shape: 480, 1)."""
    return np.zeros((480, 1), dtype=np.float32)


@pytest.fixture
def silent_frame_stereo() -> np.ndarray:
    """Return a 480-sample silence frame, stereo (shape: 480, 2)."""
    return np.zeros((480, 2), dtype=np.float32)
