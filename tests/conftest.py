"""Pytest shared fixtures and runtime environment isolation for Audix test suite."""

from __future__ import annotations

import contextlib
import os
from pathlib import Path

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
