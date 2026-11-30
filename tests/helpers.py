"""Standard test helpers for Audix backend test suites."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

from utils.config import ConfigManager
from utils.paths import bundled_root
from utils.preset_manager import PresetManager


def get_default_config_data() -> dict[str, Any]:
    """Load canonical defaults directly from config-default.json."""
    default_path = bundled_root() / "config-default.json"
    with default_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def make_test_config(
    overrides: dict[str, Any] | None = None,
    config_path: Path | None = None,
) -> ConfigManager:
    """Create a fully-initialized ConfigManager backed by config-default.json for backend tests."""
    defaults = get_default_config_data()
    if config_path is None:
        td = tempfile.mkdtemp()
        config_path = Path(td) / "config.json"

    preset_mgr = PresetManager(config_path.parent / "presets")
    settings = None
    if overrides is not None:
        from utils.config import _merge

        settings = _merge(defaults, overrides)
    return ConfigManager(defaults, config_path, preset_mgr=preset_mgr, initial_settings=settings)
