"""Pure dictionary merge and diff helpers shared by configuration and preset managers."""

from __future__ import annotations

import copy
from typing import Any


def merge_dicts(defaults: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    """Deep-merge overrides on top of defaults without mutating either input."""
    result = copy.deepcopy(defaults)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = merge_dicts(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def diff_dicts(defaults: dict[str, Any], current: dict[str, Any]) -> dict[str, Any]:
    """Return only keys in current whose values differ from defaults."""
    delta: dict[str, Any] = {}
    for key, value in current.items():
        if key not in defaults:
            delta[key] = copy.deepcopy(value)
        elif isinstance(value, dict) and isinstance(defaults[key], dict):
            sub = diff_dicts(defaults[key], value)
            if sub:
                delta[key] = sub
        elif value != defaults[key]:
            delta[key] = copy.deepcopy(value)
    return delta
