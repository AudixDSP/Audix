"""Dark and Light mode QSS stylesheets and theme manager for the Audix GUI."""

from __future__ import annotations

from ui.theme.icons import get_icon, get_theme_color
from ui.theme.palettes import (
    DARK_COLORS,
    LIGHT_COLORS,
    THEME_AUTO,
    THEME_DARK,
    THEME_LIGHT,
    get_colors,
)
from ui.theme.stylesheets import (
    DARK_STYLESHEET,
    LIGHT_STYLESHEET,
    apply_theme,
    get_current_theme,
    get_stylesheet,
    is_focus_indicator_enabled,
    is_system_dark,
    resolve_theme,
)

__all__ = [
    "DARK_COLORS",
    "DARK_STYLESHEET",
    "LIGHT_COLORS",
    "LIGHT_STYLESHEET",
    "THEME_AUTO",
    "THEME_DARK",
    "THEME_LIGHT",
    "apply_theme",
    "get_colors",
    "get_current_theme",
    "get_icon",
    "get_stylesheet",
    "get_theme_color",
    "is_focus_indicator_enabled",
    "is_system_dark",
    "resolve_theme",
]
