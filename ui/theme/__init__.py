"""Dark and Light mode QSS stylesheets and theme manager for the Audix GUI."""

from __future__ import annotations

from ui.theme.icons import get_icon, get_theme_color, render_svg_pixmap
from ui.theme.palettes import (
    DARK_COLORS,
    LIGHT_COLORS,
    THEME_AUTO,
    THEME_DARK,
    THEME_LIGHT,
    get_colors,
)
from ui.theme.stylesheets import (
    apply_theme,
    get_current_theme,
    resolve_theme,
)

__all__ = [
    "DARK_COLORS",
    "LIGHT_COLORS",
    "THEME_AUTO",
    "THEME_DARK",
    "THEME_LIGHT",
    "apply_theme",
    "get_colors",
    "get_current_theme",
    "get_icon",
    "get_theme_color",
    "render_svg_pixmap",
    "resolve_theme",
]
