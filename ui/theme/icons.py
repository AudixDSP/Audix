"""Theme-aware icon and color lookup helpers for the Audix GUI."""

from __future__ import annotations

import qtawesome as qta
from PyQt6.QtGui import QIcon

from ui.theme.palettes import DARK_COLORS, get_colors
from ui.theme.stylesheets import get_current_theme, resolve_theme


def get_theme_color(token: str, theme_mode: str | None = None) -> str:
    """Return a hex color string for the requested token in the active or requested theme."""
    mode = resolve_theme(theme_mode) if theme_mode else get_current_theme()
    palette = get_colors(mode)
    return palette.get(token, DARK_COLORS.get(token, "#ffffff"))


def get_icon(name: str, color: str | None = None, theme_mode: str | None = None) -> QIcon:
    """Return a QIcon from QtAwesome styled with the appropriate theme color.

    If color is None, uses text_primary for the resolved theme.
    """
    if color is None:
        color = get_theme_color("text_primary", theme_mode=theme_mode)
    return qta.icon(name, color=color)
