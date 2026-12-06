"""QSS stylesheet templates, theme resolution, and application helpers."""

from __future__ import annotations

from pathlib import Path

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QFont, QGuiApplication
from PyQt6.QtWidgets import QApplication

from ui.theme.palettes import (
    DARK_COLORS,
    LIGHT_COLORS,
    THEME_AUTO,
    THEME_DARK,
    THEME_LIGHT,
)

_CURRENT_THEME: str = THEME_DARK

_TEMPLATE_PATH: Path = Path(__file__).parent / "template.qss"


def _render_template(template: str, palette: dict[str, str]) -> str:
    """Render a QSS template string by substituting @token@ placeholders."""
    rendered = template
    for token, value in palette.items():
        rendered = rendered.replace(f"@{token}@", value)
    return rendered


# ---------------------------------------------------------------------------
# Unified Base Template
# ---------------------------------------------------------------------------

_BASE_STYLESHEET_TEMPLATE: str = _TEMPLATE_PATH.read_text(encoding="utf-8")

# ---------------------------------------------------------------------------
# Rendered Stylesheets
# ---------------------------------------------------------------------------

DARK_STYLESHEET: str = _render_template(_BASE_STYLESHEET_TEMPLATE, DARK_COLORS)
LIGHT_STYLESHEET: str = _render_template(_BASE_STYLESHEET_TEMPLATE, LIGHT_COLORS)


# ---------------------------------------------------------------------------
# Theme Resolution & Application
# ---------------------------------------------------------------------------


def is_system_dark() -> bool:
    """Detect whether the host operating system is in Dark mode."""
    app = QGuiApplication.instance()
    if isinstance(app, QGuiApplication):
        hints = app.styleHints()
        if hints is not None:
            return hints.colorScheme() == Qt.ColorScheme.Dark
    return True


def resolve_theme(theme_mode: str = THEME_AUTO) -> str:
    """Resolve 'auto' to 'dark' or 'light' based on the system color scheme."""
    mode = str(theme_mode).lower().strip()
    if mode == THEME_LIGHT:
        return THEME_LIGHT
    if mode == THEME_DARK:
        return THEME_DARK
    return THEME_DARK if is_system_dark() else THEME_LIGHT


def get_current_theme() -> str:
    """Return the currently applied theme ('dark' or 'light')."""
    return _CURRENT_THEME


def apply_theme(theme_mode: str = THEME_AUTO) -> str:
    """Apply the selected theme stylesheet to the running application."""
    global _CURRENT_THEME
    active_theme = resolve_theme(theme_mode)
    _CURRENT_THEME = active_theme

    stylesheet = DARK_STYLESHEET if active_theme == THEME_DARK else LIGHT_STYLESHEET

    app = QApplication.instance()
    if isinstance(app, QApplication):
        if app.font().pointSize() <= 0:
            app.setFont(QFont("Segoe UI", 10))
        app.setStyleSheet(stylesheet)
    return active_theme
