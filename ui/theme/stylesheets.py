"""QSS stylesheet templates, theme resolution, and application helpers."""

from __future__ import annotations

from pathlib import Path

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QFont, QGuiApplication
from PyQt6.QtWidgets import QApplication, QWidget

from ui.theme.palettes import (
    DARK_COLORS,
    LIGHT_COLORS,
    THEME_AUTO,
    THEME_DARK,
    THEME_LIGHT,
)

_CURRENT_THEME: str = THEME_DARK
_SHOW_FOCUS_INDICATOR: bool = False

_TEMPLATE_PATH: Path = Path(__file__).parent / "template.qss"


def _render_template(template: str, palette: dict[str, str]) -> str:
    """Render a QSS template string by substituting @token@ placeholders."""
    rendered = template
    for token, value in palette.items():
        rendered = rendered.replace(f"@{token}@", value)
    return rendered


# ---------------------------------------------------------------------------
# Unified Base & Focus Indicator Templates
# ---------------------------------------------------------------------------

_BASE_STYLESHEET_TEMPLATE: str = _TEMPLATE_PATH.read_text(encoding="utf-8")

_FOCUS_INDICATOR_TEMPLATE: str = """
QPushButton:focus,
QPushButton#StartButton:focus,
QPushButton#StopButton:focus,
QPushButton#RestartButton:focus,
QPushButton#HamburgerButton:focus,
QPushButton#SettingsButton:focus,
QPushButton#SettingsPrimaryButton:focus,
QPushButton#PresetActionButton:focus,
QPushButton#PresetEditButton:focus {
    border: 2px solid @border_focus@;
}

QToolButton#ChevronButton:focus {
    border: 2px solid @border_focus@;
}

#CardHeader:focus {
    border: 2px solid @border_focus@;
}

QSlider::handle:horizontal:focus {
    border: 2px solid @border_focus@;
}

QComboBox:focus {
    border: 2px solid @border_focus@;
}

QCheckBox:focus {
    outline: none;
}

QCheckBox::indicator:focus {
    border: 2px solid @border_focus@;
}

QLineEdit:focus,
QSpinBox:focus {
    border: 2px solid @border_focus@;
}

QTabBar::tab:focus {
    border: 2px solid @border_focus@;
}

QTableWidget:focus,
QTableView:focus,
QListWidget:focus,
#SidebarNavList:focus {
    border: 1px solid @border_focus@;
}
"""

# ---------------------------------------------------------------------------
# Rendered Stylesheets
# ---------------------------------------------------------------------------

DARK_STYLESHEET: str = _render_template(_BASE_STYLESHEET_TEMPLATE, DARK_COLORS)
LIGHT_STYLESHEET: str = _render_template(_BASE_STYLESHEET_TEMPLATE, LIGHT_COLORS)

_FOCUS_INDICATOR_DARK_QSS: str = _render_template(_FOCUS_INDICATOR_TEMPLATE, DARK_COLORS)
_FOCUS_INDICATOR_LIGHT_QSS: str = _render_template(_FOCUS_INDICATOR_TEMPLATE, LIGHT_COLORS)


# ---------------------------------------------------------------------------
# Theme Resolution & Application
# ---------------------------------------------------------------------------


def is_system_dark() -> bool:
    """Detect whether the host operating system is in Dark mode."""
    app = QGuiApplication.instance()
    if isinstance(app, QGuiApplication):
        hints = app.styleHints()
        if hints is not None and hasattr(hints, "colorScheme"):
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


def is_focus_indicator_enabled() -> bool:
    """Return whether high-contrast keyboard focus indicators are currently enabled."""
    return _SHOW_FOCUS_INDICATOR


def get_stylesheet(theme_mode: str = THEME_AUTO) -> str:
    """Return the QSS stylesheet for the requested theme mode ('dark', 'light', or 'auto')."""
    return DARK_STYLESHEET if resolve_theme(theme_mode) == THEME_DARK else LIGHT_STYLESHEET


def apply_theme(
    target: QWidget | QApplication | None = None,
    theme_mode: str = THEME_AUTO,
    show_focus_indicator: bool = False,
) -> str:
    """Apply the selected theme stylesheet to the target widget or application."""
    global _CURRENT_THEME, _SHOW_FOCUS_INDICATOR
    active_theme = resolve_theme(theme_mode)
    _CURRENT_THEME = active_theme
    _SHOW_FOCUS_INDICATOR = bool(show_focus_indicator)

    stylesheet = DARK_STYLESHEET if active_theme == THEME_DARK else LIGHT_STYLESHEET
    if _SHOW_FOCUS_INDICATOR:
        stylesheet += _FOCUS_INDICATOR_DARK_QSS if active_theme == THEME_DARK else _FOCUS_INDICATOR_LIGHT_QSS

    app = QApplication.instance()
    if isinstance(app, QApplication):
        if app.font().pointSize() <= 0:
            app.setFont(QFont("Segoe UI", 10))
        app.setStyleSheet(stylesheet)
    elif target is not None:
        target.setStyleSheet(stylesheet)
    return active_theme
