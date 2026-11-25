"""Base modal dialog with unified layout, theming, accessibility, and dimmer overlay."""

from __future__ import annotations

from PyQt6.QtCore import QSize, Qt
from PyQt6.QtGui import QCursor
from PyQt6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ui.accessibility import exec_modal_with_dimmer
from ui.theme import get_icon, get_theme_color


class BaseModalDialog(QDialog):
    """Standardized top-level modal dialog for Audix.

    Provides:
    - Consistent padding, spacing, and minimum dimensions.
    - Standard header with vector icon and PageTitle label.
    - Content body layout for subclass widgets.
    - Bottom action row with default Close button and optional action buttons.
    - Seamless execution via standard exec() using the global dimmer overlay.
    """

    def __init__(
        self,
        title: str,
        icon_name: str | None = None,
        parent: QWidget | None = None,
        icon_color: str | None = None,
        min_size: QSize = QSize(480, 360),
        default_size: QSize = QSize(520, 420),
    ) -> None:
        super().__init__(parent)
        self._icon_name = icon_name
        self._icon_color = icon_color
        self._is_executing_modal = False

        self.setWindowTitle(title)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        self.setObjectName(self.__class__.__name__)
        self.setAccessibleName(title)
        self.setMinimumSize(min_size)
        self.resize(default_size)

        # ── Root Layout ───────────────────────────────────────────────
        self._root_layout = QVBoxLayout(self)
        self._root_layout.setContentsMargins(18, 16, 18, 16)
        self._root_layout.setSpacing(12)

        # ── Standard Header ───────────────────────────────────────────
        self._header_layout = QHBoxLayout()
        self._header_layout.setSpacing(10)

        self._header_icon: QLabel | None
        if icon_name:
            effective_color = icon_color or get_theme_color("accent")
            self._header_icon = QLabel(self)
            self._header_icon.setPixmap(get_icon(icon_name, color=effective_color).pixmap(QSize(20, 20)))
            self._header_layout.addWidget(self._header_icon)
        else:
            self._header_icon = None

        self._title_label = QLabel(title, self)
        self._title_label.setObjectName("PageTitle")
        self._header_layout.addWidget(self._title_label)
        self._header_layout.addStretch(1)

        self._root_layout.addLayout(self._header_layout)

        # ── Subclass Content Body ─────────────────────────────────────
        self._body_layout = QVBoxLayout()
        self._body_layout.setContentsMargins(0, 0, 0, 0)
        self._body_layout.setSpacing(10)
        self._root_layout.addLayout(self._body_layout, stretch=1)

        # ── Bottom Action Row ─────────────────────────────────────────
        self._bottom_layout = QHBoxLayout()
        self._bottom_layout.setSpacing(8)

        # Left-aligned action buttons container
        self._action_layout = QHBoxLayout()
        self._action_layout.setSpacing(8)
        self._bottom_layout.addLayout(self._action_layout)

        self._bottom_layout.addStretch(1)

        # Standard Close Button
        self._close_btn = QPushButton("Close", self)
        self._close_btn.setObjectName("SettingsButton")
        self._close_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self._close_btn.clicked.connect(self.accept)
        self._bottom_layout.addWidget(self._close_btn)

        self._root_layout.addLayout(self._bottom_layout)

    @property
    def body_layout(self) -> QVBoxLayout:
        """Layout where subclass places its main interactive content."""
        return self._body_layout

    @property
    def header_layout(self) -> QHBoxLayout:
        """Header layout containing icon, title, and stretch."""
        return self._header_layout

    @property
    def bottom_layout(self) -> QHBoxLayout:
        """Bottom action layout."""
        return self._bottom_layout

    @property
    def close_button(self) -> QPushButton:
        """Default Close button."""
        return self._close_btn

    def add_action_button(self, button: QWidget) -> None:
        """Add a secondary or action button on the left of the bottom bar."""
        self._action_layout.addWidget(button)

    def exec(self) -> int:
        """Execute modal dialog with automatic background dimmer overlay."""
        if self._is_executing_modal:
            return super().exec()
        self._is_executing_modal = True
        try:
            return exec_modal_with_dimmer(self, self.parentWidget())
        finally:
            self._is_executing_modal = False

    def update_theme(self, theme_mode: str | None = None) -> None:
        """Refresh header icon color if themed."""
        if self._header_icon is not None and self._icon_name:
            effective_color = self._icon_color or get_theme_color("accent", theme_mode=theme_mode)
            self._header_icon.setPixmap(get_icon(self._icon_name, color=effective_color, theme_mode=theme_mode).pixmap(QSize(20, 20)))
