"""Reusable horizontal keyboard-accessible tab navigation bar."""

from __future__ import annotations

from PyQt6.QtCore import QRectF, QSize, Qt, pyqtSignal
from PyQt6.QtGui import QBrush, QColor, QKeyEvent, QPainter, QPen
from PyQt6.QtWidgets import (
    QListView,
    QListWidget,
    QListWidgetItem,
    QStyle,
    QStyledItemDelegate,
    QStyleOptionViewItem,
    QWidget,
)

from ui.theme import get_icon, get_theme_color


class HorizontalTabItemDelegate(QStyledItemDelegate):
    """Custom delegate rendering horizontal tab items with active bar, hover, and focus border."""

    def __init__(self, nav: TabNavBar | None = None) -> None:
        super().__init__(nav)
        self._nav = nav

    def paint(self, painter: QPainter | None, option, index) -> None:  # noqa: N802
        if painter is None:
            return
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        rect = option.rect.toRectF()
        is_hover = bool(option.state & QStyle.StateFlag.State_MouseOver)
        has_focus = bool(option.state & QStyle.StateFlag.State_HasFocus)
        is_active = self._nav is not None and index.row() == self._nav.active_index

        accent = QColor(get_theme_color("accent"))
        bg_dark = QColor(get_theme_color("bg_dark"))
        bg_darkest = QColor(get_theme_color("bg_darkest"))
        bg_hover = QColor(get_theme_color("bg_hover"))
        border = QColor(get_theme_color("border"))

        inner_rect = rect.adjusted(2.0, 2.0, -2.0, -2.0)
        bg = bg_dark if is_active else (bg_hover if is_hover else bg_darkest)

        painter.setPen(QPen(accent, 1.5) if has_focus else QPen(border, 1.0))
        painter.setBrush(QBrush(bg))
        painter.drawRoundedRect(inner_rect, 6.0, 6.0)

        if is_active:
            top_bar = QRectF(inner_rect.left() + 4.0, inner_rect.top(), inner_rect.width() - 8.0, 2.5)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QBrush(accent))
            painter.drawRoundedRect(top_bar, 1.0, 1.0)

        clean_option = QStyleOptionViewItem(option)
        clean_option.state &= ~(
            QStyle.StateFlag.State_HasFocus
            | QStyle.StateFlag.State_MouseOver
        )
        super().paint(painter, clean_option, index)

        painter.restore()


class TabNavBar(QListWidget):
    """Horizontal tab list where Left/Right moves focus and Enter/Space/click activates."""

    tab_activated = pyqtSignal(int)

    def __init__(self, accessible_name: str = "Tabs", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._tabs: list[tuple[str, str]] = []
        self._active_index: int = 0

        self.setObjectName("TabNavBar")
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setIconSize(QSize(14, 14))
        self.setAccessibleName(accessible_name)
        self.setViewMode(QListView.ViewMode.ListMode)
        self.setFlow(QListView.Flow.LeftToRight)
        self.setMovement(QListView.Movement.Static)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setFixedHeight(40)
        self.setItemDelegate(HorizontalTabItemDelegate(self))

        self.itemClicked.connect(self._on_item_activated)
        self.itemActivated.connect(self._on_item_activated)

    @property
    def active_index(self) -> int:
        """Currently active tab index."""
        return self._active_index

    def add_tab(self, icon_name: str, title: str, theme_mode: str | None = None) -> int:
        """Append a tab item with auto-fitted width and return its index."""
        idx = len(self._tabs)
        self._tabs.append((icon_name, title))

        label = f"  {title}"
        item = QListWidgetItem(get_icon(icon_name, theme_mode=theme_mode), label)
        text_w = self.fontMetrics().horizontalAdvance(label)
        icon_w = self.iconSize().width()
        item.setSizeHint(QSize(max(96, text_w + icon_w + 32), 36))
        item.setData(Qt.ItemDataRole.AccessibleTextRole, title)
        self.addItem(item)
        return idx

    def set_active_index(self, index: int, *, emit: bool = False) -> None:
        """Set the active tab index, update selection/paint, and optionally emit tab_activated."""
        if not (0 <= index < self.count()):
            return
        self._active_index = index
        self.setCurrentRow(index)
        if (vp := self.viewport()) is not None:
            vp.update()
        if emit:
            self.tab_activated.emit(index)

    def _on_item_activated(self, item: QListWidgetItem) -> None:
        row = self.row(item)
        if 0 <= row < self.count():
            self.set_active_index(row, emit=True)

    def focusInEvent(self, e) -> None:  # noqa: N802
        super().focusInEvent(e)
        if self.currentRow() < 0 and self.count() > 0:
            target = self._active_index if 0 <= self._active_index < self.count() else 0
            self.setCurrentRow(target)

    def keyPressEvent(self, e: QKeyEvent | None) -> None:  # noqa: N802
        if e is None:
            return
        if e.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_Space):
            item = self.currentItem()
            if item is not None:
                self._on_item_activated(item)
            e.accept()
            return
        super().keyPressEvent(e)

    def update_theme(self, theme_mode: str | None = None) -> None:
        """Refresh tab icons and repaint for the active theme."""
        for idx, (icon_name, _) in enumerate(self._tabs):
            item = self.item(idx)
            if item is not None:
                item.setIcon(get_icon(icon_name, theme_mode=theme_mode))
        if (vp := self.viewport()) is not None:
            vp.update()
