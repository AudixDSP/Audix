"""Sidebar navigation with smooth width animation, tooltips, and fluent active indicator."""

from __future__ import annotations

from typing import Any

from PyQt6.QtCore import (
    QEasingCurve,
    QEvent,
    QPropertyAnimation,
    QRectF,
    QSize,
    Qt,
    pyqtProperty,  # pyright: ignore[reportAttributeAccessIssue]
    pyqtSignal,
)
from PyQt6.QtGui import QBrush, QColor, QCursor, QKeyEvent, QPainter, QPen
from PyQt6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QStyle,
    QStyledItemDelegate,
    QVBoxLayout,
    QWidget,
)

from ui.theme import get_colors, get_current_theme, get_icon, is_focus_indicator_enabled


class NavigationItem:
    def __init__(self, icon_name: str, title: str, tooltip: str, page_index: int | None = None) -> None:
        self.icon_name = icon_name
        self.title = title
        self.tooltip = tooltip
        self.page_index = page_index


class NavItemDelegate(QStyledItemDelegate):
    """Modern delegate rendering a rounded selection background and a vertical accent pill."""

    def __init__(self, sidebar: Sidebar | None = None) -> None:
        super().__init__(sidebar)
        self._sidebar = sidebar

    def paint(self, painter: QPainter | None, option, index) -> None:  # noqa: N802
        if painter is None:
            return
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        rect = option.rect.toRectF()
        is_hover = bool(option.state & QStyle.StateFlag.State_MouseOver)

        is_active = False
        if self._sidebar is not None:
            is_active = self._sidebar.is_item_active(index)

        colors = get_colors(get_current_theme())
        selected_bg = QColor(colors["bg_selected"])
        hover_bg = QColor(colors["bg_hover_subtle"])
        accent_color = QColor(colors["accent"])

        # Draw rounded background
        inner_rect = rect.adjusted(4.0, 2.0, -4.0, -2.0)
        if is_active:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QBrush(selected_bg))
            painter.drawRoundedRect(inner_rect, 6.0, 6.0)

            # Draw left vertical accent pill (Windows 11 Fluent indicator)
            pill_rect = QRectF(inner_rect.left() + 2.0, inner_rect.top() + 6.0, 3.0, inner_rect.height() - 12.0)
            painter.setBrush(QBrush(accent_color))
            painter.drawRoundedRect(pill_rect, 1.5, 1.5)
        elif is_hover:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QBrush(hover_bg))
            painter.drawRoundedRect(inner_rect, 6.0, 6.0)

        # Draw icon & text using standard style
        super().paint(painter, option, index)

        # Draw high-contrast focus outline when keyboard-focused (if enabled)
        has_focus = bool(option.state & QStyle.StateFlag.State_HasFocus)
        if has_focus and is_focus_indicator_enabled():
            focus_col = QColor(colors["border_focus"])
            painter.setPen(QPen(focus_col, 2))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRoundedRect(inner_rect, 6.0, 6.0)
            painter.setPen(Qt.PenStyle.NoPen)

        painter.restore()


class SidebarNavList(QListWidget):
    """Accessible sidebar navigation list that activates items on Enter, Return, or Space."""

    def focusInEvent(self, e) -> None:  # noqa: N802
        super().focusInEvent(e)
        if self.currentRow() < 0 and self.count() > 0:
            self.setCurrentRow(0)

    def keyPressEvent(self, e: QKeyEvent | None) -> None:  # noqa: N802
        if e is None:
            return
        if e.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_Space):
            item = self.currentItem()
            if item is not None:
                self.itemActivated.emit(item)
            e.accept()
            return
        super().keyPressEvent(e)


class Sidebar(QWidget):
    """Modern collapsible sidebar with smooth width animation, tooltips, and fluent active indicator."""

    page_changed = pyqtSignal(int)  # 0: DSP Core, 1: Auxiliary Inputs, 2: Routing Matrix, 3: Settings

    EXPANDED_WIDTH = 200
    COLLAPSED_WIDTH = 64

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._is_collapsed = False
        self._width = self.EXPANDED_WIDTH
        self._active_page = 0
        self.setObjectName("Sidebar")
        self.setAccessibleName("Sidebar")
        self.setFixedWidth(self.EXPANDED_WIDTH)

        # Fast, snappy width animation
        self._anim = QPropertyAnimation(self, b"sidebar_width", self)
        self._anim.setDuration(120)
        self._anim.setEasingCurve(QEasingCurve.Type.OutQuad)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 12, 8, 12)
        layout.setSpacing(10)

        # ── Top Row: Hamburger Button + Sidebar Header ─────────────────
        top_row = QHBoxLayout()
        top_row.setContentsMargins(4, 0, 4, 0)
        top_row.setSpacing(8)

        self._hamburger_btn = QPushButton()
        self._hamburger_btn.setObjectName("HamburgerButton")
        self._hamburger_btn.setMinimumSize(36, 36)
        self._hamburger_btn.setIcon(get_icon("fa5s.bars"))
        self._hamburger_btn.setIconSize(QSize(16, 16))
        self._hamburger_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self._hamburger_btn.setAccessibleName("Toggle Sidebar")
        self._hamburger_btn.clicked.connect(self.toggle_collapse)
        top_row.addWidget(self._hamburger_btn)

        self._brand_label = QLabel("SIDEBAR")
        self._brand_label.setObjectName("SidebarHeader")
        top_row.addWidget(self._brand_label)
        top_row.addStretch()

        layout.addLayout(top_row)

        # ── Primary Navigation List (DSP Core / Auxiliary Inputs) ─────
        self._primary_nav = SidebarNavList(self)
        self._primary_nav.setObjectName("SidebarNavList")
        self._primary_nav.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self._primary_nav.setIconSize(QSize(18, 18))
        self._primary_nav.setAccessibleName("Sidebar")
        self._primary_nav.setItemDelegate(NavItemDelegate(self))
        self._primary_nav.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._primary_nav.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

        self._primary_items = [
            NavigationItem("fa5s.wave-square", "DSP Core", "Audio DSP Core & Filters", page_index=0),
            NavigationItem("fa5s.sliders-h", "Auxiliary Inputs", "Media Player & App Audio Inputs", page_index=1),
            NavigationItem("fa5s.th", "Routing Matrix", "Per-Source × Per-Bus Audio Routing Matrix", page_index=2),
        ]

        for item_data in self._primary_items:
            item = QListWidgetItem(
                get_icon(item_data.icon_name),
                f"   {item_data.title}",
            )
            item.setSizeHint(QSize(0, 42))
            item.setData(Qt.ItemDataRole.AccessibleTextRole, item_data.title)
            self._primary_nav.addItem(item)

        self._fit_nav_list_height(self._primary_nav)
        self._primary_nav.setCurrentRow(0)
        self._primary_nav.itemClicked.connect(self._on_primary_item_activated)
        self._primary_nav.itemActivated.connect(self._on_primary_item_activated)
        layout.addWidget(self._primary_nav)

        # Spacer pushes Settings to the bottom of the sidebar
        layout.addStretch(1)

        # ── Bottom Navigation List (Settings) ─────────────────────────
        self._bottom_nav = SidebarNavList(self)
        self._bottom_nav.setObjectName("SidebarNavList")
        self._bottom_nav.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self._bottom_nav.setIconSize(QSize(18, 18))
        self._bottom_nav.setAccessibleName("Sidebar")
        self._bottom_nav.setItemDelegate(NavItemDelegate(self))
        self._bottom_nav.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._bottom_nav.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

        self._bottom_items = [
            NavigationItem("fa5s.cog", "Settings", "Audio Engine & Application Settings", page_index=3),
        ]

        for item_data in self._bottom_items:
            item = QListWidgetItem(
                get_icon(item_data.icon_name),
                f"   {item_data.title}",
            )
            item.setSizeHint(QSize(0, 42))
            item.setData(Qt.ItemDataRole.AccessibleTextRole, item_data.title)
            self._bottom_nav.addItem(item)

        self._fit_nav_list_height(self._bottom_nav)
        self._bottom_nav.setCurrentRow(0)
        self._bottom_nav.itemClicked.connect(self._on_bottom_item_activated)
        self._bottom_nav.itemActivated.connect(self._on_bottom_item_activated)
        layout.addWidget(self._bottom_nav)

    def _fit_nav_list_height(self, nav_list: QListWidget) -> None:
        """Compute exact height needed to display all items without scrolling or clipping."""
        count = nav_list.count()
        total_rows_h = 0
        for i in range(count):
            row_h = nav_list.sizeHintForRow(i)
            if row_h <= 0:
                item = nav_list.item(i)
                row_h = item.sizeHint().height() if item is not None else 0
            total_rows_h += max(0, row_h)

        spacing_h = max(0, count - 1) * nav_list.spacing()
        margins = nav_list.contentsMargins()
        frame_h = 2 * nav_list.frameWidth()
        vp_margins = vp.contentsMargins() if (vp := nav_list.viewport()) is not None else None
        vp_h = (vp_margins.top() + vp_margins.bottom()) if vp_margins is not None else 0

        total_h = total_rows_h + spacing_h + margins.top() + margins.bottom() + frame_h + vp_h
        nav_list.setFixedHeight(max(0, total_h))

    def changeEvent(self, a0: QEvent | None) -> None:  # noqa: N802
        super().changeEvent(a0)
        if a0 is not None and a0.type() in (QEvent.Type.FontChange, QEvent.Type.StyleChange):
            self._fit_nav_list_height(self._primary_nav)
            self._fit_nav_list_height(self._bottom_nav)

    def is_item_active(self, index: Any) -> bool:
        """Return True if the item at index corresponds to the currently active page."""
        model = index.model()
        if model == self._primary_nav.model():
            row = index.row()
            if 0 <= row < len(self._primary_items):
                return self._active_page == self._primary_items[row].page_index
        elif model == self._bottom_nav.model():
            row = index.row()
            if 0 <= row < len(self._bottom_items):
                return self._active_page == self._bottom_items[row].page_index
        return False

    # -- Qt property for smooth width animation ----------------------------

    @pyqtProperty(int)
    def sidebar_width(self) -> int:  # pyright: ignore[reportRedeclaration]
        return self._width

    @sidebar_width.setter  # pyright: ignore[reportFunctionMemberAccess]
    def sidebar_width(self, w: int) -> None:
        self._width = w
        self.setFixedWidth(w)

    # -- Toggle Collapse / Expand with Animation ---------------------------

    def toggle_collapse(self) -> None:
        """Toggle between expanded and icon-only modes with smooth animation."""
        self.set_collapsed(not self._is_collapsed)

    def set_collapsed(self, collapsed: bool, animate: bool = True) -> None:
        """Set collapsed state and animate width."""
        self._is_collapsed = collapsed
        target_width = self.COLLAPSED_WIDTH if collapsed else self.EXPANDED_WIDTH

        if animate:
            self._anim.stop()
            self._anim.setStartValue(self.width())
            self._anim.setEndValue(target_width)
            self._anim.start()
        else:
            self._width = target_width
            self.setFixedWidth(target_width)

        self._brand_label.setVisible(not collapsed)

        # Update primary navigation items text and tooltips
        for i, item_data in enumerate(self._primary_items):
            item = self._primary_nav.item(i)
            if item is None:
                continue
            item.setIcon(get_icon(item_data.icon_name))
            if collapsed:
                item.setText("")
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            else:
                item.setText(f"   {item_data.title}")
                item.setTextAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
            item.setData(Qt.ItemDataRole.AccessibleTextRole, item_data.title)

        # Update bottom navigation items text and tooltips
        for i, item_data in enumerate(self._bottom_items):
            item = self._bottom_nav.item(i)
            if item is None:
                continue
            item.setIcon(get_icon(item_data.icon_name))
            if collapsed:
                item.setText("")
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            else:
                item.setText(f"   {item_data.title}")
                item.setTextAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
            item.setData(Qt.ItemDataRole.AccessibleTextRole, item_data.title)

    def update_theme(self, theme_mode: str | None = None) -> None:
        """Refresh sidebar icons for the active theme."""
        self._hamburger_btn.setIcon(get_icon("fa5s.bars", theme_mode=theme_mode))
        for i, item_data in enumerate(self._primary_items):
            item = self._primary_nav.item(i)
            if item is not None:
                item.setIcon(get_icon(item_data.icon_name, theme_mode=theme_mode))
        for i, item_data in enumerate(self._bottom_items):
            item = self._bottom_nav.item(i)
            if item is not None:
                item.setIcon(get_icon(item_data.icon_name, theme_mode=theme_mode))

    @property
    def is_collapsed(self) -> bool:
        return self._is_collapsed

    # -- Navigation item click / activation handling -----------------------

    def _on_primary_item_activated(self, item: QListWidgetItem) -> None:
        row = self._primary_nav.row(item)
        if 0 <= row < len(self._primary_items):
            page_idx = self._primary_items[row].page_index
            if page_idx is not None:
                self.select_page(page_idx)
                self.page_changed.emit(page_idx)

    def _on_bottom_item_activated(self, item: QListWidgetItem) -> None:
        row = self._bottom_nav.row(item)
        if 0 <= row < len(self._bottom_items):
            page_idx = self._bottom_items[row].page_index
            if page_idx is not None:
                self.select_page(page_idx)
                self.page_changed.emit(page_idx)

    def select_page(self, page_index: int) -> None:
        """Set active page index programmatically."""
        self._active_page = page_index
        if page_index in (0, 1, 2):
            for i, item_data in enumerate(self._primary_items):
                if item_data.page_index == page_index:
                    self._primary_nav.setCurrentRow(i)
                    break
        elif page_index == 3:
            self._bottom_nav.setCurrentRow(0)
        if (vp := self._primary_nav.viewport()) is not None:
            vp.update()
        if (vp := self._bottom_nav.viewport()) is not None:
            vp.update()
