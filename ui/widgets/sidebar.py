"""Hamburger sidebar navigation with collapsible icon-only and expanded modes."""
from __future__ import annotations

import qtawesome as qta
from PyQt6.QtCore import QSize, Qt, pyqtSignal
from PyQt6.QtGui import QCursor
from PyQt6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QVBoxLayout,
    QWidget,
)


class NavigationItem:
    def __init__(self, icon_name: str, title: str, tooltip: str, page_index: int | None = None) -> None:
        self.icon_name = icon_name
        self.title = title
        self.tooltip = tooltip
        self.page_index = page_index


class RoutingSidebar(QWidget):
    """Modern collapsible sidebar with hamburger toggle button and navigation items."""

    page_changed = pyqtSignal(int)  # 0: DSP Rack, 1: Media Player, 2: Settings
    bus_selected = pyqtSignal(str)

    EXPANDED_WIDTH = 200
    COLLAPSED_WIDTH = 64

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._is_collapsed = False
        self.setObjectName("Sidebar")
        self.setFixedWidth(self.EXPANDED_WIDTH)
        self.setAccessibleName("Sidebar Navigation")

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 12, 8, 12)
        layout.setSpacing(10)

        # ── Top Row: Hamburger Button + App Subtitle ───────────────────
        top_row = QHBoxLayout()
        top_row.setContentsMargins(4, 0, 4, 0)
        top_row.setSpacing(8)

        self._hamburger_btn = QPushButton()
        self._hamburger_btn.setObjectName("HamburgerButton")
        self._hamburger_btn.setFixedSize(36, 36)
        self._hamburger_btn.setIcon(qta.icon("fa5s.bars", color="#e6edf3"))
        self._hamburger_btn.setIconSize(QSize(16, 16))
        self._hamburger_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self._hamburger_btn.setAccessibleName("Toggle Sidebar Navigation")
        self._hamburger_btn.setToolTip("Toggle Sidebar (Ctrl+B)")
        self._hamburger_btn.clicked.connect(self.toggle_collapse)
        top_row.addWidget(self._hamburger_btn)

        self._brand_label = QLabel("NAVIGATION")
        self._brand_label.setObjectName("SidebarHeader")
        top_row.addWidget(self._brand_label)
        top_row.addStretch()

        layout.addLayout(top_row)

        # ── Primary Navigation List (DSP Rack / Media Player / Settings)
        self._primary_nav = QListWidget()
        self._primary_nav.setObjectName("BusList")
        self._primary_nav.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._primary_nav.setIconSize(QSize(18, 18))
        self._primary_nav.setAccessibleName("Main Navigation Pages")

        self._primary_items = [
            NavigationItem("fa5s.wave-square", "DSP Rack", "DSP Filter Rack", page_index=0),
            NavigationItem("fa5s.music", "Media Player", "Background Audio & Playlist", page_index=1),
            NavigationItem("fa5s.cog", "Settings", "Audio Engine & Application Settings", page_index=2),
        ]

        for item_data in self._primary_items:
            item = QListWidgetItem(
                qta.icon(item_data.icon_name, color="#e6edf3"),
                f"  {item_data.title}",
            )
            item.setSizeHint(QSize(0, 42))
            item.setToolTip(item_data.tooltip)
            self._primary_nav.addItem(item)

        self._primary_nav.setCurrentRow(0)
        self._primary_nav.currentRowChanged.connect(self._on_primary_row_changed)
        layout.addWidget(self._primary_nav)

        layout.addStretch()

    # -- Toggle Collapse / Expand -------------------------------------------

    def toggle_collapse(self) -> None:
        """Toggle between expanded and icon-only modes."""
        self.set_collapsed(not self._is_collapsed)

    def set_collapsed(self, collapsed: bool) -> None:
        """Set collapsed state and update item labels."""
        self._is_collapsed = collapsed
        width = self.COLLAPSED_WIDTH if collapsed else self.EXPANDED_WIDTH
        self.setFixedWidth(width)

        self._brand_label.setVisible(not collapsed)

        # Update primary navigation items text
        for i, item_data in enumerate(self._primary_items):
            item = self._primary_nav.item(i)
            item.setIcon(qta.icon(item_data.icon_name, color="#e6edf3"))
            if collapsed:
                item.setText("")
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            else:
                item.setText(f"  {item_data.title}")
                item.setTextAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)

    @property
    def is_collapsed(self) -> bool:
        return self._is_collapsed

    # -- Navigation item click handling -------------------------------------

    def _on_primary_row_changed(self, row: int) -> None:
        if 0 <= row < len(self._primary_items):
            page_idx = self._primary_items[row].page_index
            if page_idx is not None:
                self.page_changed.emit(page_idx)

    def select_page(self, page_index: int) -> None:
        """Set active page index programmatically."""
        for i, item_data in enumerate(self._primary_items):
            if item_data.page_index == page_index:
                self._primary_nav.setCurrentRow(i)
                break


