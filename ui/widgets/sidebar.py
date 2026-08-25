"""Hamburger sidebar navigation with collapsible icon-only and expanded modes."""
from __future__ import annotations

from PyQt6.QtCore import QSize, Qt, pyqtSignal
from PyQt6.QtGui import QCursor
from PyQt6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)


class NavigationItem:
    def __init__(self, icon: str, title: str, tooltip: str, page_index: int | None = None) -> None:
        self.icon = icon
        self.title = title
        self.tooltip = tooltip
        self.page_index = page_index


class RoutingSidebar(QWidget):
    """Modern collapsible sidebar with hamburger toggle button and navigation items."""

    page_changed = pyqtSignal(int)  # 0: DSP Rack, 1: Media Player, 2: Preferences
    bus_selected = pyqtSignal(str)

    EXPANDED_WIDTH = 200
    COLLAPSED_WIDTH = 64

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._is_collapsed = False
        self.setObjectName("Sidebar")
        self.setFixedWidth(self.EXPANDED_WIDTH)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 12, 8, 12)
        layout.setSpacing(10)

        # ── Top Row: Hamburger Button + App Subtitle ───────────────────
        top_row = QHBoxLayout()
        top_row.setContentsMargins(4, 0, 4, 0)
        top_row.setSpacing(8)

        self._hamburger_btn = QPushButton("☰")
        self._hamburger_btn.setObjectName("HamburgerButton")
        self._hamburger_btn.setFixedSize(36, 36)
        self._hamburger_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self._hamburger_btn.setToolTip("Toggle Sidebar (Ctrl+B)")
        self._hamburger_btn.clicked.connect(self.toggle_collapse)
        top_row.addWidget(self._hamburger_btn)

        self._brand_label = QLabel("NAVIGATION")
        self._brand_label.setObjectName("SidebarHeader")
        top_row.addWidget(self._brand_label)
        top_row.addStretch()

        layout.addLayout(top_row)

        # ── Primary Navigation List (DSP Rack / Media Player / Preferences)
        self._primary_nav = QListWidget()
        self._primary_nav.setObjectName("BusList")
        self._primary_nav.setFocusPolicy(Qt.FocusPolicy.NoFocus)

        self._primary_items = [
            NavigationItem("🎛", "DSP Rack", "DSP Filter Rack", page_index=0),
            NavigationItem("🎵", "Media Player", "Background Audio & Playlist", page_index=1),
            NavigationItem("⚙", "Preferences", "Settings & Audio Engine", page_index=2),
        ]

        for item_data in self._primary_items:
            item = QListWidgetItem(f"{item_data.icon}   {item_data.title}")
            item.setSizeHint(QSize(0, 42))
            item.setToolTip(item_data.tooltip)
            self._primary_nav.addItem(item)

        self._primary_nav.setCurrentRow(0)
        self._primary_nav.currentRowChanged.connect(self._on_primary_row_changed)
        layout.addWidget(self._primary_nav)

        # ── Section Separator ─────────────────────────────────────────
        self._sep = QFrame()
        self._sep.setFrameShape(QFrame.Shape.HLine)
        self._sep.setObjectName("CardSeparator")
        layout.addWidget(self._sep)

        # ── Output Routing Section (Future Multi-bus) ─────────────────
        self._routing_header = QLabel("OUTPUT ROUTING")
        self._routing_header.setObjectName("SidebarHeader")
        self._routing_header.setContentsMargins(6, 4, 0, 0)
        layout.addWidget(self._routing_header)

        self._routing_nav = QListWidget()
        self._routing_nav.setObjectName("BusList")
        self._routing_nav.setFocusPolicy(Qt.FocusPolicy.NoFocus)

        self._routing_items = [
            NavigationItem("🔊", "Main Out", "Main Physical Audio Output"),
            NavigationItem("🎙", "Stream Out", "Virtual Stream Audio Bus"),
            NavigationItem("🎧", "Monitor", "Headphone Sidetone Monitor"),
        ]

        for item_data in self._routing_items:
            item = QListWidgetItem(f"{item_data.icon}   {item_data.title}")
            item.setSizeHint(QSize(0, 42))
            item.setToolTip(item_data.tooltip)
            self._routing_nav.addItem(item)

        self._routing_nav.itemClicked.connect(self._on_routing_item_clicked)
        layout.addWidget(self._routing_nav)

        # Status note at bottom
        self._status_label = QLabel("Multi-bus routing\ncoming soon")
        self._status_label.setObjectName("SidebarStatus")
        self._status_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._status_label.setWordWrap(True)
        layout.addWidget(self._status_label)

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
        self._routing_header.setVisible(not collapsed)
        self._status_label.setVisible(not collapsed)

        # Update primary navigation items text
        for i, item_data in enumerate(self._primary_items):
            item = self._primary_nav.item(i)
            if collapsed:
                item.setText(f"  {item_data.icon}")
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            else:
                item.setText(f"{item_data.icon}   {item_data.title}")
                item.setTextAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)

        # Update routing navigation items text
        for i, item_data in enumerate(self._routing_items):
            item = self._routing_nav.item(i)
            if collapsed:
                item.setText(f"  {item_data.icon}")
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            else:
                item.setText(f"{item_data.icon}   {item_data.title}")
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

    def _on_routing_item_clicked(self, item: QListWidgetItem) -> None:
        row = self._routing_nav.row(item)
        if 0 <= row < len(self._routing_items):
            self.bus_selected.emit(self._routing_items[row].title)

    def select_page(self, page_index: int) -> None:
        """Set active page index programmatically."""
        for i, item_data in enumerate(self._primary_items):
            if item_data.page_index == page_index:
                self._primary_nav.setCurrentRow(i)
                break
