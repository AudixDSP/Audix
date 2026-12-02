"""Horizontal Bus Tab Bar with dynamic add/delete controls and dynamic limit."""

from __future__ import annotations

from typing import Any

from PyQt6.QtCore import QPoint, QSize, Qt, pyqtSignal
from PyQt6.QtGui import QContextMenuEvent, QCursor, QMouseEvent
from PyQt6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QMenu,
    QMessageBox,
    QWidget,
)

from ui.accessibility import safe_remove_widget, sync_tab_order
from ui.config_bridge import ConfigBridge
from ui.theme import get_icon, get_theme_color
from utils.config import MAX_BUSES


def _get_tab_siblings(widget: QWidget) -> list[QWidget]:
    """Return all visible, enabled focusable QFrame tab siblings from the same parent layout."""
    parent = widget.parentWidget()
    if parent is None:
        return []
    layout = parent.layout()
    if layout is None:
        return []
    siblings: list[QWidget] = []
    for i in range(layout.count()):
        item = layout.itemAt(i)
        w = item.widget() if item else None
        if isinstance(w, QFrame) and not w.isHidden() and w.isEnabled() and w.focusPolicy() & Qt.FocusPolicy.TabFocus:
            siblings.append(w)
    return siblings


class BusTabItem(QFrame):
    """Single bus tab displaying the bus name and running status with a right-click context menu."""

    selected = pyqtSignal(str)
    close_requested = pyqtSignal(str)
    rename_requested = pyqtSignal(str)

    def __init__(
        self,
        bus_id: str,
        name: str,
        is_active: bool,
        can_delete: bool,
        is_running: bool = False,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.bus_id = bus_id
        self._name = name
        self._is_active = is_active
        self._can_delete = can_delete
        self._is_running = is_running
        self.setObjectName("BusTabItem")
        self.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setAccessibleName(name)

        lay = QHBoxLayout(self)
        lay.setContentsMargins(10, 5, 10, 5)
        lay.setSpacing(6)

        # Tab icon
        self._icon_lbl = QLabel()
        self._icon_lbl.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self._icon_lbl.setAccessibleName("")
        lay.addWidget(self._icon_lbl)

        # Tab Title Label
        self._title_lbl = QLabel(name)
        self._title_lbl.setObjectName("BusTabTitle")
        self._title_lbl.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self._title_lbl.setAccessibleName("")
        lay.addWidget(self._title_lbl)

        # Running status indicator (subtle dot)
        self._status_lbl = QLabel("●")
        self._status_lbl.setObjectName("BusTabRunningDot")
        self._status_lbl.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self._status_lbl.setAccessibleName("")
        self._status_lbl.setVisible(is_running)
        lay.addWidget(self._status_lbl)

        self.update_style()

    def set_active(self, is_active: bool) -> None:
        if self._is_active != is_active:
            self._is_active = is_active
            self.setAccessibleName(self._name)
            self.update_style()

    def set_running(self, is_running: bool) -> None:
        if self._is_running != is_running:
            self._is_running = is_running
            self._status_lbl.setVisible(is_running)
            self.update_style()

    def set_can_delete(self, can_delete: bool) -> None:
        self._can_delete = can_delete

    def set_bus_name(self, name: str) -> None:
        self._name = name
        self._title_lbl.setText(name)
        self.setAccessibleName(name)

    def mousePressEvent(self, a0: QMouseEvent | None) -> None:
        if a0 is not None and a0.button() == Qt.MouseButton.LeftButton:
            self.selected.emit(self.bus_id)
        super().mousePressEvent(a0)

    def contextMenuEvent(self, a0: QContextMenuEvent | None) -> None:
        """Right-click opens contextual menu with Rename and Delete options."""
        menu = QMenu(self)
        menu.setObjectName("BusTabContextMenu")

        rename_action = menu.addAction("Rename Bus")
        if rename_action is not None:
            rename_action.triggered.connect(lambda: self.rename_requested.emit(self.bus_id))

        delete_action = menu.addAction("Delete Bus")
        if delete_action is not None:
            delete_action.setEnabled(self._can_delete)
            delete_action.triggered.connect(lambda: self.close_requested.emit(self.bus_id))

        menu.exec(self.mapToGlobal(QPoint(0, self.height() + 2)))

    def keyPressEvent(self, a0) -> None:
        event = a0
        if event is None:
            return
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_Space):
            self.selected.emit(self.bus_id)
            event.accept()
            return
        elif event.key() == Qt.Key.Key_F2:
            self.rename_requested.emit(self.bus_id)
            event.accept()
            return
        elif event.key() in (Qt.Key.Key_Right, Qt.Key.Key_Left):
            siblings = _get_tab_siblings(self)
            if self in siblings:
                idx = siblings.index(self)
                if event.key() == Qt.Key.Key_Right and idx < len(siblings) - 1:
                    siblings[idx + 1].setFocus(Qt.FocusReason.TabFocusReason)
                elif event.key() == Qt.Key.Key_Left and idx > 0:
                    siblings[idx - 1].setFocus(Qt.FocusReason.TabFocusReason)
            event.accept()
            return
        super().keyPressEvent(event)

    def update_style(self, theme_mode: str | None = None) -> None:
        accent = get_theme_color("accent", theme_mode=theme_mode)
        border = accent if self._is_active else get_theme_color("border", theme_mode=theme_mode)
        bg = get_theme_color("bg_card", theme_mode=theme_mode) if self._is_active else get_theme_color("bg_dark", theme_mode=theme_mode)
        text_col = get_theme_color("text_primary", theme_mode=theme_mode) if self._is_active else get_theme_color("text_secondary", theme_mode=theme_mode)
        weight = "600" if self._is_active else "normal"

        self.setStyleSheet(f"""
            QFrame#BusTabItem {{
                background-color: {bg};
                border: 1px solid {border};
                border-radius: 6px;
                padding: 2px 6px;
            }}
            QFrame#BusTabItem:hover {{
                border-color: {accent if self._is_active else get_theme_color("border_hover", theme_mode=theme_mode)};
            }}
            QLabel#BusTabTitle {{
                color: {text_col};
                font-weight: {weight};
                font-size: 12px;
                background: transparent;
            }}
            QLabel#BusTabRunningDot {{
                color: #2ea043;
                font-size: 10px;
                background: transparent;
            }}
        """)
        icon_color = "#2ea043" if self._is_running else (accent if self._is_active else get_theme_color("text_secondary", theme_mode=theme_mode))
        self._icon_lbl.setPixmap(get_icon("fa5s.wave-square", color=icon_color, theme_mode=theme_mode).pixmap(QSize(12, 12)))


class AddBusTabItem(QFrame):
    """Add Bus button styled identically to BusTabItem tabs."""

    clicked = pyqtSignal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("AddBusTabItem")
        self.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setAccessibleName("Add Bus")

        lay = QHBoxLayout(self)
        lay.setContentsMargins(10, 5, 10, 5)
        lay.setSpacing(6)

        self._icon_lbl = QLabel()
        self._icon_lbl.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self._icon_lbl.setAccessibleName("")
        lay.addWidget(self._icon_lbl)

        self._title_lbl = QLabel("Add Bus")
        self._title_lbl.setObjectName("AddBusTabTitle")
        self._title_lbl.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self._title_lbl.setAccessibleName("")
        lay.addWidget(self._title_lbl)

        self.update_style()

    def mousePressEvent(self, a0: QMouseEvent | None) -> None:
        if a0 is not None and a0.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit()
        super().mousePressEvent(a0)

    def keyPressEvent(self, a0) -> None:
        event = a0
        if event is None:
            return
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_Space):
            self.clicked.emit()
            event.accept()
            return
        elif event.key() in (Qt.Key.Key_Right, Qt.Key.Key_Left):
            siblings = _get_tab_siblings(self)
            if self in siblings:
                idx = siblings.index(self)
                if event.key() == Qt.Key.Key_Right and idx < len(siblings) - 1:
                    siblings[idx + 1].setFocus(Qt.FocusReason.TabFocusReason)
                elif event.key() == Qt.Key.Key_Left and idx > 0:
                    siblings[idx - 1].setFocus(Qt.FocusReason.TabFocusReason)
            event.accept()
            return
        super().keyPressEvent(event)

    def update_style(self, theme_mode: str | None = None) -> None:
        border = get_theme_color("border", theme_mode=theme_mode)
        border_hover = get_theme_color("border_hover", theme_mode=theme_mode)
        bg = get_theme_color("bg_dark", theme_mode=theme_mode)
        text_col = get_theme_color("text_secondary", theme_mode=theme_mode)

        self.setStyleSheet(f"""
            QFrame#AddBusTabItem {{
                background-color: {bg};
                border: 1px dashed {border};
                border-radius: 6px;
                padding: 2px 6px;
            }}
            QFrame#AddBusTabItem:hover {{
                border-color: {border_hover};
            }}
            QLabel#AddBusTabTitle {{
                color: {text_col};
                font-weight: normal;
                font-size: 12px;
                background: transparent;
            }}
        """)
        self._icon_lbl.setPixmap(get_icon("fa5s.plus", color=text_col, theme_mode=theme_mode).pixmap(QSize(12, 12)))


class BusTabBar(QFrame):
    """Horizontal Bus Tab Bar placed in the global top header.

    Supports:
    - Displaying active buses
    - `+ Add Bus` tab styled identically to bus tabs (hides when max_buses reached)
    - Right-click context menu on tabs (Rename, Delete)
    - Tab selection switching active bus
    - Left/Right arrow navigation across all tab items including Add Bus
    """

    bus_selected = pyqtSignal(str)
    bus_added = pyqtSignal(str)
    bus_deleted = pyqtSignal(str)

    def __init__(self, bridge: ConfigBridge, parent: QWidget | None = None, max_buses: int = MAX_BUSES) -> None:
        super().__init__(parent)
        self.setObjectName("BusTabBar")
        self.setAccessibleName("")
        self._bridge = bridge
        self._max_buses = max_buses
        self._theme_mode: str | None = None
        self._tab_items: dict[str, BusTabItem] = {}
        self._running_buses: set[str] = set()

        self._layout = QHBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)
        self._layout.setSpacing(0)

        # Single unified container for all tabs + Add Bus tab
        self._tabs_container = QWidget(self)
        self._tabs_container.setObjectName("BusTabsContainer")
        self._tabs_container.setAccessibleName("")
        self._tabs_box = QHBoxLayout(self._tabs_container)
        self._tabs_box.setContentsMargins(0, 0, 0, 0)
        self._tabs_box.setSpacing(6)
        self._layout.addWidget(self._tabs_container)

        # Add Bus tab item (lives inside the same container as bus tabs)
        self._add_tab = AddBusTabItem(self._tabs_container)
        self._add_tab.clicked.connect(self._on_add_bus_clicked)

        self._rebuild_tabs()
        self._bridge.config_changed.connect(self._on_config_changed)

    @property
    def max_buses(self) -> int:
        return self._max_buses

    @max_buses.setter
    def max_buses(self, value: int) -> None:
        self._max_buses = value
        self._update_add_tab_visibility()

    def set_bus_running(self, bus_id: str, is_running: bool) -> None:
        """Update live running indicator for a specific bus."""
        if is_running:
            self._running_buses.add(bus_id)
        else:
            self._running_buses.discard(bus_id)
        if bus_id in self._tab_items:
            self._tab_items[bus_id].set_running(is_running)

    def is_bus_running(self, bus_id: str) -> bool:
        return bus_id in self._running_buses

    def _update_add_tab_visibility(self) -> None:
        buses = self._bridge.get_buses()
        has_capacity = len(buses) < self._max_buses
        self._add_tab.setVisible(has_capacity)
        self._add_tab.setEnabled(has_capacity)

    def _rebuild_tabs(self) -> None:
        """Clear and rebuild bus tab items from config."""
        buses = self._bridge.get_buses()
        active_id = self._bridge.get_active_bus()
        bus_count = len(buses)
        can_delete = bus_count > 1

        # Remove Add Bus tab from layout temporarily
        self._tabs_box.removeWidget(self._add_tab)
        self._add_tab.setParent(None)

        # Clear existing bus tabs
        while self._tabs_box.count() > 0:
            item = self._tabs_box.itemAt(0)
            w = item.widget() if item is not None else None
            if w is not None:
                safe_remove_widget(self._tabs_box, w)
            else:
                self._tabs_box.takeAt(0)
        self._tab_items.clear()

        # Build bus tabs
        for b_id, b_info in buses.items():
            name = b_info.get("name", b_id)
            is_active = b_id == active_id
            is_running = b_id in self._running_buses
            tab_item = BusTabItem(b_id, name, is_active, can_delete, is_running=is_running, parent=self._tabs_container)
            tab_item.selected.connect(self._on_tab_selected)
            tab_item.close_requested.connect(self._on_tab_close_requested)
            tab_item.rename_requested.connect(self._on_tab_rename_requested)
            if self._theme_mode is not None:
                tab_item.update_style(self._theme_mode)
            self._tabs_box.addWidget(tab_item)
            self._tab_items[b_id] = tab_item

        # Re-add Add Bus tab at the end of the same container
        self._add_tab.setParent(self._tabs_container)
        self._tabs_box.addWidget(self._add_tab)
        self._update_add_tab_visibility()
        sync_tab_order(*self._tab_items.values(), self._add_tab)

    def _on_tab_selected(self, bus_id: str) -> None:
        if bus_id == self._bridge.get_active_bus():
            return
        try:
            self._bridge.set_active_bus(bus_id)
        except KeyError:
            self._rebuild_tabs()
            return
        for b_id, item in self._tab_items.items():
            item.set_active(b_id == bus_id)
        self.bus_selected.emit(bus_id)

    def _on_add_bus_clicked(self) -> None:
        buses = self._bridge.get_buses()
        if len(buses) >= self._max_buses:
            return
        new_bus_id = self._bridge.add_bus(max_buses=self._max_buses)
        if new_bus_id:
            self._bridge.set_active_bus(new_bus_id)
            self.bus_added.emit(new_bus_id)

    def _on_tab_close_requested(self, bus_id: str) -> None:
        buses = self._bridge.get_buses()
        if len(buses) <= 1:
            QMessageBox.information(
                self,
                "Cannot Delete Bus",
                "At least one audio bus must remain active.",
            )
            return

        name = buses.get(bus_id, {}).get("name", bus_id)
        reply = QMessageBox.question(
            self,
            "Delete Bus",
            f"Are you sure you want to delete bus '{name}'?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.Yes,
        )
        if reply == QMessageBox.StandardButton.Yes:
            self._running_buses.discard(bus_id)
            self.bus_deleted.emit(bus_id)
            active_id = self._bridge.get_active_bus()
            if active_id in self._tab_items:
                self._tab_items[active_id].setFocus()

    def _on_tab_rename_requested(self, bus_id: str) -> None:
        buses = self._bridge.get_buses()
        cur_name = buses.get(bus_id, {}).get("name", bus_id)
        new_name, ok = QInputDialog.getText(
            self,
            "Rename Audio Bus",
            "Enter new bus name:",
            text=cur_name,
        )
        if ok and new_name.strip():
            self._bridge.rename_bus(bus_id, new_name.strip())
            if bus_id in self._tab_items:
                self._tab_items[bus_id].set_bus_name(new_name.strip())

    def _on_config_changed(self, path: str, value: Any) -> None:
        if path == "":
            existing = self._bridge.get_buses()
            self._running_buses = {b for b in self._running_buses if b in existing}
            self._rebuild_tabs()
        elif path == "bus.added":
            self._rebuild_tabs()
        elif path == "bus.deleted":
            self._rebuild_tabs()
            active_id = self._bridge.get_active_bus()
            if active_id in self._tab_items:
                self._tab_items[active_id].setFocus()
        elif path == "active_bus":
            active_id = str(value)
            for b_id, item in self._tab_items.items():
                item.set_active(b_id == active_id)
        elif path.startswith("buses.") and path.endswith(".name"):
            parts = path.split(".")
            b_id = parts[1]
            if b_id in self._tab_items:
                self._tab_items[b_id].set_bus_name(str(value))

    def update_theme(self, theme_mode: str | None = None) -> None:
        self._theme_mode = theme_mode
        self._add_tab.update_style(theme_mode)
        for item in self._tab_items.values():
            item.update_style(theme_mode)
