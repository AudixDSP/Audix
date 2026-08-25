"""Routing sidebar with placeholder bus tabs for future multi-bus output."""
from __future__ import annotations

from PyQt6.QtCore import QSize, Qt
from PyQt6.QtWidgets import (
    QLabel,
    QListWidget,
    QListWidgetItem,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)


class RoutingSidebar(QWidget):
    """Fixed-width sidebar listing output bus destinations.

    Currently a visual placeholder — multi-bus routing will be implemented
    in a future iteration.
    """

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFixedWidth(180)
        self.setObjectName("Sidebar")

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 16, 12, 16)
        layout.setSpacing(12)

        header = QLabel("OUTPUT ROUTING")
        header.setObjectName("SidebarHeader")
        layout.addWidget(header)

        self._bus_list = QListWidget()
        self._bus_list.setObjectName("BusList")

        for label in ("\U0001f50a  Main Out", "\U0001f399  Stream Out", "\U0001f3a7  Monitor"):
            item = QListWidgetItem(label)
            item.setSizeHint(QSize(0, 44))
            self._bus_list.addItem(item)

        self._bus_list.setCurrentRow(0)
        layout.addWidget(self._bus_list)

        status = QLabel("Multi-bus routing\ncoming soon")
        status.setObjectName("SidebarStatus")
        status.setAlignment(Qt.AlignmentFlag.AlignCenter)
        status.setWordWrap(True)
        layout.addWidget(status)

        layout.addStretch()
