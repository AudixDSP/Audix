"""System Tray management and context menu integration for Audix."""
from __future__ import annotations

from PyQt6.QtCore import QObject, QPoint, QRectF, Qt, pyqtSignal
from PyQt6.QtGui import QBrush, QColor, QFont, QIcon, QPainter, QPainterPath, QPen, QPixmap
from PyQt6.QtWidgets import QMenu, QSystemTrayIcon, QWidget


def create_tray_icon(is_muted: bool = False, size: int = 64) -> QIcon:
    """Generate a crisp, scalable tray icon with Audix branding and mute indicator."""
    pixmap = QPixmap(size, size)
    pixmap.fill(Qt.GlobalColor.transparent)

    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)

    # Background rounded badge
    bg_color = QColor("#21262d") if not is_muted else QColor("#3c1e24")
    border_color = QColor("#e94560") if not is_muted else QColor("#ff4d4f")
    painter.setBrush(QBrush(bg_color))
    painter.setPen(QPen(border_color, 3.0))
    painter.drawRoundedRect(QRectF(3, 3, size - 6, size - 6), size * 0.25, size * 0.25)

    if not is_muted:
        # Draw waveform / Audix 'A' glyph in accent color
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QBrush(QColor("#e94560")))

        # Stylized waveform bars
        bar_color = QColor("#e94560")
        painter.setBrush(QBrush(bar_color))
        w = size * 0.1
        h_factors = [0.35, 0.65, 0.85, 0.55, 0.35]
        spacing = size * 0.14
        start_x = size * 0.22
        mid_y = size * 0.5

        for i, factor in enumerate(h_factors):
            bar_h = size * 0.6 * factor
            x = start_x + i * spacing
            y = mid_y - bar_h / 2
            painter.drawRoundedRect(QRectF(x, y, w, bar_h), w / 2, w / 2)
    else:
        # Draw Muted microphone / cross indicator
        painter.setPen(QPen(QColor("#ff4d4f"), 4.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        # Draw X
        offset = size * 0.28
        painter.drawLine(int(offset), int(offset), int(size - offset), int(size - offset))
        painter.drawLine(int(size - offset), int(offset), int(offset), int(size - offset))

    painter.end()
    return QIcon(pixmap)


class TrayManager(QObject):
    """Encapsulates QSystemTrayIcon, tray actions, and notification dispatch."""

    toggle_window_requested = pyqtSignal()
    toggle_mute_requested = pyqtSignal()
    open_preferences_requested = pyqtSignal()
    quit_requested = pyqtSignal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._is_muted = False
        self._is_window_visible = True

        self._tray_icon = QSystemTrayIcon(parent)
        self._tray_icon.setIcon(create_tray_icon(is_muted=False))
        self._tray_icon.setToolTip("Audix — Real-Time Audio DSP")

        self._menu = QMenu()
        self._setup_menu()
        self._tray_icon.setContextMenu(self._menu)

        self._tray_icon.activated.connect(self._on_activated)

    def _setup_menu(self) -> None:
        self._menu.clear()

        title_action = self._menu.addAction("Audix DSP")
        title_action.setEnabled(False)
        self._menu.addSeparator()

        self._show_hide_action = self._menu.addAction("Hide Window")
        self._show_hide_action.triggered.connect(self.toggle_window_requested.emit)

        self._mute_action = self._menu.addAction("🔇 Mute Mic")
        self._mute_action.triggered.connect(self.toggle_mute_requested.emit)

        self._menu.addSeparator()

        self._prefs_action = self._menu.addAction("⚙ Preferences...")
        self._prefs_action.triggered.connect(self.open_preferences_requested.emit)

        self._menu.addSeparator()

        self._quit_action = self._menu.addAction("❌ Quit Audix")
        self._quit_action.triggered.connect(self.quit_requested.emit)

    def _on_activated(self, reason: QSystemTrayIcon.ActivationReason) -> None:
        if reason in (
            QSystemTrayIcon.ActivationReason.Trigger,
            QSystemTrayIcon.ActivationReason.DoubleClick,
        ):
            self.toggle_window_requested.emit()

    def show(self) -> None:
        self._tray_icon.show()

    def hide(self) -> None:
        self._tray_icon.hide()

    def is_visible(self) -> bool:
        return self._tray_icon.isVisible()

    def update_mute_state(self, is_muted: bool) -> None:
        """Update tray menu action and icon reflecting mic mute status."""
        self._is_muted = is_muted
        self._tray_icon.setIcon(create_tray_icon(is_muted=is_muted))
        if is_muted:
            self._mute_action.setText("🔊 Unmute Mic")
            self._tray_icon.setToolTip("Audix — Mic Muted")
        else:
            self._mute_action.setText("🔇 Mute Mic")
            self._tray_icon.setToolTip("Audix — Real-Time Audio DSP")

    def update_window_state(self, is_visible: bool) -> None:
        """Update menu action text reflecting main window visibility."""
        self._is_window_visible = is_visible
        if is_visible:
            self._show_hide_action.setText("Hide Window")
        else:
            self._show_hide_action.setText("Show Window")

    def show_message(
        self,
        title: str,
        message: str,
        icon: QSystemTrayIcon.MessageIcon = QSystemTrayIcon.MessageIcon.Information,
        timeout_ms: int = 3000,
    ) -> None:
        """Show a system tray balloon notification."""
        if self._tray_icon.isVisible():
            self._tray_icon.showMessage(title, message, icon, timeout_ms)
