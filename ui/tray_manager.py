"""System Tray management and context menu integration for Audix."""

from __future__ import annotations

import qtawesome as qta
from PyQt6 import sip
from PyQt6.QtCore import QObject, QRectF, Qt, pyqtSignal
from PyQt6.QtGui import QAction, QBrush, QColor, QIcon, QPainter, QPen, QPixmap
from PyQt6.QtWidgets import QMenu, QSystemTrayIcon

from ui.theme import get_icon
from utils.logger import get_logger

_logger = get_logger(__name__)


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
        # Stylized waveform bars
        bar_color = QColor("#e94560")
        painter.setBrush(QBrush(bar_color))
        painter.setPen(Qt.PenStyle.NoPen)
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
        offset = size * 0.28
        painter.drawLine(int(offset), int(offset), int(size - offset), int(size - offset))
        painter.drawLine(int(size - offset), int(offset), int(offset), int(size - offset))

    painter.end()
    return QIcon(pixmap)


class TrayManager(QObject):
    """Encapsulates system tray icon lifecycle, context menu, and balloon notifications."""

    toggle_window_requested = pyqtSignal()
    toggle_mute_requested = pyqtSignal()
    open_settings_requested = pyqtSignal()
    quit_requested = pyqtSignal()

    def __init__(self, parent: QObject | None = None, app_name: str = "Audix") -> None:
        super().__init__(parent)
        self._app_name = app_name
        self._is_muted = False
        self._is_window_visible = True
        self._is_closed = False

        self._show_hide_action: QAction | None = None
        self._mute_action: QAction | None = None
        self._settings_action: QAction | None = None
        self._quit_action: QAction | None = None

        self._tray_icon = QSystemTrayIcon(self)
        self._tray_icon.setIcon(create_tray_icon(is_muted=False))
        self._tray_icon.setToolTip(f"{self._app_name} \u2014 Real-Time Audio DSP")

        self._menu = QMenu()
        self._setup_menu()
        self._tray_icon.setContextMenu(self._menu)

        self._tray_icon.activated.connect(self._on_activated)

    def _setup_menu(self) -> None:
        self._menu.clear()

        title_action = self._menu.addAction(f"{self._app_name} DSP")
        if title_action is not None:
            title_action.setEnabled(False)
        self._menu.addSeparator()

        self._show_hide_action = self._menu.addAction("Hide Window")
        if self._show_hide_action is not None:
            self._show_hide_action.setIcon(get_icon("fa5s.window-minimize"))
            self._show_hide_action.triggered.connect(self.toggle_window_requested.emit)

        self._mute_action = self._menu.addAction("Mute Mic")
        if self._mute_action is not None:
            self._mute_action.setIcon(get_icon("fa5s.microphone-slash"))
            self._mute_action.triggered.connect(self.toggle_mute_requested.emit)

        self._menu.addSeparator()

        self._settings_action = self._menu.addAction("Settings...")
        if self._settings_action is not None:
            self._settings_action.setIcon(get_icon("fa5s.cog"))
            self._settings_action.triggered.connect(self.open_settings_requested.emit)

        self._menu.addSeparator()

        self._quit_action = self._menu.addAction(f"Quit {self._app_name}")
        if self._quit_action is not None:
            self._quit_action.setIcon(qta.icon("fa5s.power-off", color="#e94560"))
            self._quit_action.triggered.connect(self.quit_requested.emit)

    def _on_activated(self, reason: QSystemTrayIcon.ActivationReason) -> None:
        if reason in (
            QSystemTrayIcon.ActivationReason.Trigger,
            QSystemTrayIcon.ActivationReason.DoubleClick,
        ):
            self.toggle_window_requested.emit()

    def show(self) -> None:
        if self._is_closed:
            return
        try:
            if not sip.isdeleted(self._tray_icon):
                self._tray_icon.show()
        except RuntimeError as exc:
            # Qt boundary: underlying C++ QSystemTrayIcon deleted during shutdown
            _logger.debug("Tray icon deleted during show: %s", exc)

    def hide(self) -> None:
        try:
            if not sip.isdeleted(self._tray_icon):
                self._tray_icon.hide()
        except RuntimeError as exc:
            # Qt boundary: underlying C++ QSystemTrayIcon deleted during shutdown
            _logger.debug("Tray icon deleted during hide: %s", exc)

    def is_visible(self) -> bool:
        if self._is_closed:
            return False
        try:
            if not sip.isdeleted(self._tray_icon):
                return self._tray_icon.isVisible()
        except RuntimeError as exc:
            # Qt boundary: underlying C++ QSystemTrayIcon deleted during shutdown
            _logger.debug("Tray icon deleted during is_visible check: %s", exc)
        return False

    def update_mute_state(self, is_muted: bool) -> None:
        """Update tray menu action and icon reflecting mic mute status."""
        self._is_muted = is_muted
        if self._is_closed:
            return

        try:
            if not sip.isdeleted(self._tray_icon):
                self._tray_icon.setIcon(create_tray_icon(is_muted=is_muted))
                self._tray_icon.setToolTip(f"{self._app_name} — Mic Muted" if is_muted else f"{self._app_name} — Real-Time Audio DSP")
        except RuntimeError as exc:
            # Qt boundary: underlying C++ QSystemTrayIcon deleted during shutdown
            _logger.debug("Tray icon deleted during update_mute_state: %s", exc)

        if self._mute_action is not None:
            try:
                if sip.isdeleted(self._mute_action):
                    self._mute_action = None
                    return
                if is_muted:
                    self._mute_action.setText("Unmute Mic")
                    self._mute_action.setIcon(qta.icon("fa5s.microphone", color="#2ea043"))
                else:
                    self._mute_action.setText("Mute Mic")
                    self._mute_action.setIcon(get_icon("fa5s.microphone-slash"))
            except RuntimeError:
                self._mute_action = None

    def update_window_state(self, is_visible: bool) -> None:
        """Update menu action text reflecting main window visibility."""
        self._is_window_visible = is_visible
        if self._is_closed or self._show_hide_action is None:
            return

        try:
            if sip.isdeleted(self._show_hide_action):
                self._show_hide_action = None
                return
            if is_visible:
                self._show_hide_action.setText("Hide Window")
                self._show_hide_action.setIcon(get_icon("fa5s.window-minimize"))
            else:
                self._show_hide_action.setText("Show Window")
                self._show_hide_action.setIcon(get_icon("fa5s.window-restore"))
        except RuntimeError:
            self._show_hide_action = None

    def update_theme(self, theme_mode: str | None = None) -> None:
        """Update tray menu icons on theme change."""
        if self._is_closed:
            return
        if self._show_hide_action is not None:
            try:
                if sip.isdeleted(self._show_hide_action):
                    self._show_hide_action = None
                else:
                    icon_name = "fa5s.window-minimize" if self._is_window_visible else "fa5s.window-restore"
                    self._show_hide_action.setIcon(get_icon(icon_name, theme_mode=theme_mode))
            except RuntimeError:
                self._show_hide_action = None
        if self._mute_action is not None:
            try:
                if sip.isdeleted(self._mute_action):
                    self._mute_action = None
                elif not self._is_muted:
                    self._mute_action.setIcon(get_icon("fa5s.microphone-slash", theme_mode=theme_mode))
            except RuntimeError:
                self._mute_action = None
        if self._settings_action is not None:
            try:
                if sip.isdeleted(self._settings_action):
                    self._settings_action = None
                else:
                    self._settings_action.setIcon(get_icon("fa5s.cog", theme_mode=theme_mode))
            except RuntimeError:
                self._settings_action = None

    @staticmethod
    def is_available() -> bool:
        """Check if system tray is supported and available on host OS."""
        return QSystemTrayIcon.isSystemTrayAvailable()

    def show_message(
        self,
        title: str,
        message: str,
        icon: QSystemTrayIcon.MessageIcon = QSystemTrayIcon.MessageIcon.Information,
        timeout_ms: int = 3000,
    ) -> None:
        """Show a system tray balloon notification."""
        if self._is_closed:
            return
        try:
            if not sip.isdeleted(self._tray_icon) and self._tray_icon.isVisible():
                self._tray_icon.showMessage(title, message, icon, timeout_ms)
        except RuntimeError as exc:
            # Qt boundary: underlying C++ QSystemTrayIcon deleted during shutdown
            _logger.debug("Tray icon deleted during showMessage: %s", exc)

    def close(self) -> None:
        """Hide and cleanly tear down tray icon and context menu."""
        self._is_closed = True
        try:
            if not sip.isdeleted(self._tray_icon):
                self._tray_icon.hide()
        except RuntimeError as exc:
            # Qt boundary: underlying C++ QSystemTrayIcon deleted during shutdown
            _logger.debug("Tray icon deleted during close: %s", exc)

        try:
            if not sip.isdeleted(self._menu):
                self._menu.clear()
                self._menu.deleteLater()
        except RuntimeError as exc:
            # Qt boundary: underlying C++ QMenu deleted during shutdown
            _logger.debug("Tray menu deleted during close: %s", exc)

        self._show_hide_action = None
        self._mute_action = None
        self._settings_action = None
        self._quit_action = None
