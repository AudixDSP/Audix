"""Animated pill-shaped toggle switch widget for enable / disable controls."""

from __future__ import annotations

from PyQt6.QtCore import (  # type: ignore[attr-defined]
    QEasingCurve,
    QPropertyAnimation,
    QRectF,
    QSize,
    Qt,
    pyqtProperty,
    pyqtSignal,
)
from PyQt6.QtGui import QBrush, QColor, QKeyEvent, QPainter, QPen
from PyQt6.QtWidgets import QAbstractButton, QSizePolicy

from ui.protocols import KeyboardNavigable, find_typed_ancestor


class ToggleSwitch(QAbstractButton):
    """A pill-shaped animated toggle (≥ 52 × 28 px, accessible with keyboard and screen readers)."""

    toggled_signal = pyqtSignal(bool)

    show_focus_indicator: bool = False
    focus_indicator_color: QColor = QColor("#58a6ff")

    _TRACK_W = 52
    _TRACK_H = 28
    _HANDLE_D = 22
    _MARGIN = 3

    _COLOR_ON = QColor("#2ea043")
    _COLOR_OFF = QColor("#484f58")
    _COLOR_HANDLE = QColor("#ffffff")

    def __init__(self, parent=None, *, checked: bool = False, nav_container: KeyboardNavigable | None = None) -> None:
        super().__init__(parent)
        self.setCheckable(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self._nav_container = nav_container

        self._pos: float = 1.0 if checked else 0.0

        self._anim = QPropertyAnimation(self, b"handle_position", self)
        self._anim.setDuration(150)
        self._anim.setEasingCurve(QEasingCurve.Type.InOutCubic)

        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.clicked.connect(self._on_clicked)
        self.setChecked(checked)
        self._update_accessibility_state()

    # -- Accessibility ------------------------------------------------------

    def _update_accessibility_state(self) -> None:
        self.setAccessibleDescription("On" if self.isChecked() else "Off")

    # -- Qt property for animation ------------------------------------------

    @pyqtProperty(float)
    def handle_position(self) -> float:  # noqa: D401
        return self._pos

    @handle_position.setter  # type: ignore[no-redef]
    def handle_position(self, value: float) -> None:
        self._pos = value
        self.update()

    # -- size ---------------------------------------------------------------

    def sizeHint(self) -> QSize:
        return QSize(self._TRACK_W, self._TRACK_H)

    def minimumSizeHint(self) -> QSize:
        return QSize(self._TRACK_W, self._TRACK_H)

    # -- interaction --------------------------------------------------------

    def setChecked(self, checked: bool) -> None:  # noqa: N802
        super().setChecked(checked)
        self._pos = 1.0 if checked else 0.0
        self._update_accessibility_state()
        self.update()

    def _on_clicked(self) -> None:
        self._update_accessibility_state()
        self._animate(self.isChecked())
        self.toggled_signal.emit(self.isChecked())

    def animate(self, checked: bool) -> None:
        self._animate(checked)

    def set_checked_animated(self, checked: bool) -> None:
        """Update checked state and run transition animation."""
        super().setChecked(checked)
        self._update_accessibility_state()
        self._animate(checked)

    def _animate(self, checked: bool) -> None:
        self._anim.stop()
        self._anim.setStartValue(self._pos)
        self._anim.setEndValue(1.0 if checked else 0.0)
        self._anim.start()

    def set_checked_no_signal(self, checked: bool) -> None:
        """Update the visual state without emitting ``toggled_signal``."""
        self.blockSignals(True)
        super().setChecked(checked)
        self.blockSignals(False)
        self._pos = 1.0 if checked else 0.0
        self._update_accessibility_state()
        self.update()

    def keyPressEvent(self, event: QKeyEvent | None) -> None:  # noqa: N802
        if event is None:
            return
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_Space):
            self.toggle()
            self._on_clicked()
            event.accept()
            return
        elif event.key() == Qt.Key.Key_Down:
            container = self.nav_container
            if isinstance(container, KeyboardNavigable) and container.navigate_option_down(self):
                event.accept()
                return
        elif event.key() == Qt.Key.Key_Up:
            container = self.nav_container
            if isinstance(container, KeyboardNavigable) and container.navigate_option_up(self):
                event.accept()
                return
        super().keyPressEvent(event)

    def set_nav_container(self, container: KeyboardNavigable | None) -> None:
        """Explicitly set the keyboard navigation container."""
        self._nav_container = container

    @property
    def nav_container(self) -> KeyboardNavigable | None:
        """Resolve the navigation container via explicit reference or typed ancestor lookup."""
        if self._nav_container is not None:
            return self._nav_container
        return find_typed_ancestor(self, KeyboardNavigable)

    # -- painting -----------------------------------------------------------

    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)

        # Track — interpolate colour between off → on.
        t = self._pos
        r = int(self._COLOR_OFF.red() + (self._COLOR_ON.red() - self._COLOR_OFF.red()) * t)
        g = int(self._COLOR_OFF.green() + (self._COLOR_ON.green() - self._COLOR_OFF.green()) * t)
        b = int(self._COLOR_OFF.blue() + (self._COLOR_ON.blue() - self._COLOR_OFF.blue()) * t)

        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QBrush(QColor(r, g, b)))
        p.drawRoundedRect(QRectF(0, 0, self._TRACK_W, self._TRACK_H), self._TRACK_H / 2, self._TRACK_H / 2)

        # High-contrast focus outline when keyboard-focused (if enabled)
        if self.hasFocus() and ToggleSwitch.show_focus_indicator:
            focus_col = ToggleSwitch.focus_indicator_color
            p.setPen(QPen(focus_col, 2))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRoundedRect(
                QRectF(1, 1, self._TRACK_W - 2, self._TRACK_H - 2),
                (self._TRACK_H - 2) / 2,
                (self._TRACK_H - 2) / 2,
            )
            p.setPen(Qt.PenStyle.NoPen)

        # Handle
        x = self._MARGIN + t * (self._TRACK_W - self._HANDLE_D - 2 * self._MARGIN)
        y = (self._TRACK_H - self._HANDLE_D) / 2
        p.setBrush(QBrush(self._COLOR_HANDLE))
        p.drawEllipse(QRectF(x, y, self._HANDLE_D, self._HANDLE_D))

        p.end()
