"""Animated pill-shaped toggle switch widget for enable / disable controls."""
from __future__ import annotations

from PyQt6.QtCore import (
    QEasingCurve,
    QPropertyAnimation,
    QRectF,
    QSize,
    Qt,
    pyqtProperty,
    pyqtSignal,
)
from PyQt6.QtGui import QBrush, QColor, QPainter
from PyQt6.QtWidgets import QAbstractButton, QSizePolicy


class ToggleSwitch(QAbstractButton):
    """A pill-shaped animated toggle (≥ 52 × 28 px, well above 44 px target)."""

    toggled_signal = pyqtSignal(bool)

    _TRACK_W = 52
    _TRACK_H = 28
    _HANDLE_D = 22
    _MARGIN = 3

    _COLOR_ON = QColor("#2ea043")
    _COLOR_OFF = QColor("#484f58")
    _COLOR_HANDLE = QColor("#ffffff")

    def __init__(self, parent=None, *, checked: bool = False) -> None:
        super().__init__(parent)
        self.setCheckable(True)
        self.setChecked(checked)

        self._pos: float = 1.0 if checked else 0.0

        self._anim = QPropertyAnimation(self, b"handle_position", self)
        self._anim.setDuration(150)
        self._anim.setEasingCurve(QEasingCurve.Type.InOutCubic)

        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.clicked.connect(self._on_clicked)

    # -- Qt property for animation ------------------------------------------

    @pyqtProperty(float)
    def handle_position(self) -> float:  # noqa: D401
        return self._pos

    @handle_position.setter
    def handle_position(self, value: float) -> None:
        self._pos = value
        self.update()

    # -- size ---------------------------------------------------------------

    def sizeHint(self) -> QSize:
        return QSize(self._TRACK_W, self._TRACK_H)

    def minimumSizeHint(self) -> QSize:
        return QSize(self._TRACK_W, self._TRACK_H)

    # -- interaction --------------------------------------------------------

    def _on_clicked(self) -> None:
        self._animate(self.isChecked())
        self.toggled_signal.emit(self.isChecked())

    def _animate(self, checked: bool) -> None:
        self._anim.stop()
        self._anim.setStartValue(self._pos)
        self._anim.setEndValue(1.0 if checked else 0.0)
        self._anim.start()

    def set_checked_no_signal(self, checked: bool) -> None:
        """Update the visual state without emitting ``toggled_signal``."""
        self.blockSignals(True)
        self.setChecked(checked)
        self.blockSignals(False)
        self._pos = 1.0 if checked else 0.0
        self.update()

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
        p.drawRoundedRect(QRectF(0, 0, self._TRACK_W, self._TRACK_H),
                          self._TRACK_H / 2, self._TRACK_H / 2)

        # Handle
        x = self._MARGIN + t * (self._TRACK_W - self._HANDLE_D - 2 * self._MARGIN)
        y = (self._TRACK_H - self._HANDLE_D) / 2
        p.setBrush(QBrush(self._COLOR_HANDLE))
        p.drawEllipse(QRectF(x, y, self._HANDLE_D, self._HANDLE_D))

        p.end()
