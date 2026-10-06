"""Reusable labelled parameter slider with float precision, numeric-only value input, and configurable steps."""
from __future__ import annotations

from PyQt6.QtCore import QRegularExpression, Qt, pyqtSignal
from PyQt6.QtGui import QKeyEvent, QRegularExpressionValidator
from PyQt6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QSizePolicy,
    QSlider,
    QWidget,
)

from ui.accessibility import announce


class ValueBox(QLineEdit):
    """Editable numeric value box that strictly accepts numbers and supports Up/Down arrow tweaking."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        fm = self.fontMetrics()
        min_w = fm.horizontalAdvance("-000.00") + 14
        self.setMinimumWidth(min_w)
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        self.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

        # Hide from accessibility tree so NVDA doesn't read text changes;
        # slider value is announced explicitly via announce().
        self.setAccessibleName("")
        self.setAccessibleDescription("")

        # Strictly allow numbers only (optional leading minus, digits, optional decimal point, digits)
        regex = QRegularExpression(r"^-?\d*\.?\d*$")
        self.setValidator(QRegularExpressionValidator(regex, self))

        self.setStyleSheet(
            """
            QLineEdit {
                background-color: #161b22;
                color: #e6edf3;
                font-size: 12px;
                font-weight: 600;
                border: 1px solid #30363d;
                border-radius: 4px;
                padding: 1px 4px;
            }
            QLineEdit:hover {
                border: 1px solid #8b949e;
            }
            QLineEdit:focus {
                border: 1px solid #58a6ff;
                background-color: #0d1117;
                color: #ffffff;
            }
            """
        )

    def keyPressEvent(self, event: QKeyEvent) -> None:  # noqa: N802
        if event.key() == Qt.Key.Key_Up:
            parent = self.parentWidget()
            if isinstance(parent, ParamSlider):
                parent.step_up()
                return
        elif event.key() == Qt.Key.Key_Down:
            parent = self.parentWidget()
            if isinstance(parent, ParamSlider):
                parent.step_down()
                return
        super().keyPressEvent(event)


class AccessibleSlider(QSlider):
    """Custom slider that reserves Up / Down arrow keys for navigating between options,
    while Left / Right arrow keys adjust the parameter value."""

    def keyPressEvent(self, event: QKeyEvent) -> None:  # noqa: N802
        if event.key() == Qt.Key.Key_Down:
            card = self._find_card()
            if card and hasattr(card, "navigate_option_down"):
                if card.navigate_option_down(self):
                    event.accept()
                    return
        elif event.key() == Qt.Key.Key_Up:
            card = self._find_card()
            if card and hasattr(card, "navigate_option_up"):
                if card.navigate_option_up(self):
                    event.accept()
                    return
        super().keyPressEvent(event)

    def _find_card(self) -> QWidget | None:
        w = self.parentWidget()
        while w is not None:
            if hasattr(w, "navigate_option_down"):
                return w
            w = w.parentWidget()
        return None

    def mouseDoubleClickEvent(self, event) -> None:  # noqa: N802
        parent = self.parentWidget()
        if isinstance(parent, ParamSlider):
            parent.reset_to_default()
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def wheelEvent(self, event) -> None:  # noqa: N802
        delta = event.angleDelta().y()
        parent = self.parentWidget()
        if isinstance(parent, ParamSlider):
            if delta > 0:
                parent.step_up()
            elif delta < 0:
                parent.step_down()
            event.accept()
            return
        super().wheelEvent(event)


class ParamSlider(QWidget):
    """Horizontal slider with a parameter label on the left, an expanding slider in the center,
    and a numeric-only editable input box + separate unit label on the right.

    Parameters
    ----------
    label : str
        Human-readable parameter name shown on the left.
    min_val, max_val : float
        The inclusive bounds of the parameter range.
    default : float
        Initial slider position.
    step : float
        Smallest increment the user can select.
    suffix : str
        Unit string shown in a separate unit label beside the value box (e.g. ``"dB"``).
    decimals : int
        Number of decimal places in the numeric readout and the internal scale factor.
    parent : QWidget | None
        Parent widget.
    single_step : float | None
        Step increment for arrow keys in value units. If None, defaults to 1 tick.
    display_as_percent : bool
        If True, displays value scaled 0 to 100 in the UI (for true percentage parameters like volume),
        while maintaining underlying normalized value range (e.g. 0.0 to 1.0).
    """

    value_changed = pyqtSignal(float)

    def __init__(
        self,
        label: str,
        min_val: float,
        max_val: float,
        default: float,
        step: float = 0.1,
        suffix: str = "",
        decimals: int = 1,
        parent: QWidget | None = None,
        single_step: float | None = None,
        display_as_percent: bool = False,
    ) -> None:
        super().__init__(parent)
        super().setAccessibleName("")
        super().setAccessibleDescription("")
        self._min = float(min_val)
        self._max = float(max_val)
        self._step = float(step)
        self._suffix = suffix
        self._decimals = decimals
        self._default = float(default)
        self._display_as_percent = display_as_percent
        self._display_decimals = max(0, decimals - 2) if display_as_percent else decimals
        self._updating = False  # guard against re-entrant emission

        self._scale = 10 ** decimals  # float → int mapping factor

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 2, 0, 2)
        layout.setSpacing(6)

        fm = self.fontMetrics()
        min_label_w = max(90, fm.horizontalAdvance("M" * 12))
        self._label = QLabel(label)
        self._label.setAccessibleName("")
        self._label.setAccessibleDescription("")
        self._label.setMinimumWidth(min_label_w)
        self._label.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        self._label.setStyleSheet("color: #8b949e; font-size: 12px;")
        layout.addWidget(self._label)

        self._slider = AccessibleSlider(Qt.Orientation.Horizontal)
        self._slider.setMinimum(int(round(self._min * self._scale)))
        self._slider.setMaximum(int(round(self._max * self._scale)))
        self._slider.setAccessibleName(label)

        if single_step is not None:
            self.set_single_step(single_step)
        else:
            self._single_step = None
            self._slider.setSingleStep(1)
            self._slider.setPageStep(max(10, int(round(step * self._scale * 10))))

        self._slider.setValue(int(round(default * self._scale)))
        self._slider.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        layout.addWidget(self._slider)

        # Right-side container for numeric input box + separate unit label
        val_row = QHBoxLayout()
        val_row.setContentsMargins(0, 0, 0, 0)
        val_row.setSpacing(4)

        self._value_box = ValueBox(self)
        self._value_box.setAccessibleName("")
        self._value_box.setAccessibleDescription("")
        self._value_label = self._value_box  # alias for backwards compatibility
        val_row.addWidget(self._value_box)

        trimmed_suffix = self._suffix.strip()
        self._unit_label = QLabel(trimmed_suffix)
        self._unit_label.setObjectName("ParamUnit")
        self._unit_label.setStyleSheet("color: #8b949e; font-size: 11px; font-weight: 500;")
        self._unit_label.setSizePolicy(QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Fixed)
        self._unit_label.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        self._unit_label.setAccessibleName("")
        self._unit_label.setAccessibleDescription("")
        if not trimmed_suffix:
            self._unit_label.setVisible(False)
        val_row.addWidget(self._unit_label)

        layout.addLayout(val_row)

        QWidget.setTabOrder(self._slider, self._value_box)

        self._update_readout(default)
        self._slider.valueChanged.connect(self._on_slider_changed)
        self._value_box.editingFinished.connect(self._on_text_edited)

    def setAccessibleName(self, name: str) -> None:  # noqa: N802
        super().setAccessibleName("")
        self._slider.setAccessibleName(name)

    def accessibleName(self) -> str:  # noqa: N802
        return ""

    def setAccessibleDescription(self, desc: str) -> None:  # noqa: N802
        super().setAccessibleDescription("")
        self._slider.setAccessibleDescription(desc)

    def accessibleDescription(self) -> str:  # noqa: N802
        return ""

    @property
    def slider_widget(self) -> QSlider:
        return self._slider

    @property
    def value_box_widget(self) -> ValueBox:
        return self._value_box

    # -- internal -----------------------------------------------------------

    def _on_slider_changed(self, int_value: int) -> None:
        if self._updating:
            return
        value = int_value / self._scale
        self._update_readout(value)
        self.value_changed.emit(value)

    def _update_readout(self, value: float) -> str:
        if self._display_as_percent:
            pct = value * 100.0
            text = f"{pct:.{self._display_decimals}f}"
            self._value_box.setText(text)
            self._slider.setAccessibleDescription(f"{text}%")
        else:
            text = f"{value:.{self._decimals}f}"
            self._value_box.setText(text)
            unit = f" {self._suffix.strip()}" if self._suffix.strip() else ""
            self._slider.setAccessibleDescription(f"{text}{unit}")
        return text

    def _parse_input_text(self, text: str) -> float | None:
        text = text.strip()
        if not text:
            return None
        try:
            val = float(text)
        except ValueError:
            return None

        if self._display_as_percent:
            return val / 100.0
        return val

    def _on_text_edited(self) -> None:
        parsed = self._parse_input_text(self._value_box.text())
        if parsed is None:
            self._update_readout(self.value())
            return
        clamped = max(self._min, min(self._max, parsed))
        int_val = int(round(clamped * self._scale))
        if self._slider.value() == int_val:
            self._update_readout(clamped)
        else:
            self._slider.setValue(int_val)

    # -- public API ---------------------------------------------------------

    def reset_to_default(self) -> None:
        """Reset parameter slider to its default value and notify listeners."""
        clamped = max(self._min, min(self._max, self._default))
        self._updating = False
        int_val = int(round(clamped * self._scale))
        self._slider.setValue(int_val)
        self._update_readout(clamped)
        self.value_changed.emit(clamped)

    def step_up(self) -> None:
        """Step the slider up by singleStep."""
        step = self._slider.singleStep()
        self._slider.setValue(min(self._slider.maximum(), self._slider.value() + step))

    def step_down(self) -> None:
        """Step the slider down by singleStep."""
        step = self._slider.singleStep()
        self._slider.setValue(max(self._slider.minimum(), self._slider.value() - step))

    def set_single_step(self, step: float) -> None:
        """Set the arrow-key increment in value units."""
        self._single_step = float(step)
        ticks = max(1, int(round(step * self._scale)))
        self._slider.setSingleStep(ticks)
        self._slider.setPageStep(max(1, ticks * 10))

    def single_step(self) -> float:
        """Return the arrow-key increment in value units."""
        if self._single_step is not None:
            return self._single_step
        return self._slider.singleStep() / self._scale

    def set_suffix(self, suffix: str) -> None:
        """Update suffix string and unit label visibility."""
        self._suffix = suffix
        trimmed = suffix.strip()
        self._unit_label.setText(trimmed)
        self._unit_label.setVisible(bool(trimmed))

    def set_value(self, value: float) -> None:
        """Set the slider position programmatically **without** emitting
        ``value_changed`` (avoids circular config→widget→config loops)."""
        self._updating = True
        clamped = max(self._min, min(self._max, value))
        self._slider.setValue(int(round(clamped * self._scale)))
        self._update_readout(clamped)
        self._updating = False

    def value(self) -> float:
        """Return the current slider position as a float."""
        return self._slider.value() / self._scale
