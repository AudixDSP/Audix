"""Reusable labelled parameter slider with float precision, numeric-only value input, and configurable steps."""

from __future__ import annotations

from PyQt6.QtCore import QEvent, QSize, Qt, pyqtSignal
from PyQt6.QtGui import QKeyEvent
from PyQt6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QSizePolicy,
    QSlider,
    QStackedWidget,
    QWidget,
)

from ui.protocols import KeyboardNavigable, find_typed_ancestor


class ValueBox(QStackedWidget):
    """Dual-mode parameter value box: displays as a styled readout label, and transforms
    into an editable numeric text box upon double-click or Enter key on the slider.
    """

    editingFinished = pyqtSignal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("ParamValueStack")
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self._focus_target: QWidget | None = None
        self._update_fixed_width()

        # 1. Readout Label (View Mode)
        self._label = QLabel("", self)
        self._label.setObjectName("ParamValueReadout")
        self._label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self._label.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._label.setAccessibleName("")
        self._label.setAccessibleDescription("")

        # 2. Line Edit (Edit Mode)
        self._edit = QLineEdit("", self)
        self._edit.setObjectName("ParamValueReadout")
        self._edit.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self._edit.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self._edit.setAccessibleName("Parameter Value Input")

        self.addWidget(self._label)
        self.addWidget(self._edit)
        self.setCurrentIndex(0)

        self._edit.editingFinished.connect(self._on_edit_finished)

    def _compute_fixed_width(self) -> int:
        """Compute a DPI- and font-aware fixed width for the numeric readout box."""
        fm = self.fontMetrics()
        return fm.horizontalAdvance("-0000.00") + fm.horizontalAdvance("00")

    def _update_fixed_width(self) -> None:
        self.setFixedWidth(self._compute_fixed_width())
        self.updateGeometry()

    def sizeHint(self) -> QSize:  # noqa: N802
        base = super().sizeHint()
        return QSize(self._compute_fixed_width(), base.height())

    def minimumSizeHint(self) -> QSize:  # noqa: N802
        base = super().minimumSizeHint()
        return QSize(self._compute_fixed_width(), base.height())

    def changeEvent(self, a0: QEvent | None) -> None:  # noqa: N802
        super().changeEvent(a0)
        if a0 is not None and a0.type() in (QEvent.Type.FontChange, QEvent.Type.StyleChange):
            self._update_fixed_width()

    def set_focus_proxy_target(self, target: QWidget | None) -> None:
        """Store the widget to restore focus to when inline numeric editing closes."""
        self._focus_target = target

    def text(self) -> str:
        """Return the current displayed text."""
        if self.currentIndex() == 1:
            return self._edit.text()
        return self._label.text()

    def setText(self, text: str) -> None:  # noqa: N802
        """Set text on both readout and line edit."""
        self._label.setText(text)
        if self.currentIndex() == 0:
            self._edit.setText(text)

    def setReadOnly(self, ro: bool) -> None:  # noqa: N802
        self._edit.setReadOnly(ro)

    def is_editing(self) -> bool:
        return self.currentIndex() == 1

    def start_edit(self) -> None:
        """Switch to edit mode, focus line edit, and select all text."""
        self._edit.setText(self._label.text())
        self.setCurrentIndex(1)
        self._edit.setFocus(Qt.FocusReason.OtherFocusReason)
        self._edit.selectAll()

    def finish_edit(self) -> None:
        """Switch back to display label mode, emit editingFinished, and restore slider focus if active."""
        if self.currentIndex() == 1:
            restore_focus = self._edit.hasFocus()
            self.editingFinished.emit()
            self.setCurrentIndex(0)
            if restore_focus and self._focus_target is not None:
                self._focus_target.setFocus(Qt.FocusReason.OtherFocusReason)

    def cancel_edit(self) -> None:
        """Cancel editing, revert text back to label text, and restore slider focus if active."""
        if self.currentIndex() == 1:
            restore_focus = self._edit.hasFocus()
            self._edit.setText(self._label.text())
            self.setCurrentIndex(0)
            if restore_focus and self._focus_target is not None:
                self._focus_target.setFocus(Qt.FocusReason.OtherFocusReason)

    def _on_edit_finished(self) -> None:
        if self.currentIndex() == 1:
            self.finish_edit()

    def keyPressEvent(self, a0: QKeyEvent | None) -> None:  # noqa: N802
        if a0 is None:
            return
        if a0.key() == Qt.Key.Key_Escape:
            self.cancel_edit()
            a0.accept()
            return
        super().keyPressEvent(a0)

    def mouseDoubleClickEvent(self, a0) -> None:  # noqa: N802
        self.start_edit()
        if a0 is not None:
            a0.accept()

    def wheelEvent(self, a0) -> None:  # noqa: N802
        if a0 is not None:
            a0.ignore()


class AccessibleSlider(QSlider):
    """Custom slider that reserves Up / Down arrow keys for navigating between options,
    while Left / Right arrow keys adjust the parameter value, and Enter activates direct numeric entry."""

    def __init__(
        self,
        orientation: Qt.Orientation = Qt.Orientation.Horizontal,
        parent: QWidget | None = None,
        nav_container: KeyboardNavigable | None = None,
    ) -> None:
        super().__init__(orientation, parent)
        self._nav_container = nav_container

    def set_nav_container(self, container: KeyboardNavigable | None) -> None:
        """Explicitly set the keyboard navigation container to avoid parent hierarchy crawling."""
        self._nav_container = container

    @property
    def nav_container(self) -> KeyboardNavigable | None:
        """Resolve the navigation container via explicit reference or typed ancestor lookup."""
        if self._nav_container is not None:
            return self._nav_container
        parent = self.parentWidget()
        if isinstance(parent, ParamSlider) and parent.nav_container is not None:
            return parent.nav_container
        return find_typed_ancestor(self, KeyboardNavigable)

    def keyPressEvent(self, ev: QKeyEvent | None) -> None:  # noqa: N802
        event = ev
        if event is None:
            return
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            parent = self.parentWidget()
            if isinstance(parent, ParamSlider):
                parent.value_box_widget.start_edit()
                event.accept()
                return
        elif event.key() == Qt.Key.Key_Down:
            card = self.nav_container
            if isinstance(card, KeyboardNavigable) and card.navigate_option_down(self):
                event.accept()
                return
        elif event.key() == Qt.Key.Key_Up:
            card = self.nav_container
            if isinstance(card, KeyboardNavigable) and card.navigate_option_up(self):
                event.accept()
                return
        super().keyPressEvent(event)

    def mouseDoubleClickEvent(self, a0) -> None:  # noqa: N802
        if a0 is not None:
            a0.ignore()

    def wheelEvent(self, e) -> None:  # noqa: N802
        if e is not None:
            e.ignore()


class ParamSlider(QWidget):
    """Horizontal slider with a parameter label on the left, an expanding slider in the center,
    and a numeric-only editable input box + separate unit label on the right.

    Parameters
    ----------
    label : str
        Human-readable parameter name shown on the left.
    min_val, max_val : float
        The inclusive bounds of the parameter range.
    initial : float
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
    nav_container : KeyboardNavigable | None
        Explicit container for Up/Down arrow micro-navigation.
    """

    value_changed = pyqtSignal(float)

    def mouseDoubleClickEvent(self, a0) -> None:  # noqa: N802
        if a0 is not None:
            a0.ignore()

    def wheelEvent(self, a0) -> None:  # noqa: N802
        if a0 is not None:
            a0.ignore()

    def __init__(
        self,
        label: str,
        min_val: float,
        max_val: float,
        initial: float = 0.0,
        step: float = 0.1,
        suffix: str = "",
        decimals: int = 1,
        parent: QWidget | None = None,
        single_step: float | None = None,
        display_as_percent: bool = False,
        nav_container: KeyboardNavigable | None = None,
    ) -> None:
        super().__init__(parent)
        super().setAccessibleName("")
        super().setAccessibleDescription("")
        self._min = float(min_val)
        self._max = float(max_val)
        self._step = float(step)
        self._suffix = suffix
        self._decimals = decimals
        self._display_as_percent = display_as_percent
        self._display_decimals = max(0, decimals - 2) if display_as_percent else decimals
        self._updating = False  # guard against re-entrant emission
        self._nav_container = nav_container

        self._scale = 10**decimals  # float → int mapping factor

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 2, 0, 2)
        layout.setSpacing(6)

        fm = self.fontMetrics()
        min_label_w = max(90, fm.horizontalAdvance("M" * 12))
        self._label = QLabel(label)
        self._label.setObjectName("ParamLabel")
        self._label.setAccessibleName("")
        self._label.setAccessibleDescription("")
        self._label.setMinimumWidth(min_label_w)
        self._label.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        layout.addWidget(self._label)

        self._slider = AccessibleSlider(Qt.Orientation.Horizontal, nav_container=nav_container)
        self._slider.setMinimum(int(round(self._min * self._scale)))
        self._slider.setMaximum(int(round(self._max * self._scale)))
        self._slider.setAccessibleName(label)

        effective_step = single_step if single_step is not None else step
        self.set_single_step(effective_step)

        self._slider.setValue(int(round(initial * self._scale)))
        self._slider.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        layout.addWidget(self._slider, stretch=1)

        # Right-side container for numeric input box + separate unit label
        val_row = QHBoxLayout()
        val_row.setContentsMargins(0, 0, 0, 0)
        val_row.setSpacing(4)

        self._value_box = ValueBox(self)
        self._value_box.setAccessibleName("")
        self._value_box.setAccessibleDescription("")
        val_row.addWidget(self._value_box)

        trimmed_suffix = self._suffix.strip()
        self._unit_label = QLabel(trimmed_suffix)
        self._unit_label.setObjectName("ParamUnit")
        self._unit_label.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self._unit_label.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        self._unit_label.setAccessibleName("")
        self._unit_label.setAccessibleDescription("")
        if not trimmed_suffix:
            self._unit_label.setVisible(False)
        val_row.addWidget(self._unit_label)

        layout.addLayout(val_row)

        self._value_box.set_focus_proxy_target(self._slider)

        self._update_readout(initial)
        self._slider.valueChanged.connect(self._on_slider_changed)
        self._value_box.editingFinished.connect(self._on_text_edited)

    def setAccessibleName(self, name: str | None) -> None:  # noqa: N802
        super().setAccessibleName("")
        self._slider.setAccessibleName(name)

    def accessibleName(self) -> str:  # noqa: N802
        return ""

    def setAccessibleDescription(self, description: str | None) -> None:  # noqa: N802
        super().setAccessibleDescription("")
        self._slider.setAccessibleDescription(description)

    def accessibleDescription(self) -> str:  # noqa: N802
        return self._slider.accessibleDescription()

    @property
    def minimum(self) -> float:
        """Minimum allowable parameter value."""
        return self._min

    @property
    def maximum(self) -> float:
        """Maximum allowable parameter value."""
        return self._max

    @property
    def label_widget(self) -> QLabel:
        return self._label

    def set_label_visible(self, visible: bool) -> None:
        """Show or hide the leading parameter label."""
        self._label.setVisible(bool(visible))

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
        else:
            text = f"{value:.{self._decimals}f}"
            self._value_box.setText(text)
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
        ``value_changed`` (avoids circular config -> widget -> config loops)."""
        self._updating = True
        clamped = max(self._min, min(self._max, value))
        self._slider.setValue(int(round(clamped * self._scale)))
        self._update_readout(clamped)
        self._updating = False

    def value(self) -> float:
        """Return the current slider position as a float."""
        return self._slider.value() / self._scale

    @property
    def nav_container(self) -> KeyboardNavigable | None:
        """Resolve the navigation container for this slider."""
        return self._nav_container

    def set_nav_container(self, container: KeyboardNavigable | None) -> None:
        """Set the arrow-key micro-navigation container directly."""
        self._nav_container = container
        self._slider.set_nav_container(container)
