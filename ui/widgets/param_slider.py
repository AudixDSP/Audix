"""Reusable labelled parameter slider with float precision and touch-friendly sizing."""
from __future__ import annotations

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import QHBoxLayout, QLabel, QSlider, QSizePolicy, QWidget


class ParamSlider(QWidget):
    """Horizontal slider with a name label on the left and a value readout on
    the right.  Internally maps a continuous float range to integer QSlider
    ticks so that Qt's built-in keyboard / mouse interaction works as expected.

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
        Unit string appended to the numeric readout (e.g. ``" dB"``).
    decimals : int
        Number of decimal places in the readout and the internal scale factor.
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
    ) -> None:
        super().__init__(parent)
        self._min = min_val
        self._max = max_val
        self._step = step
        self._suffix = suffix
        self._decimals = decimals
        self._updating = False  # guard against re-entrant emission

        self._scale = 10 ** decimals  # float → int mapping factor

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 2, 0, 2)

        self._label = QLabel(label)
        self._label.setFixedWidth(140)
        self._label.setStyleSheet("color: #8b949e; font-size: 12px;")
        layout.addWidget(self._label)

        self._slider = QSlider(Qt.Orientation.Horizontal)
        self._slider.setMinimum(int(min_val * self._scale))
        self._slider.setMaximum(int(max_val * self._scale))
        self._slider.setSingleStep(max(1, int(step * self._scale)))
        self._slider.setPageStep(max(1, int(step * self._scale * 10)))
        self._slider.setValue(int(default * self._scale))
        self._slider.setMinimumHeight(44)
        self._slider.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        layout.addWidget(self._slider)

        self._value_label = QLabel()
        self._value_label.setFixedWidth(75)
        self._value_label.setAlignment(
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        )
        self._value_label.setStyleSheet("color: #e6edf3; font-size: 12px; font-weight: bold;")
        layout.addWidget(self._value_label)

        self._update_readout(default)
        self._slider.valueChanged.connect(self._on_slider_changed)

    # -- internal -----------------------------------------------------------

    def _on_slider_changed(self, int_value: int) -> None:
        if self._updating:
            return
        value = int_value / self._scale
        self._update_readout(value)
        self.value_changed.emit(value)

    def _update_readout(self, value: float) -> None:
        self._value_label.setText(f"{value:.{self._decimals}f}{self._suffix}")

    # -- public API ---------------------------------------------------------

    def set_value(self, value: float) -> None:
        """Set the slider position programmatically **without** emitting
        ``value_changed`` (avoids circular config→widget→config loops)."""
        self._updating = True
        clamped = max(self._min, min(self._max, value))
        self._slider.setValue(int(clamped * self._scale))
        self._update_readout(clamped)
        self._updating = False

    def value(self) -> float:
        """Return the current slider position as a float."""
        return self._slider.value() / self._scale
