"""Abstract base class for Windows 11-style collapsible DSP filter rack cards (Accordion).

Every concrete filter card (high-pass, compressor, …) inherits from
``BaseFilterCard`` and declares its parameter sliders via ``_add_slider``.
The card header is always visible and clickable to expand / collapse the
underlying parameter container.
"""
from __future__ import annotations

from typing import Any
import qtawesome as qta
from PyQt6.QtCore import QSize, Qt, pyqtSignal
from PyQt6.QtGui import QCursor
from PyQt6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from ui.config_bridge import ConfigBridge
from ui.widgets.param_slider import ParamSlider
from ui.widgets.toggle_switch import ToggleSwitch


class CardHeaderWidget(QWidget):
    """Clickable header bar for a filter card.

    Emits ``clicked`` when the user clicks anywhere on the header bar,
    except its interactive child controls (e.g. ToggleSwitch).
    """

    clicked = pyqtSignal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("CardHeader")
        self.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit()
            event.accept()
        else:
            super().mousePressEvent(event)


class BaseFilterCard(QFrame):
    """Visual Windows 11-style accordion rack-card frame for a DSP filter.

    The header contains a chevron indicator, title, description, and an
    enable/disable toggle. Clicking the header expands or collapses the body.
    """

    def __init__(
        self,
        bridge: ConfigBridge,
        title: str,
        config_prefix: str,
        description: str = "",
        parent: QWidget | None = None,
        initially_expanded: bool = False,
    ) -> None:
        super().__init__(parent)
        self._bridge = bridge
        self._config_prefix = config_prefix
        self._title = title
        self._sliders: dict[str, ParamSlider] = {}
        self._is_expanded = initially_expanded

        self.setObjectName("FilterCard")
        self.setAccessibleName(f"{title} Filter Card")
        self.setFrameShape(QFrame.Shape.StyledPanel)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)

        self._main_layout = QVBoxLayout(self)
        self._main_layout.setContentsMargins(12, 10, 12, 10)
        self._main_layout.setSpacing(6)

        # ── 1. Clickable Header Row ───────────────────────────────────
        self._header = CardHeaderWidget(self)
        self._header.setAccessibleName(f"{title} Header")
        self._header.setToolTip(f"Click to {'collapse' if self._is_expanded else 'expand'} {title} settings")
        header_layout = QHBoxLayout(self._header)
        header_layout.setContentsMargins(8, 6, 8, 6)
        header_layout.setSpacing(12)

        # Chevron indicator
        self._chevron = QLabel()
        self._chevron.setObjectName("ChevronIcon")
        self._chevron.setFixedWidth(16)
        self._chevron.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._update_chevron()
        header_layout.addWidget(self._chevron)

        # Title and Subtitle Column
        title_col = QVBoxLayout()
        title_col.setSpacing(2)

        self._title_label = QLabel(title)
        self._title_label.setObjectName("FilterTitle")
        title_col.addWidget(self._title_label)

        if description:
            desc = QLabel(description)
            desc.setObjectName("FilterDescription")
            title_col.addWidget(desc)

        header_layout.addLayout(title_col)
        header_layout.addStretch()

        # Toggle Switch (clicking toggle won't trigger header expansion)
        self._toggle = ToggleSwitch()
        self._toggle.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self._toggle.setAccessibleName(f"Enable {title} Filter")
        self._toggle.setToolTip(f"Toggle {title} filter on/off")
        header_layout.addWidget(self._toggle)

        self._header.clicked.connect(self.toggle_expanded)
        self._main_layout.addWidget(self._header)

        # ── 2. Separator Line ─────────────────────────────────────────
        self._sep = QFrame()
        self._sep.setFrameShape(QFrame.Shape.HLine)
        self._sep.setObjectName("CardSeparator")
        self._sep.setVisible(self._is_expanded)
        self._main_layout.addWidget(self._sep)

        # ── 3. Collapsible Body Container ─────────────────────────────
        self._body = QWidget()
        self._body.setObjectName("CardBody")
        self._body_layout = QVBoxLayout(self._body)
        self._body_layout.setContentsMargins(8, 6, 8, 4)
        self._body_layout.setSpacing(6)
        self._body.setVisible(self._is_expanded)
        self._main_layout.addWidget(self._body)

        # ── Wiring ────────────────────────────────────────────────────
        self._toggle.toggled_signal.connect(self._on_toggle)
        bridge.config_changed.connect(self._on_config_changed)

    # -- Accordion Expansion ------------------------------------------------

    def _update_chevron(self) -> None:
        icon_name = "fa5s.chevron-down" if self._is_expanded else "fa5s.chevron-right"
        self._chevron.setPixmap(qta.icon(icon_name, color="#8b949e").pixmap(QSize(11, 11)))

    def toggle_expanded(self) -> None:
        """Toggle between expanded and collapsed states."""
        self.set_expanded(not self._is_expanded)

    def set_expanded(self, expanded: bool) -> None:
        """Set expansion state explicitly."""
        self._is_expanded = expanded
        self._update_chevron()
        self._header.setToolTip(f"Click to {'collapse' if self._is_expanded else 'expand'} {self._title} settings")
        self._sep.setVisible(self._is_expanded)
        self._body.setVisible(self._is_expanded)

    @property
    def is_expanded(self) -> bool:
        return self._is_expanded

    # -- Toggle dispatch ----------------------------------------------------

    def _on_toggle(self, enabled: bool) -> None:
        self._bridge.set(f"{self._config_prefix}.enabled", enabled)

    # -- Slider helpers -----------------------------------------------------

    def _add_slider(
        self,
        label: str,
        param_name: str,
        min_val: float,
        max_val: float,
        default: float,
        step: float = 0.1,
        suffix: str = "",
        decimals: int = 1,
        single_step: float | None = None,
        display_as_percent: bool = False,
    ) -> ParamSlider:
        """Create a ``ParamSlider``, add it to the card body, and wire it to
        ``ConfigManager`` via the bridge."""
        slider = ParamSlider(
            label,
            min_val,
            max_val,
            default,
            step=step,
            suffix=suffix,
            decimals=decimals,
            parent=self._body,
            single_step=single_step,
            display_as_percent=display_as_percent,
        )
        self._body_layout.addWidget(slider)
        self._sliders[param_name] = slider

        config_path = f"{self._config_prefix}.{param_name}"
        slider.value_changed.connect(lambda v, p=config_path: self._bridge.set(p, v))
        return slider

    # -- External config change reflection ----------------------------------

    def _on_config_changed(self, path: str, value: Any) -> None:
        if path == "":
            self._handle_full_reset(value)
            return
        if path == f"{self._config_prefix}.enabled":
            self._toggle.set_checked_no_signal(bool(value))
            return
        prefix = f"{self._config_prefix}."
        if path.startswith(prefix):
            param = path[len(prefix):]
            if param in self._sliders:
                self._sliders[param].set_value(float(value))

    def _handle_full_reset(self, snapshot: dict) -> None:
        try:
            section = snapshot
            for key in self._config_prefix.split("."):
                section = section[key]
            if "enabled" in section:
                self._toggle.set_checked_no_signal(bool(section["enabled"]))
            for param_name, slider in self._sliders.items():
                if param_name in section:
                    slider.set_value(float(section[param_name]))
        except (KeyError, TypeError):
            pass

    # -- Initial state loader -----------------------------------------------

    def load_initial_state(self) -> None:
        """Read current config values into widgets."""
        try:
            keys = self._config_prefix.split(".")
            self._toggle.set_checked_no_signal(bool(self._bridge.get(*keys, "enabled", default=False)))
            for param_name, slider in self._sliders.items():
                val = self._bridge.get(*keys, param_name, default=None)
                if val is not None:
                    slider.set_value(float(val))
        except (KeyError, TypeError):
            pass
