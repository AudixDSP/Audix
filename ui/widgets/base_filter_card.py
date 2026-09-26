"""Abstract base class for Windows 11-style collapsible DSP filter rack cards (Accordion).

Every concrete filter card (high-pass, compressor, …) inherits from
``BaseFilterCard`` and declares its parameter sliders via ``_add_slider``.
The card header is always visible and clickable to expand / collapse the
underlying parameter container.
"""
from __future__ import annotations

from typing import Any
import qtawesome as qta
from PyQt6.QtCore import QSize, Qt
from PyQt6.QtGui import QCursor, QKeyEvent, QPainter
from PyQt6.QtWidgets import (
    QAbstractButton,
    QFrame,
    QHBoxLayout,
    QLabel,
    QSizePolicy,
    QStyle,
    QStyleOption,
    QVBoxLayout,
    QWidget,
)

from ui.accessibility import announce
from ui.config_bridge import ConfigBridge
from ui.widgets.param_slider import ParamSlider
from ui.widgets.toggle_switch import ToggleSwitch


class CardHeaderWidget(QAbstractButton):
    """Clickable and keyboard-accessible accordion header button.

    - Up / Down: Navigates focus between filter cards.
    - Right: Expands the card body (announces 'باز شد').
    - Left: Collapses the card body (announces 'جمع شد').
    - Space / Enter: Toggles expansion.
    - Tab: Moves focus into the card's controls (toggle switch, sliders).
    """

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("CardHeader")
        self.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    def paintEvent(self, event) -> None:  # noqa: N802
        opt = QStyleOption()
        opt.initFrom(self)
        p = QPainter(self)
        self.style().drawPrimitive(QStyle.PrimitiveElement.PE_Widget, opt, p, self)

    def keyPressEvent(self, event: QKeyEvent) -> None:  # noqa: N802
        card = self.parentWidget()
        if event.key() == Qt.Key.Key_Right:
            if hasattr(card, "set_expanded"):
                card.set_expanded(True)
            announce("Expanded", self)
            event.accept()
            return
        elif event.key() == Qt.Key.Key_Left:
            if hasattr(card, "set_expanded"):
                card.set_expanded(False)
            announce("Collapsed", self)
            event.accept()
            return
        elif event.key() in (Qt.Key.Key_Space, Qt.Key.Key_Return, Qt.Key.Key_Enter):
            if hasattr(card, "toggle_expanded"):
                card.toggle_expanded()
                event.accept()
                return
        elif event.key() == Qt.Key.Key_Down:
            if hasattr(card, "focus_first_option") and card.is_expanded:
                if card.focus_first_option():
                    event.accept()
                    return
            if hasattr(card, "focus_next_card"):
                card.focus_next_card()
                event.accept()
                return
        elif event.key() == Qt.Key.Key_Up:
            if hasattr(card, "focus_prev_card"):
                card.focus_prev_card()
                event.accept()
                return
        super().keyPressEvent(event)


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
        self._description = description
        self._sliders: dict[str, ParamSlider] = {}
        self._is_expanded = initially_expanded

        self.setObjectName("FilterCard")
        self.setFrameShape(QFrame.Shape.StyledPanel)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self._update_container_accessibility()

        self._main_layout = QVBoxLayout(self)
        self._main_layout.setContentsMargins(12, 10, 12, 10)
        self._main_layout.setSpacing(6)

        # ── 1. Clickable Header Row ───────────────────────────────────
        self._header = CardHeaderWidget(self)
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

        # Toggle Switch (clean standard accessible control)
        self._toggle = ToggleSwitch()
        self._toggle.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self._toggle.setAccessibleName(title)
        header_layout.addWidget(self._toggle)

        self._header.clicked.connect(self.toggle_expanded)
        self._main_layout.addWidget(self._header)
        QWidget.setTabOrder(self._header, self._toggle)
        self._update_header_accessibility()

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

    # -- Accessibility & Focus Navigation Helpers ---------------------------

    def _update_container_accessibility(self) -> None:
        announce = bool(self._bridge.get("ui", "accessibility", "announce_containers", default=False))
        self.setAccessibleName(f"{self._title} Filter Card" if announce else "")

    def _update_header_accessibility(self) -> None:
        self._header.setAccessibleName(self._title)
        self._header.setAccessibleDescription("Expanded" if self._is_expanded else "Collapsed")

    def get_focusable_options(self) -> list[QWidget]:
        """Return list of child option widgets inside this card for arrow key navigation."""
        options = []
        for slider in self._sliders.values():
            if slider.isVisible():
                options.append(slider.slider_widget)
        return options

    def focus_first_option(self) -> bool:
        """Focus the first option inside this card."""
        options = self.get_focusable_options()
        if options:
            options[0].setFocus(Qt.FocusReason.OtherFocusReason)
            return True
        return False

    def focus_last_option(self) -> bool:
        """Focus the last option inside this card."""
        options = self.get_focusable_options()
        if options:
            options[-1].setFocus(Qt.FocusReason.OtherFocusReason)
            return True
        return False

    def navigate_option_down(self, current_widget: QWidget) -> bool:
        """Navigate focus downward within the card or to the next card header."""
        options = self.get_focusable_options()
        if current_widget in options:
            idx = options.index(current_widget)
            if idx + 1 < len(options):
                options[idx + 1].setFocus(Qt.FocusReason.OtherFocusReason)
                return True
            else:
                self.focus_next_card()
                return True
        elif current_widget == self._toggle:
            if self._is_expanded and options:
                options[0].setFocus(Qt.FocusReason.OtherFocusReason)
                return True
            else:
                self.focus_next_card()
                return True
        return False

    def navigate_option_up(self, current_widget: QWidget) -> bool:
        """Navigate focus upward within the card or back to the card header."""
        options = self.get_focusable_options()
        if current_widget in options:
            idx = options.index(current_widget)
            if idx - 1 >= 0:
                options[idx - 1].setFocus(Qt.FocusReason.OtherFocusReason)
                return True
            else:
                self._header.setFocus(Qt.FocusReason.OtherFocusReason)
                return True
        elif current_widget == self._toggle:
            self._header.setFocus(Qt.FocusReason.OtherFocusReason)
            return True
        return False

    def focus_next_card(self) -> None:
        """Move keyboard focus to the next card header in the rack."""
        parent = self.parentWidget()
        if parent:
            cards = []
            if parent.layout() is not None:
                for i in range(parent.layout().count()):
                    w = parent.layout().itemAt(i).widget()
                    if w is not None and hasattr(w, "_header"):
                        cards.append(w)
            if not cards:
                cards = [c for c in parent.findChildren(QWidget) if hasattr(c, "_header") and c.parent() == parent]
            if self in cards:
                idx = cards.index(self)
                if idx + 1 < len(cards):
                    cards[idx + 1]._header.setFocus(Qt.FocusReason.OtherFocusReason)

    def focus_prev_card(self) -> None:
        """Move keyboard focus to the previous card header (or its last option if expanded)."""
        parent = self.parentWidget()
        if parent:
            cards = []
            if parent.layout() is not None:
                for i in range(parent.layout().count()):
                    w = parent.layout().itemAt(i).widget()
                    if w is not None and hasattr(w, "_header"):
                        cards.append(w)
            if not cards:
                cards = [c for c in parent.findChildren(QWidget) if hasattr(c, "_header") and c.parent() == parent]
            if self in cards:
                idx = cards.index(self)
                if idx - 1 >= 0:
                    prev_card = cards[idx - 1]
                    if getattr(prev_card, "is_expanded", False) and hasattr(prev_card, "focus_last_option"):
                        if prev_card.focus_last_option():
                            return
                    prev_card._header.setFocus(Qt.FocusReason.OtherFocusReason)

    # -- Accordion Expansion ------------------------------------------------

    def _update_chevron(self) -> None:
        icon_name = "fa5s.chevron-down" if self._is_expanded else "fa5s.chevron-right"
        self._chevron.setPixmap(qta.icon(icon_name, color="#8b949e").pixmap(QSize(11, 11)))

    def toggle_expanded(self) -> None:
        """Toggle between expanded and collapsed states."""
        self.set_expanded(not self._is_expanded)
        announce("Expanded" if self._is_expanded else "Collapsed", self._header)

    def set_expanded(self, expanded: bool) -> None:
        """Set expansion state explicitly."""
        self._is_expanded = expanded
        self._update_chevron()
        self._update_header_accessibility()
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

        sliders_list = list(self._sliders.values())
        if len(sliders_list) == 1:
            QWidget.setTabOrder(self._toggle, slider.slider_widget)
        else:
            prev_slider = sliders_list[-2]
            QWidget.setTabOrder(prev_slider.value_box_widget, slider.slider_widget)

        return slider

    # -- External config change reflection ----------------------------------

    def _on_config_changed(self, path: str, value: Any) -> None:
        if path == "":
            self._handle_full_reset(value)
            self._update_container_accessibility()
            return
        if path == f"{self._config_prefix}.enabled":
            self._toggle.set_checked_no_signal(bool(value))
            return
        if path == "ui.accessibility.announce_containers":
            self._update_container_accessibility()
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
