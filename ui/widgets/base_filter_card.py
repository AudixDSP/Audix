"""Windows 11-style clean collapsible DSP filter rack cards (Accordion).

Provides a minimal, fast, and accessible card container for DSP filters
without layout jumping, lag, or visual clutter.
"""
from __future__ import annotations

from typing import Any
from PyQt6.QtCore import (
    QEasingCurve,
    QParallelAnimationGroup,
    QPropertyAnimation,
    QSize,
    Qt,
    pyqtProperty,
)
from PyQt6.QtGui import (
    QColor,
    QCursor,
    QKeyEvent,
    QPainter,
    QPainterPath,
    QPen,
)
from PyQt6.QtWidgets import (
    QAbstractButton,
    QAbstractScrollArea,
    QFrame,
    QHBoxLayout,
    QLabel,
    QSizePolicy,
    QStyle,
    QStyleOption,
    QVBoxLayout,
    QWidget,
    QWIDGETSIZE_MAX,
)

from ui.accessibility import announce
from ui.config_bridge import ConfigBridge
from ui.widgets.param_slider import ParamSlider
from ui.widgets.toggle_switch import ToggleSwitch


class RotatingChevron(QWidget):
    """Modern vector chevron icon with smooth rotation property animation."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._angle: float = 0.0  # 0.0 = pointing right (collapsed), 90.0 = pointing down (expanded)
        self._color = QColor("#8b949e")
        self.setObjectName("ChevronIcon")
        self.setFixedSize(16, 16)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)

    @pyqtProperty(float)
    def angle(self) -> float:
        return self._angle

    @angle.setter
    def angle(self, val: float) -> None:
        self._angle = val
        self.update()

    def set_angle(self, angle: float) -> None:
        self._angle = angle
        self.update()

    def set_color(self, color: QColor) -> None:
        self._color = color
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.translate(8.0, 8.0)
        painter.rotate(self._angle)

        col = self.palette().color(self.foregroundRole())
        if not col.isValid() or col.alpha() == 0:
            col = self._color
        pen = QPen(col, 1.8, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
        painter.setPen(pen)

        path = QPainterPath()
        path.moveTo(-2.5, -4.5)
        path.lineTo(2.0, 0.0)
        path.lineTo(-2.5, 4.5)
        painter.drawPath(path)


class CardHeaderWidget(QAbstractButton):
    """Clickable and keyboard-accessible accordion header button."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("CardHeader")
        self.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setCheckable(True)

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
            event.accept()
            return
        elif event.key() == Qt.Key.Key_Left:
            if hasattr(card, "set_expanded"):
                card.set_expanded(False)
            event.accept()
            return
        elif event.key() == Qt.Key.Key_Space:
            if hasattr(card, "toggle_filter"):
                card.toggle_filter()
            event.accept()
            return
        elif event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            if hasattr(card, "toggle_expanded"):
                card.toggle_expanded()
            event.accept()
            return
        elif event.key() == Qt.Key.Key_Down:
            if getattr(card, "is_expanded", False) and hasattr(card, "focus_first_option"):
                if card.focus_first_option():
                    event.accept()
                    return
            if hasattr(card, "focus_next_card"):
                card.focus_next_card()
            event.accept()
            return
        elif event.key() == Qt.Key.Key_Up:
            if hasattr(card, "focus_prev_card"):
                card.focus_prev_card(to_last_option=True)
            event.accept()
            return
        elif event.key() == Qt.Key.Key_Home:
            parent = card.parentWidget() if card else None
            if parent and parent.layout() is not None:
                cards = [w for w in (parent.layout().itemAt(i).widget() for i in range(parent.layout().count())) if isinstance(w, BaseFilterCard)]
                if cards:
                    cards[0]._header.setFocus(Qt.FocusReason.TabFocusReason)
                    event.accept()
                    return
        elif event.key() == Qt.Key.Key_End:
            parent = card.parentWidget() if card else None
            if parent and parent.layout() is not None:
                cards = [w for w in (parent.layout().itemAt(i).widget() for i in range(parent.layout().count())) if isinstance(w, BaseFilterCard)]
                if cards:
                    cards[-1]._header.setFocus(Qt.FocusReason.TabFocusReason)
                    event.accept()
                    return
        super().keyPressEvent(event)


class BaseFilterCard(QFrame):
    """Minimal, clean Windows 11-style accordion rack-card frame for a DSP filter."""

    def __init__(
        self,
        bridge: ConfigBridge,
        title: str,
        config_prefix: str,
        description: str = "",
        parent: QWidget | None = None,
        initially_expanded: bool = False,
        enable_config_key: str | None = None,
    ) -> None:
        super().__init__(parent)
        self._bridge = bridge
        self._config_prefix = config_prefix
        self._enable_key = enable_config_key or f"{config_prefix}.enabled"
        self._title = title
        self._description = description
        self._sliders: dict[str, ParamSlider] = {}
        self._is_expanded = initially_expanded
        self._anim_group: QParallelAnimationGroup | None = None

        self.setObjectName("FilterCard")
        self.setFrameShape(QFrame.Shape.StyledPanel)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)
        self._update_container_accessibility()

        self._main_layout = QVBoxLayout(self)
        self._main_layout.setContentsMargins(12, 10, 12, 10)
        self._main_layout.setSpacing(0)
        self._main_layout.setAlignment(Qt.AlignmentFlag.AlignTop)

        # ── 1. Clickable Header Row ───────────────────────────────────
        self._header = CardHeaderWidget(self)
        header_layout = QHBoxLayout(self._header)
        header_layout.setContentsMargins(8, 6, 8, 6)
        header_layout.setSpacing(12)

        # Rotating chevron indicator (vertically centered in header)
        self._chevron = RotatingChevron(self._header)
        self._chevron.set_angle(90.0 if self._is_expanded else 0.0)
        header_layout.addWidget(self._chevron, alignment=Qt.AlignmentFlag.AlignVCenter)

        # Title and Subtitle Column
        title_col = QVBoxLayout()
        title_col.setSpacing(2)

        self._title_label = QLabel(title)
        self._title_label.setObjectName("FilterTitle")
        title_col.addWidget(self._title_label)

        if description:
            self._desc_label = QLabel(description)
            self._desc_label.setObjectName("FilterDescription")
            title_col.addWidget(self._desc_label)

        header_layout.addLayout(title_col)
        header_layout.addStretch()

        # Toggle Switch (visual indicator / mouse click target; keyboard interaction handled by _header)
        self._toggle = ToggleSwitch()
        self._toggle.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self._toggle.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._toggle.setAccessibleName("")
        header_layout.addWidget(self._toggle)

        self._header.clicked.connect(self.toggle_expanded)
        self._main_layout.addWidget(self._header)
        self._update_header_accessibility()

        # ── 2. Content Wrapper (Zero-Jump container for separator + body) ─
        self._content_wrapper = QWidget(self)
        self._content_wrapper.setObjectName("CardContentWrapper")
        wrapper_layout = QVBoxLayout(self._content_wrapper)
        wrapper_layout.setContentsMargins(0, 0, 0, 0)
        wrapper_layout.setSpacing(6)

        self._sep = QFrame()
        self._sep.setFrameShape(QFrame.Shape.HLine)
        self._sep.setObjectName("CardSeparator")
        wrapper_layout.addWidget(self._sep)

        self._body = QWidget()
        self._body.setObjectName("CardBody")
        self._body_layout = QVBoxLayout(self._body)
        self._body_layout.setContentsMargins(8, 6, 8, 4)
        self._body_layout.setSpacing(6)
        wrapper_layout.addWidget(self._body)

        self._main_layout.addWidget(self._content_wrapper)

        if not self._is_expanded:
            self._content_wrapper.setMaximumHeight(0)
            self._content_wrapper.setVisible(False)
            self._sep.setVisible(False)
            self._body.setVisible(False)
        else:
            self._content_wrapper.setMaximumHeight(QWIDGETSIZE_MAX)
            self._content_wrapper.setVisible(True)
            self._sep.setVisible(True)
            self._body.setVisible(True)

        # ── Wiring ────────────────────────────────────────────────────
        self._toggle.toggled_signal.connect(self._on_toggle)
        bridge.config_changed.connect(self._on_config_changed)

    # -- Accessibility & Focus Navigation Helpers ---------------------------

    def _update_container_accessibility(self) -> None:
        self.setAccessibleName(self._title)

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
            options[0].setFocus(Qt.FocusReason.TabFocusReason)
            return True
        return False

    def focus_last_option(self) -> bool:
        """Focus the last option inside this card."""
        options = self.get_focusable_options()
        if options:
            options[-1].setFocus(Qt.FocusReason.TabFocusReason)
            return True
        return False

    def navigate_option_down(self, current_widget: QWidget) -> bool:
        """Navigate focus downward within the card or to the next card header."""
        options = self.get_focusable_options()
        if current_widget in options:
            idx = options.index(current_widget)
            if idx + 1 < len(options):
                options[idx + 1].setFocus(Qt.FocusReason.TabFocusReason)
                return True
            else:
                self.focus_next_card()
                return True
        elif current_widget == self._toggle:
            if self._is_expanded and options:
                options[0].setFocus(Qt.FocusReason.TabFocusReason)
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
                options[idx - 1].setFocus(Qt.FocusReason.TabFocusReason)
                return True
            else:
                self._header.setFocus(Qt.FocusReason.TabFocusReason)
                return True
        elif current_widget == self._toggle:
            self._header.setFocus(Qt.FocusReason.TabFocusReason)
            return True
        return False

    def toggle_filter(self) -> None:
        """Toggle the filter bypass/enable switch (triggered by Space on header)."""
        new_state = not self._toggle.isChecked()
        self._toggle.setChecked(new_state)
        self._toggle._animate(new_state)
        self._header.setChecked(new_state)
        self._bridge.set(self._enable_key, new_state)

    def _get_rack_cards(self) -> list[BaseFilterCard]:
        parent = self.parentWidget()
        if not parent or parent.layout() is None:
            return []
        cards: list[BaseFilterCard] = []
        for i in range(parent.layout().count()):
            w = parent.layout().itemAt(i).widget()
            if isinstance(w, BaseFilterCard):
                cards.append(w)
        return cards

    def focus_next_card(self) -> None:
        """Move keyboard focus to the next card header in the rack."""
        cards = self._get_rack_cards()
        if self in cards:
            idx = cards.index(self)
            if idx + 1 < len(cards):
                cards[idx + 1]._header.setFocus(Qt.FocusReason.TabFocusReason)

    def focus_prev_card(self, to_last_option: bool = True) -> None:
        """Move keyboard focus to the previous card (its last option if expanded, else header)."""
        cards = self._get_rack_cards()
        if self in cards:
            idx = cards.index(self)
            if idx - 1 >= 0:
                prev_card = cards[idx - 1]
                if to_last_option and prev_card.is_expanded and prev_card.focus_last_option():
                    return
                prev_card._header.setFocus(Qt.FocusReason.TabFocusReason)

    # -- Accordion Expansion ------------------------------------------------

    @pyqtProperty(int)
    def body_height(self) -> int:
        return self._content_wrapper.maximumHeight()

    @body_height.setter
    def body_height(self, h: int) -> None:
        self._content_wrapper.setMaximumHeight(h)
        self._sync_parent_container()

    def toggle_expanded(self) -> None:
        """Toggle between expanded and collapsed states."""
        self.set_expanded(not self._is_expanded)

    def set_expanded(self, expanded: bool, animated: bool = True) -> None:
        """Set expansion state with smooth height animation and chevron rotation."""
        if self._is_expanded == expanded:
            return
        self._is_expanded = expanded
        self._update_header_accessibility()
        announce("Expanded" if self._is_expanded else "Collapsed", self._header)

        target_angle = 90.0 if self._is_expanded else 0.0

        if not animated:
            if self._anim_group is not None and self._anim_group.state() == QParallelAnimationGroup.State.Running:
                self._anim_group.stop()
            self._chevron.set_angle(target_angle)
            self._sep.setVisible(self._is_expanded)
            self._body.setVisible(self._is_expanded)
            self._content_wrapper.setVisible(self._is_expanded)
            if self._is_expanded:
                self._content_wrapper.setMaximumHeight(QWIDGETSIZE_MAX)
            else:
                self._content_wrapper.setMaximumHeight(0)
            self._sync_parent_container()
            return

        if self._anim_group is not None and self._anim_group.state() == QParallelAnimationGroup.State.Running:
            self._anim_group.stop()

        self._anim_group = QParallelAnimationGroup(self)

        # 1. Rotating Chevron Animation (0° right -> 90° down)
        anim_chevron = QPropertyAnimation(self._chevron, b"angle", self)
        anim_chevron.setDuration(130)
        anim_chevron.setStartValue(self._chevron.angle)
        anim_chevron.setEndValue(target_angle)
        anim_chevron.setEasingCurve(QEasingCurve.Type.OutQuad)
        self._anim_group.addAnimation(anim_chevron)

        # 2. Content Wrapper Height Expansion / Collapse Animation
        if self._is_expanded:
            self._sep.setVisible(True)
            self._body.setVisible(True)
            self._content_wrapper.setVisible(True)
            target_h = self._content_wrapper.layout().sizeHint().height()
            if target_h <= 0:
                target_h = self._content_wrapper.sizeHint().height()

            anim_body = QPropertyAnimation(self, b"body_height", self)
            anim_body.setDuration(130)
            anim_body.setStartValue(self._content_wrapper.height() if self._content_wrapper.height() > 0 else 0)
            anim_body.setEndValue(target_h)
            anim_body.setEasingCurve(QEasingCurve.Type.OutQuad)
            self._anim_group.addAnimation(anim_body)

            def _on_expand_finished():
                if self._is_expanded:
                    self._content_wrapper.setMaximumHeight(QWIDGETSIZE_MAX)
                    self._sync_parent_container()

            self._anim_group.finished.connect(_on_expand_finished)
        else:
            current_h = self._content_wrapper.height()
            anim_body = QPropertyAnimation(self, b"body_height", self)
            anim_body.setDuration(130)
            anim_body.setStartValue(current_h)
            anim_body.setEndValue(0)
            anim_body.setEasingCurve(QEasingCurve.Type.OutQuad)
            self._anim_group.addAnimation(anim_body)

            def _on_collapse_finished():
                if not self._is_expanded:
                    self._content_wrapper.setVisible(False)
                    self._sep.setVisible(False)
                    self._body.setVisible(False)
                    self._sync_parent_container()

            self._anim_group.finished.connect(_on_collapse_finished)

        self._anim_group.start()

    def _sync_parent_container(self) -> None:
        """Synchronize parent container geometry immediately to prevent
        QVBoxLayout from compressing upper widgets during the layout pass."""
        parent = self.parentWidget()
        if parent is None:
            return
        layout = parent.layout()
        if layout is None:
            return

        self.updateGeometry()
        if self._main_layout is not None:
            self._main_layout.activate()

        scroll_area = parent.parentWidget()
        while scroll_area is not None and not isinstance(scroll_area, QAbstractScrollArea):
            scroll_area = scroll_area.parentWidget()

        viewport_h = scroll_area.viewport().height() if scroll_area is not None else 0
        target_h = max(layout.sizeHint().height(), viewport_h)

        if parent.height() != target_h:
            parent.resize(parent.width(), target_h)
            layout.activate()

    @property
    def is_expanded(self) -> bool:
        return self._is_expanded

    # -- Toggle dispatch ----------------------------------------------------

    def _on_toggle(self, enabled: bool) -> None:
        self._header.setChecked(enabled)
        self._bridge.set(self._enable_key, enabled)

    # -- Slider helpers -----------------------------------------------------

    def _add_slider(
        self,
        label: str,
        param_name: str,
        min_val: float,
        max_val: float,
        default: float = 0.0,
        step: float = 0.1,
        suffix: str = "",
        decimals: int = 1,
        single_step: float | None = None,
        display_as_percent: bool = False,
    ) -> ParamSlider:
        """Create a ``ParamSlider``, add it to the card body, and wire it to
        ``ConfigManager`` via the bridge. Initial values are fetched dynamically from the backend bridge."""
        config_keys = self._config_prefix.split(".")
        backend_val = self._bridge.get(*config_keys, param_name)
        initial_val = float(backend_val if backend_val is not None else default)

        slider = ParamSlider(
            label,
            min_val,
            max_val,
            initial_val,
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
            QWidget.setTabOrder(prev_slider.slider_widget, slider.slider_widget)

        return slider

    # -- External config change reflection ----------------------------------

    def _on_config_changed(self, path: str, value: Any) -> None:
        if path == "":
            self._handle_full_reset(value)
            self._update_container_accessibility()
            return
        if path == self._enable_key:
            enabled = bool(value)
            self._toggle.set_checked_no_signal(enabled)
            self._header.setChecked(enabled)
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
            enable_keys = self._enable_key.split(".")
            sec = snapshot
            for k in enable_keys:
                sec = sec[k]
            enabled = bool(sec)
            self._toggle.set_checked_no_signal(enabled)
            self._header.setChecked(enabled)
        except (KeyError, TypeError):
            pass

        try:
            section = snapshot
            for key in self._config_prefix.split("."):
                section = section[key]
            for param_name, slider in self._sliders.items():
                if param_name in section:
                    slider.set_value(float(section[param_name]))
        except (KeyError, TypeError):
            pass

    # -- Initial state loader -----------------------------------------------

    def load_initial_state(self) -> None:
        """Read current config values into widgets."""
        try:
            enable_keys = self._enable_key.split(".")
            enabled = bool(self._bridge.get(*enable_keys))
            self._toggle.set_checked_no_signal(enabled)
            self._header.setChecked(enabled)

            keys = self._config_prefix.split(".")
            for param_name, slider in self._sliders.items():
                val = self._bridge.get(*keys, param_name)
                if val is not None:
                    slider.set_value(float(val))
        except (KeyError, TypeError):
            pass
