"""Windows 11-style clean collapsible DSP filter rack cards (Accordion).

Provides a minimal, fast, and accessible card container for DSP filters
without layout jumping, lag, or visual clutter.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Sequence
from typing import Any

from PyQt6 import sip
from PyQt6.QtCore import (
    QEasingCurve,
    QParallelAnimationGroup,
    QPropertyAnimation,
    QSize,
    Qt,
    pyqtProperty,  # pyright: ignore[reportAttributeAccessIssue]
    pyqtSignal,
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
    QWIDGETSIZE_MAX,
    QAbstractButton,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QStyle,
    QStyleOption,
    QVBoxLayout,
    QWidget,
)

from ui.accessibility import (
    FocusContainerMixin,
    announce,
    install_combo_navigation_filter,
    populate_optional_combo,
    sync_tab_order,
)
from ui.config_bridge import ConfigBridge
from ui.protocols import DSPRackProtocol, find_typed_ancestor
from ui.theme import get_icon, get_theme_color
from ui.widgets.param_slider import ParamSlider
from ui.widgets.toggle_switch import ToggleSwitch
from utils.logger import get_logger

_logger = get_logger(__name__)


class RotatingChevron(QWidget):
    """Modern vector chevron icon with smooth rotation property animation."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._angle: float = 0.0  # 0.0 = pointing right (collapsed), 90.0 = pointing down (expanded)
        self._color = QColor(get_theme_color("text_secondary"))
        self.setObjectName("ChevronIcon")
        self.setFixedSize(16, 16)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)

    @pyqtProperty(float)
    def angle(self) -> float:  # pyright: ignore[reportRedeclaration]
        return self._angle

    @angle.setter  # pyright: ignore[reportFunctionMemberAccess]
    def angle(self, val: float) -> None:
        self._angle = val
        self.update()

    def set_angle(self, angle: float) -> None:
        self._angle = angle
        self.update()

    def paintEvent(self, a0) -> None:  # noqa: N802, ARG002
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

    def __init__(self, parent: QWidget | None = None, card: BaseFilterCard | None = None) -> None:
        super().__init__(parent)
        self._card = card
        self.setObjectName("CardHeader")
        self.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setCheckable(True)

    def paintEvent(self, e) -> None:  # noqa: N802, ARG002
        opt = QStyleOption()
        opt.initFrom(self)
        p = QPainter(self)
        if (st := self.style()) is not None:
            st.drawPrimitive(QStyle.PrimitiveElement.PE_Widget, opt, p, self)

    def keyPressEvent(self, e: QKeyEvent | None) -> None:  # noqa: N802
        event = e
        if event is None:
            return
        card = self._card
        if card is None:
            super().keyPressEvent(event)
            return

        if event.modifiers() & Qt.KeyboardModifier.AltModifier:
            if event.key() == Qt.Key.Key_Up:
                card.request_move_up()
                event.accept()
                return
            if event.key() == Qt.Key.Key_Down:
                card.request_move_down()
                event.accept()
                return
        elif event.key() == Qt.Key.Key_Delete:
            card.request_remove()
            event.accept()
            return

        if event.key() == Qt.Key.Key_Right:
            card.set_expanded(True)
            event.accept()
            return
        if event.key() == Qt.Key.Key_Left:
            card.set_expanded(False)
            event.accept()
            return
        if event.key() == Qt.Key.Key_Space:
            card.toggle_filter()
            event.accept()
            return
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            card.toggle_expanded()
            event.accept()
            return
        if event.key() == Qt.Key.Key_Down:
            if card.is_expanded and card.focus_first_option():
                event.accept()
                return
            card.focus_next_card()
            event.accept()
            return
        if event.key() == Qt.Key.Key_Up:
            card.focus_prev_card(to_last_option=True)
            event.accept()
            return
        if event.key() == Qt.Key.Key_Home:
            cards = card._get_rack_cards()
            if cards:
                cards[0].header_widget.setFocus(Qt.FocusReason.TabFocusReason)
                event.accept()
                return
        if event.key() == Qt.Key.Key_End:
            cards = card._get_rack_cards()
            if cards:
                cards[-1].header_widget.setFocus(Qt.FocusReason.TabFocusReason)
                event.accept()
                return
        super().keyPressEvent(event)


class BaseFilterCard(QFrame, FocusContainerMixin):
    """Minimal, clean Windows 11-style accordion rack-card frame for a DSP filter."""

    move_up_requested = pyqtSignal()
    move_down_requested = pyqtSignal()
    remove_requested = pyqtSignal()
    expansion_changed = pyqtSignal(bool)

    def __init__(
        self,
        bridge: ConfigBridge,
        title: str,
        config_prefix: str,
        *,
        dsp_prefix: str,
        description: str = "",
        parent: QWidget | None = None,
        enable_config_key: str | None = None,
    ) -> None:
        super().__init__(parent)
        self._bridge = bridge
        self._dsp_prefix = dsp_prefix
        self._config_prefix = f"{dsp_prefix}.{config_prefix}" if config_prefix else dsp_prefix
        self._enable_key = f"{dsp_prefix}.{enable_config_key}" if enable_config_key else f"{self._config_prefix}.enabled"
        self._title = title
        self._sliders: dict[str, ParamSlider] = {}
        self._toggles: dict[str, ToggleSwitch] = {}
        self._is_expanded = False
        self._anim_group: QParallelAnimationGroup | None = None
        self._chain_index: int = -1
        self._rack: DSPRackProtocol | None = None

        self.setObjectName("FilterCard")
        self.setFrameShape(QFrame.Shape.StyledPanel)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)
        self._update_container_accessibility()

        self._main_layout = QVBoxLayout(self)
        self._main_layout.setContentsMargins(12, 10, 12, 10)
        self._main_layout.setSpacing(0)
        self._main_layout.setAlignment(Qt.AlignmentFlag.AlignTop)

        # ── 1. Clickable Header Row ───────────────────────────────────
        self._header = CardHeaderWidget(self, card=self)
        header_layout = QHBoxLayout(self._header)
        header_layout.setContentsMargins(8, 6, 8, 6)
        header_layout.setSpacing(10)

        # Rotating chevron indicator (vertically centered in header)
        self._chevron = RotatingChevron(self._header)
        self._chevron.set_angle(0.0)
        header_layout.addWidget(self._chevron, alignment=Qt.AlignmentFlag.AlignVCenter)

        # Position index badge on the left before the title
        self._index_badge = QLabel("#1", self._header)
        self._index_badge.setObjectName("VST3IndexBadge")
        header_layout.addWidget(self._index_badge, alignment=Qt.AlignmentFlag.AlignVCenter)

        # Title and Subtitle Column
        title_col = QVBoxLayout()
        title_col.setSpacing(2)

        title_label = QLabel(title)
        title_label.setObjectName("FilterTitle")
        title_col.addWidget(title_label)

        self._title_col = title_col
        self._desc_label: QLabel | None = None
        if description:
            self._desc_label = QLabel(description)
            self._desc_label.setObjectName("FilterDescription")
            title_col.addWidget(self._desc_label)

        header_layout.addLayout(title_col)
        header_layout.addStretch()

        # Compact icon buttons (Move Up, Move Down, Remove) on the right
        short_title = self.short_title
        self._up_btn = QPushButton(self._header)
        self._up_btn.setObjectName("CardHeaderActionBtn")
        self._up_btn.setIcon(get_icon("fa5s.arrow-up", color=get_theme_color("text_secondary")))
        self._up_btn.setIconSize(QSize(12, 12))
        self._up_btn.setFixedSize(28, 28)
        self._up_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self._up_btn.setAccessibleName(f"Move up {short_title}")
        self._up_btn.clicked.connect(self.request_move_up)
        header_layout.addWidget(self._up_btn, alignment=Qt.AlignmentFlag.AlignVCenter)

        self._down_btn = QPushButton(self._header)
        self._down_btn.setObjectName("CardHeaderActionBtn")
        self._down_btn.setIcon(get_icon("fa5s.arrow-down", color=get_theme_color("text_secondary")))
        self._down_btn.setIconSize(QSize(12, 12))
        self._down_btn.setFixedSize(28, 28)
        self._down_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self._down_btn.setAccessibleName(f"Move down {short_title}")
        self._down_btn.clicked.connect(self.request_move_down)
        header_layout.addWidget(self._down_btn, alignment=Qt.AlignmentFlag.AlignVCenter)

        self._remove_btn = QPushButton(self._header)
        self._remove_btn.setObjectName("CardHeaderRemoveBtn")
        self._remove_btn.setIcon(get_icon("fa5s.trash-alt", color=get_theme_color("accent")))
        self._remove_btn.setIconSize(QSize(12, 12))
        self._remove_btn.setFixedSize(28, 28)
        self._remove_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self._remove_btn.setAccessibleName(f"Remove {short_title}")
        self._remove_btn.clicked.connect(self.request_remove)
        header_layout.addWidget(self._remove_btn, alignment=Qt.AlignmentFlag.AlignVCenter)

        for btn in (self._up_btn, self._down_btn, self._remove_btn):
            btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            self.exclude_from_arrow_nav(btn)

        # Toggle Switch (visual indicator / mouse click target; keyboard interaction handled by _header)
        self._toggle = ToggleSwitch()
        self._toggle.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self._toggle.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._toggle.setAccessibleName("")
        header_layout.addWidget(self._toggle, alignment=Qt.AlignmentFlag.AlignVCenter)

        self._header.clicked.connect(self.toggle_expanded)
        self._main_layout.addWidget(self._header)
        self._update_header_accessibility()

        # ── 2. Content Wrapper (Zero-Jump container for separator + body) ─
        self._content_wrapper = QWidget(self)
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

        self._content_wrapper.setMaximumHeight(0)
        self._content_wrapper.setVisible(False)
        self._sep.setVisible(False)
        self._body.setVisible(False)

        # ── Wiring ────────────────────────────────────────────────────
        self._toggle.toggled_signal.connect(self._on_toggle)
        bridge.config_changed.connect(self._on_config_changed)
        self.set_focus_root_layout(self._body_layout)

    def set_description(self, text: str) -> None:
        """Update the card header subtitle text."""
        if self._desc_label is None:
            if not text:
                return
            self._desc_label = QLabel(text)
            self._desc_label.setObjectName("FilterDescription")
            self._title_col.addWidget(self._desc_label)
        else:
            self._desc_label.setText(text)

    def _update_active_style(self, enabled: bool) -> None:
        """Sync dynamic QSS 'active' property and repolish widget."""
        self.setProperty("active", "true" if enabled else "false")
        style = self.style()
        if style is not None:
            style.unpolish(self)
            style.polish(self)

    def cleanup(self) -> None:
        """Disconnect external signals and stop animations before card removal."""
        if self._anim_group is not None:
            if not sip.isdeleted(self._anim_group):
                self._anim_group.stop()
                self._anim_group.deleteLater()
            self._anim_group = None
        with contextlib.suppress(TypeError, RuntimeError):
            self._bridge.config_changed.disconnect(self._on_config_changed)

    @property
    def short_title(self) -> str:
        """Concise filter name without subtitles or extra tags (e.g. 'RNNoise' instead of 'RNNoise — AI Denoiser')."""
        return self._title.split(" — ")[0].split(" – ")[0].split(" (")[0].strip()

    # -- Accessibility & Focus Navigation Helpers ---------------------------

    def _update_container_accessibility(self) -> None:
        self.setAccessibleName("")

    def _update_header_accessibility(self) -> None:
        pos_prefix = f"{self._chain_index + 1}, " if self._chain_index >= 0 else ""
        self._header.setAccessibleName(f"{pos_prefix}{self._title}")
        self._header.setAccessibleDescription("Expanded" if self._is_expanded else "Collapsed")

    def set_chain_position(self, index: int, total: int) -> None:
        """Update chain position index badge and enable/disable Up/Down buttons."""
        self._chain_index = index
        self._index_badge.setText(f"#{index + 1}")
        self._up_btn.setEnabled(index > 0)
        self._down_btn.setEnabled(index < total - 1)
        st = self.short_title
        self._up_btn.setAccessibleName(f"Move up {st}")
        self._down_btn.setAccessibleName(f"Move down {st}")
        self._remove_btn.setAccessibleName(f"Remove {st}")
        self._update_header_accessibility()

    def request_move_up(self) -> None:
        """Request moving this card up in the signal chain."""
        if self._up_btn.isEnabled():
            self.move_up_requested.emit()

    def request_move_down(self) -> None:
        """Request moving this card down in the signal chain."""
        if self._down_btn.isEnabled():
            self.move_down_requested.emit()

    def request_remove(self) -> None:
        """Request removing this card from the signal chain."""
        self.remove_requested.emit()

    def update_theme(self, theme_mode: str | None = None) -> None:
        """Refresh icons for the active theme."""
        color = get_theme_color("text_secondary", theme_mode=theme_mode)
        self._up_btn.setIcon(get_icon("fa5s.arrow-up", color=color))
        self._down_btn.setIcon(get_icon("fa5s.arrow-down", color=color))
        self._remove_btn.setIcon(get_icon("fa5s.trash-alt", color=get_theme_color("accent", theme_mode=theme_mode)))

    def sync_tab_order(self) -> None:
        """Configure navigation container for child sliders and sync card Tab order."""
        for slider in self._sliders.values():
            slider.set_nav_container(self)
        sync_tab_order(self)

    def get_all_tab_widgets(self) -> list[QWidget]:
        """Return all focusable widgets for this card in visual reading order:
        [Header, ...body controls...]. Action buttons (Move Up, Move Down, Remove)
        are accessible via keyboard shortcuts (Alt+Up, Alt+Down, Delete) and have
        NoFocus policy to prevent Tab stops, matching AppAudioTable.
        """
        widgets: list[QWidget] = [self._header]
        if self._is_expanded:
            widgets.extend(self.collect_focusables(self._body_layout, include_hidden=False))
        return widgets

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
            self._header.setFocus(Qt.FocusReason.TabFocusReason)
            return True
        return False

    def toggle_filter(self) -> None:
        """Toggle the filter bypass/enable switch (triggered by Space on header)."""
        if not self._toggle.isEnabled():
            return
        new_state = not self._toggle.isChecked()
        self._toggle.set_checked_animated(new_state)
        self._on_toggle(new_state)

    def _disable_with_warning(self, message: str, tooltip: str = "") -> None:
        """Display a warning banner inside the card body and disable the toggle."""
        warning_label = QLabel(message, self._body)
        warning_label.setObjectName("CardStatusLabel")
        warning_label.setProperty("error", "true")
        self._body_layout.addWidget(warning_label)
        self._toggle.setEnabled(False)
        if tooltip:
            self._toggle.setToolTip(tooltip)

    def set_rack(self, rack: Any) -> None:
        """Set explicit reference to the parent DSP rack container."""
        self._rack = rack

    def _get_rack_cards(self) -> list[BaseFilterCard]:
        if self._rack is not None and isinstance(self._rack, DSPRackProtocol):
            return self._rack.get_ordered_cards()
        rack = find_typed_ancestor(self, DSPRackProtocol)
        if rack is not None:
            return rack.get_ordered_cards()
        return []

    def focus_next_card(self) -> None:
        """Move keyboard focus to the next card header in the rack."""
        cards = self._get_rack_cards()
        if self in cards:
            idx = cards.index(self)
            if idx + 1 < len(cards):
                cards[idx + 1].header_widget.setFocus(Qt.FocusReason.TabFocusReason)

    def focus_prev_card(self, to_last_option: bool = True) -> None:
        """Move keyboard focus to the previous card (its last option if expanded, else header)."""
        cards = self._get_rack_cards()
        if self in cards:
            idx = cards.index(self)
            if idx - 1 >= 0:
                prev_card = cards[idx - 1]
                if to_last_option and prev_card.is_expanded and prev_card.focus_last_option():
                    return
                prev_card.header_widget.setFocus(Qt.FocusReason.TabFocusReason)

    # -- Accordion Expansion ------------------------------------------------

    @pyqtProperty(int)
    def body_height(self) -> int:  # pyright: ignore[reportRedeclaration]
        return self._content_wrapper.maximumHeight()

    @body_height.setter  # pyright: ignore[reportFunctionMemberAccess]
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
        announce("Expanded" if self._is_expanded else "Collapsed")

        target_angle = 90.0 if self._is_expanded else 0.0

        if self._anim_group is not None:
            if not sip.isdeleted(self._anim_group):
                self._anim_group.stop()
                self._anim_group.deleteLater()
            self._anim_group = None

        if not animated:
            self._chevron.set_angle(target_angle)
            self._sep.setVisible(self._is_expanded)
            self._body.setVisible(self._is_expanded)
            self._content_wrapper.setVisible(self._is_expanded)
            if self._is_expanded:
                self._content_wrapper.setMaximumHeight(QWIDGETSIZE_MAX)
            else:
                self._content_wrapper.setMaximumHeight(0)
            self._sync_parent_container()
            self.expansion_changed.emit(self._is_expanded)
            return

        self._anim_group = QParallelAnimationGroup(self)

        # 1. Rotating Chevron Animation (0° right -> 90° down)
        anim_chevron = QPropertyAnimation(self._chevron, b"angle", self._anim_group)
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
            cw_layout = self._content_wrapper.layout()
            target_h = cw_layout.sizeHint().height() if cw_layout is not None else 0
            if target_h <= 0:
                target_h = self._content_wrapper.sizeHint().height()

            anim_body = QPropertyAnimation(self, b"body_height", self._anim_group)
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
            anim_body = QPropertyAnimation(self, b"body_height", self._anim_group)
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
        self.expansion_changed.emit(self._is_expanded)

    def _sync_parent_container(self) -> None:
        """Synchronize parent and scroll area container geometries dynamically
        during accordion animation to prevent layout compression and jumps."""
        self.updateGeometry()
        self._main_layout.activate()

        parent = self.parentWidget()
        if parent is not None and (p_layout := parent.layout()) is not None:
            parent.updateGeometry()
            p_layout.activate()

        # Find enclosing QScrollArea (e.g. DSPRack) using the project-standard helper.
        scroll_area = find_typed_ancestor(self, QScrollArea)

        if isinstance(scroll_area, QScrollArea):
            scroll_widget = scroll_area.widget()
            if scroll_widget is not None and (sw_layout := scroll_widget.layout()) is not None:
                scroll_widget.updateGeometry()
                vp = scroll_area.viewport()
                viewport_h = vp.height() if vp is not None else 0
                target_h = max(sw_layout.sizeHint().height(), viewport_h)
                if scroll_widget.height() != target_h:
                    scroll_widget.resize(scroll_widget.width(), target_h)
                    sw_layout.activate()
        elif parent is not None and (p_layout := parent.layout()) is not None:
            target_h = p_layout.sizeHint().height()
            if parent.height() != target_h:
                parent.resize(parent.width(), target_h)
                p_layout.activate()

    @property
    def header_widget(self) -> QWidget:
        return self._header

    @property
    def is_expanded(self) -> bool:
        return self._is_expanded

    # -- Toggle dispatch ----------------------------------------------------

    def _on_toggle(self, enabled: bool) -> None:
        self._header.setChecked(enabled)
        self._update_active_style(enabled)
        self._bridge.set(self._enable_key, enabled)

    # -- Path and config helpers --------------------------------------------

    def _path(self, rel: str) -> str:
        """Compute full config path under this card's dsp_prefix."""
        return f"{self._dsp_prefix}.{rel}" if rel else self._dsp_prefix

    def _get(self, rel: str) -> Any:
        """Fetch config value relative to this card's dsp_prefix."""
        return self._bridge.get(self._path(rel))

    def _set(self, rel: str, value: Any) -> None:
        """Set config value relative to this card's dsp_prefix."""
        self._bridge.set(self._path(rel), value)

    def _refresh_extra(self) -> None:
        """No-op hook for subclasses to refresh custom controls on reset or preset change."""

    def _sync_optional_combo(
        self,
        combo: QComboBox,
        rel_key: str,
        items_provider: Callable[[], Sequence[str]],
        target_value: str,
        *,
        force_repopulate: bool = False,
    ) -> str:
        """Sync an optional QComboBox to ``target_value`` and keep config aligned."""
        if not force_repopulate:
            for idx in range(combo.count()):
                if combo.itemData(idx) == target_value:
                    combo.blockSignals(True)
                    try:
                        combo.setCurrentIndex(idx)
                    finally:
                        combo.blockSignals(False)
                    return target_value

        selected = populate_optional_combo(combo, items_provider(), target_value)
        if selected != target_value:
            self._set(rel_key, selected)
        return selected

    # -- Body control builders ----------------------------------------------

    def _add_combo_row(
        self,
        label_text: str,
        *,
        accessible_name: str,
        label_width: int | None = 56,
        items: Sequence[tuple[str, Any]] = (),
        extra_widgets: Sequence[QWidget] = (),
    ) -> QComboBox:
        """Create a labelled ``QComboBox`` row and add it to the card body."""
        row = QHBoxLayout()
        row.setContentsMargins(0, 2, 0, 4)
        row.setSpacing(8)

        lbl = QLabel(label_text, self._body)
        lbl.setObjectName("CardFieldLabel")
        if label_width is not None:
            lbl.setFixedWidth(label_width)
        row.addWidget(lbl)

        combo = QComboBox(self._body)
        combo.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        combo.setAccessibleName(accessible_name)
        install_combo_navigation_filter(combo)
        for item_label, item_data in items:
            combo.addItem(item_label, item_data)
        row.addWidget(combo)

        for widget in extra_widgets:
            row.addWidget(widget)

        self._body_layout.addLayout(row)
        return combo

    def _add_toggle_row(
        self,
        label_text: str,
        param_name: str | None = None,
        *,
        accessible_name: str | None = None,
        label_object_name: str | None = "CardSubSectionTitle",
        label_style: str | None = None,
    ) -> ToggleSwitch:
        """Create a labelled ``ToggleSwitch`` row, optionally wired to config."""
        row = QHBoxLayout()
        lbl = QLabel(label_text, self._body)
        if label_object_name:
            lbl.setObjectName(label_object_name)
        if label_style:
            lbl.setStyleSheet(label_style)
        row.addWidget(lbl)
        row.addStretch()

        toggle = ToggleSwitch(parent=self._body)
        toggle.setAccessibleName(accessible_name or label_text)
        row.addWidget(toggle)
        self._body_layout.addLayout(row)

        if param_name is not None:
            self._toggles[param_name] = toggle
            config_path = f"{self._config_prefix}.{param_name}"
            toggle.toggled_signal.connect(lambda checked, p=config_path: self._bridge.set(p, checked))

        self.sync_tab_order()
        return toggle

    def _add_slider(
        self,
        label: str,
        param_name: str,
        min_val: float,
        max_val: float,
        step: float = 0.1,
        suffix: str = "",
        decimals: int = 1,
        single_step: float | None = None,
        display_as_percent: bool = False,
    ) -> ParamSlider:
        """Create a ``ParamSlider``, add it to the card body, and wire it to
        ``ConfigManager`` via the bridge. Initial values are fetched dynamically from the backend bridge."""
        initial_val = float(self._bridge.get(f"{self._config_prefix}.{param_name}"))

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

        self.sync_tab_order()
        return slider

    # -- External config change reflection ----------------------------------

    def _on_config_changed(self, path: str, value: Any) -> None:
        if path == "" or path == self._dsp_prefix:
            self.load_initial_state()
            self._refresh_extra()
            self._update_container_accessibility()
            return
        if path == self._enable_key:
            enabled = bool(value)
            self._toggle.set_checked_no_signal(enabled)
            self._header.setChecked(enabled)
            self._update_active_style(enabled)
            return
        prefix = f"{self._config_prefix}."
        if path.startswith(prefix):
            param = path[len(prefix) :]
            if param in self._sliders:
                self._sliders[param].set_value(float(value))
            elif param in self._toggles:
                self._toggles[param].set_checked_no_signal(bool(value))

    # -- Initial state loader -----------------------------------------------

    def load_initial_state(self) -> None:
        """Read current config values into widgets."""
        try:
            enabled = bool(self._bridge.get(self._enable_key))
            self._toggle.set_checked_no_signal(enabled)
            self._header.setChecked(enabled)
            self._update_active_style(enabled)

            for param_name, slider in self._sliders.items():
                val = self._bridge.get(f"{self._config_prefix}.{param_name}")
                if val is not None:
                    slider.set_value(float(val))

            for param_name, toggle in self._toggles.items():
                val = self._bridge.get(f"{self._config_prefix}.{param_name}")
                if val is not None:
                    toggle.set_checked_no_signal(bool(val))
        except (KeyError, TypeError) as exc:
            # Boundary: config key not yet initialized; retain card defaults
            _logger.debug("Config key not yet initialized in %s: %s", self._config_prefix, exc)
