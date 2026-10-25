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
    QAbstractButton,
    QAbstractScrollArea,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLayout,
    QPushButton,
    QSizePolicy,
    QStyle,
    QStyleOption,
    QVBoxLayout,
    QWidget,
    QWIDGETSIZE_MAX,
)

import qtawesome as qta

from ui.accessibility import DynamicFocusManager, FocusContainerMixin, announce
from ui.config_bridge import ConfigBridge
from ui.theme import get_icon, get_theme_color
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
        if event.modifiers() & Qt.KeyboardModifier.AltModifier:
            if event.key() == Qt.Key.Key_Up:
                if hasattr(card, "request_move_up"):
                    card.request_move_up()
                event.accept()
                return
            elif event.key() == Qt.Key.Key_Down:
                if hasattr(card, "request_move_down"):
                    card.request_move_down()
                event.accept()
                return
        elif event.key() == Qt.Key.Key_Delete:
            if hasattr(card, "request_remove"):
                card.request_remove()
            event.accept()
            return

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
        initially_expanded: bool = False,
        enable_config_key: str | None = None,
    ) -> None:
        super().__init__(parent)
        self._bridge = bridge
        self._dsp_prefix = dsp_prefix
        section = config_prefix
        self._config_prefix = f"{dsp_prefix}.{section}" if section else dsp_prefix
        self._enable_key = f"{dsp_prefix}.{enable_config_key}" if enable_config_key else f"{self._config_prefix}.enabled"
        self._title = title
        self._description = description
        self._sliders: dict[str, ParamSlider] = {}
        self._is_expanded = initially_expanded
        self._anim_group: QParallelAnimationGroup | None = None
        self._chain_index: int = -1
        self._chain_total: int = 0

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
        header_layout.setSpacing(10)

        # Rotating chevron indicator (vertically centered in header)
        self._chevron = RotatingChevron(self._header)
        self._chevron.set_angle(90.0 if self._is_expanded else 0.0)
        header_layout.addWidget(self._chevron, alignment=Qt.AlignmentFlag.AlignVCenter)

        # Position index badge on the left before the title
        self._index_badge = QLabel("#1", self._header)
        self._index_badge.setObjectName("VST3IndexBadge")
        header_layout.addWidget(self._index_badge, alignment=Qt.AlignmentFlag.AlignVCenter)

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

        # Compact icon buttons (Move Up, Move Down, Remove) on the right
        short_title = title.split(" — ")[0].split(" – ")[0].split(" (")[0].strip()
        self._up_btn = QPushButton(self._header)
        self._up_btn.setObjectName("CardHeaderActionBtn")
        self._up_btn.setIcon(get_icon("fa5s.arrow-up", color=get_theme_color("text_secondary")))
        self._up_btn.setIconSize(QSize(12, 12))
        self._up_btn.setFixedSize(28, 28)
        self._up_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self._up_btn.setAccessibleName(f"Move up {short_title}")
        self._up_btn.clicked.connect(self._on_move_up_clicked)
        header_layout.addWidget(self._up_btn, alignment=Qt.AlignmentFlag.AlignVCenter)

        self._down_btn = QPushButton(self._header)
        self._down_btn.setObjectName("CardHeaderActionBtn")
        self._down_btn.setIcon(get_icon("fa5s.arrow-down", color=get_theme_color("text_secondary")))
        self._down_btn.setIconSize(QSize(12, 12))
        self._down_btn.setFixedSize(28, 28)
        self._down_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self._down_btn.setAccessibleName(f"Move down {short_title}")
        self._down_btn.clicked.connect(self._on_move_down_clicked)
        header_layout.addWidget(self._down_btn, alignment=Qt.AlignmentFlag.AlignVCenter)

        self._remove_btn = QPushButton(self._header)
        self._remove_btn.setObjectName("CardHeaderRemoveBtn")
        self._remove_btn.setIcon(qta.icon("fa5s.trash-alt", color="#e94560"))
        self._remove_btn.setIconSize(QSize(12, 12))
        self._remove_btn.setFixedSize(28, 28)
        self._remove_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self._remove_btn.setAccessibleName(f"Remove {short_title}")
        self._remove_btn.clicked.connect(self._on_remove_clicked)
        header_layout.addWidget(self._remove_btn, alignment=Qt.AlignmentFlag.AlignVCenter)

        for btn in (self._up_btn, self._down_btn, self._remove_btn):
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
        self.set_focus_root_layout(self._body_layout)

    @property
    def title(self) -> str:
        return self._title

    @property
    def short_title(self) -> str:
        """Concise filter name without subtitles or extra tags (e.g. 'RNNoise' instead of 'RNNoise — AI Denoiser')."""
        return self._title.split(" — ")[0].split(" – ")[0].split(" (")[0].strip()

    @property
    def chain_index(self) -> int:
        return self._chain_index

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
        self._chain_total = total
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

    def _on_move_up_clicked(self) -> None:
        self.request_move_up()

    def _on_move_down_clicked(self) -> None:
        self.request_move_down()

    def _on_remove_clicked(self) -> None:
        self.request_remove()

    def update_theme(self, theme_mode: str | None = None) -> None:
        """Refresh icons for the active theme."""
        color = get_theme_color("text_secondary", theme_mode=theme_mode)
        if hasattr(self, "_up_btn"):
            self._up_btn.setIcon(get_icon("fa5s.arrow-up", color=color, theme_mode=theme_mode))
        if hasattr(self, "_down_btn"):
            self._down_btn.setIcon(get_icon("fa5s.arrow-down", color=color, theme_mode=theme_mode))
        if hasattr(self, "_remove_btn"):
            self._remove_btn.setIcon(qta.icon("fa5s.trash-alt", color="#e94560"))

    def sync_tab_order(self) -> None:
        """Automatically chain Tab navigation order across all focusable body controls."""
        super().sync_tab_order(root_layout=self._body_layout, initial_previous=self._toggle)

    def get_all_tab_widgets(self) -> list[QWidget]:
        """Return all focusable widgets for this card in visual reading order:
        [Header, Move Up, Move Down, Remove, ...body controls...].
        """
        widgets: list[QWidget] = [self._header]
        for btn in (self._up_btn, self._down_btn, self._remove_btn):
            if btn is not None:
                widgets.append(btn)
        widgets.extend(self.collect_focusables(self._body_layout, include_hidden=True))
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
        self._on_toggle(new_state)

    def _find_dsp_core(self) -> QWidget | None:
        w = self.parentWidget()
        while w is not None:
            if hasattr(w, "_cards_by_id") and hasattr(w, "_get_chain"):
                return w
            w = w.parentWidget()
        return None

    def _get_rack_cards(self) -> list[BaseFilterCard]:
        rack = self._find_dsp_core()
        if rack is not None:
            if hasattr(rack, "_get_chain_items"):
                chain_items = rack._get_chain_items()
                return [
                    rack._cards_by_id[cid]
                    for cid, _, _ in chain_items
                    if cid in rack._cards_by_id and not rack._cards_by_id[cid].isHidden()
                ]
            chain = rack._get_chain()
            return [
                rack._cards_by_id[fid]
                for fid in chain
                if fid in rack._cards_by_id and not rack._cards_by_id[fid].isHidden()
            ]
        parent = self.parentWidget()
        if not parent or parent.layout() is None:
            return []
        cards: list[BaseFilterCard] = []
        for i in range(parent.layout().count()):
            item = parent.layout().itemAt(i)
            w = item.widget() if item else None
            if isinstance(w, BaseFilterCard) and not w.isHidden():
                cards.append(w)
        cards.sort(key=lambda c: getattr(c, "_chain_index", 0))
        return cards

    def focus_next_card(self) -> None:
        """Move keyboard focus to the next card header in the rack."""
        DynamicFocusManager.navigate_card_down(self._get_rack_cards(), self)

    def focus_prev_card(self, to_last_option: bool = True) -> None:
        """Move keyboard focus to the previous card (its last option if expanded, else header)."""
        DynamicFocusManager.navigate_card_up(
            self._get_rack_cards(),
            self,
            to_last_option=to_last_option,
        )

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
        self.expansion_changed.emit(self._is_expanded)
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

    # -- Path and config helpers --------------------------------------------

    def _path(self, rel: str) -> str:
        """Compute full config path under this card's dsp_prefix."""
        return f"{self._dsp_prefix}.{rel}" if rel else self._dsp_prefix

    def _get(self, rel: str, default: Any = None) -> Any:
        """Fetch config value relative to this card's dsp_prefix."""
        return self._bridge.get(self._path(rel), default=default)

    def _set(self, rel: str, value: Any) -> None:
        """Set config value relative to this card's dsp_prefix."""
        self._bridge.set(self._path(rel), value)

    def _refresh_extra(self) -> None:
        """No-op hook for subclasses to refresh custom controls on reset or preset change."""
        pass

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
        backend_val = self._bridge.get(f"{self._config_prefix}.{param_name}")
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
            return
        prefix = f"{self._config_prefix}."
        if path.startswith(prefix):
            param = path[len(prefix):]
            if param in self._sliders:
                self._sliders[param].set_value(float(value))

    # -- Initial state loader -----------------------------------------------

    def load_initial_state(self) -> None:
        """Read current config values into widgets."""
        try:
            enabled = bool(self._bridge.get(self._enable_key))
            self._toggle.set_checked_no_signal(enabled)
            self._header.setChecked(enabled)

            for param_name, slider in self._sliders.items():
                val = self._bridge.get(f"{self._config_prefix}.{param_name}")
                if val is not None:
                    slider.set_value(float(val))
        except (KeyError, TypeError):
            pass
