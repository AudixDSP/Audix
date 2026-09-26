"""RNNoise (AI Denoiser) UI card with Windows 11-style collapsible accordion controls.

This card is *special*: the enable path is ``dsp.rnnoise_enabled`` (a flat
key under ``dsp``), not ``dsp.rnnoise.enabled``.  The VAD gate toggle
(``dsp.vad_gate_enabled``) and threshold slider (``dsp.vad_threshold``)
are logically grouped inside its collapsible body.
"""
from __future__ import annotations

from typing import Any

import qtawesome as qta
from PyQt6.QtCore import QSize, Qt
from PyQt6.QtGui import QCursor
from PyQt6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from ui.accessibility import announce
from ui.config_bridge import ConfigBridge
from ui.widgets.base_filter_card import CardHeaderWidget
from ui.widgets.param_slider import ParamSlider
from ui.widgets.toggle_switch import ToggleSwitch


class RNNoiseCard(QFrame):
    """RNNoise AI denoiser card with collapsible accordion layout."""

    def __init__(
        self,
        bridge: ConfigBridge,
        parent: QWidget | None = None,
        initially_expanded: bool = False,
    ) -> None:
        super().__init__(parent)
        self._bridge = bridge
        self._is_expanded = initially_expanded

        self.setObjectName("FilterCard")
        self.setFrameShape(QFrame.Shape.StyledPanel)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self._update_container_accessibility()

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 10, 12, 10)
        layout.setSpacing(6)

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

        # Title & Description
        title_col = QVBoxLayout()
        title_col.setSpacing(2)
        title = QLabel("RNNoise — AI Denoiser")
        title.setObjectName("FilterTitle")
        title_col.addWidget(title)
        desc = QLabel("AI noise suppression")
        desc.setObjectName("FilterDescription")
        title_col.addWidget(desc)

        header_layout.addLayout(title_col)
        header_layout.addStretch()

        self._toggle = ToggleSwitch()
        self._toggle.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self._toggle.setAccessibleName("RNNoise AI Denoiser")
        header_layout.addWidget(self._toggle)

        self._header.clicked.connect(self.toggle_expanded)
        layout.addWidget(self._header)
        QWidget.setTabOrder(self._header, self._toggle)
        self._update_header_accessibility()

        # ── 2. Separator Line ─────────────────────────────────────────
        self._sep = QFrame()
        self._sep.setFrameShape(QFrame.Shape.HLine)
        self._sep.setObjectName("CardSeparator")
        self._sep.setVisible(self._is_expanded)
        layout.addWidget(self._sep)

        # ── 3. Collapsible Body Container ─────────────────────────────
        self._body = QWidget()
        self._body.setObjectName("CardBody")
        body_layout = QVBoxLayout(self._body)
        body_layout.setContentsMargins(8, 6, 8, 4)
        body_layout.setSpacing(6)
        self._body.setVisible(self._is_expanded)

        # VAD Voice Gate sub-row
        vad_row = QHBoxLayout()
        vad_label = QLabel("VAD Voice Gate")
        vad_label.setStyleSheet("color: #8b949e; font-size: 12px; font-weight: bold;")
        vad_row.addWidget(vad_label)
        vad_row.addStretch()
        self._vad_toggle = ToggleSwitch()
        self._vad_toggle.setAccessibleName("VAD Voice Gate")
        vad_row.addWidget(self._vad_toggle)
        body_layout.addLayout(vad_row)

        self._vad_threshold = ParamSlider(
            "VAD Threshold",
            0.0,
            1.0,
            0.3,
            step=0.01,
            suffix="",
            decimals=2,
            parent=self._body,
            display_as_percent=False,
        )
        body_layout.addWidget(self._vad_threshold)

        layout.addWidget(self._body)

        # Explicit sequential tab order
        QWidget.setTabOrder(self._toggle, self._vad_toggle)
        QWidget.setTabOrder(self._vad_toggle, self._vad_threshold.slider_widget)

        # ── Wiring ────────────────────────────────────────────────────
        self._toggle.toggled_signal.connect(self._on_rnnoise_toggle)
        self._vad_toggle.toggled_signal.connect(self._on_vad_toggle)
        self._vad_threshold.value_changed.connect(self._on_vad_threshold)
        bridge.config_changed.connect(self._on_config_changed)

        self._load_initial()

    # -- Accessibility Helpers & Focus Navigation ----------------------------

    def _update_container_accessibility(self) -> None:
        announce = bool(self._bridge.get("ui", "accessibility", "announce_containers", default=False))
        self.setAccessibleName("RNNoise AI Denoiser Filter Card" if announce else "")

    def _update_header_accessibility(self) -> None:
        self._header.setAccessibleName("RNNoise AI Denoiser")
        self._header.setAccessibleDescription("Expanded" if self._is_expanded else "Collapsed")

    def get_focusable_options(self) -> list[QWidget]:
        """Return list of child option widgets inside this card for arrow key navigation."""
        options = []
        if hasattr(self, "_vad_toggle") and self._vad_toggle.isVisible():
            options.append(self._vad_toggle)
        if hasattr(self, "_vad_threshold") and self._vad_threshold.isVisible():
            options.append(self._vad_threshold.slider_widget)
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
        self.set_expanded(not self._is_expanded)
        announce("Expanded" if self._is_expanded else "Collapsed", self._header)

    def set_expanded(self, expanded: bool) -> None:
        self._is_expanded = expanded
        self._update_chevron()
        self._update_header_accessibility()
        self._sep.setVisible(self._is_expanded)
        self._body.setVisible(self._is_expanded)

    @property
    def is_expanded(self) -> bool:
        return self._is_expanded

    # -- Dispatch -----------------------------------------------------------

    def _on_rnnoise_toggle(self, enabled: bool) -> None:
        self._bridge.set("dsp.rnnoise_enabled", enabled)

    def _on_vad_toggle(self, enabled: bool) -> None:
        self._bridge.set("dsp.vad_gate_enabled", enabled)

    def _on_vad_threshold(self, value: float) -> None:
        self._bridge.set("dsp.vad_threshold", value)

    # -- External changes ---------------------------------------------------

    def _on_config_changed(self, path: str, value: Any) -> None:
        if path == "":
            self._handle_full_reset(value)
            self._update_container_accessibility()
            return
        if path == "dsp.rnnoise_enabled":
            self._toggle.set_checked_no_signal(bool(value))
        elif path == "dsp.vad_gate_enabled":
            self._vad_toggle.set_checked_no_signal(bool(value))
        elif path == "dsp.vad_threshold":
            self._vad_threshold.set_value(float(value))
        elif path == "ui.accessibility.announce_containers":
            self._update_container_accessibility()

    def _handle_full_reset(self, snapshot: dict) -> None:
        try:
            dsp = snapshot["dsp"]
            self._toggle.set_checked_no_signal(bool(dsp.get("rnnoise_enabled", False)))
            self._vad_toggle.set_checked_no_signal(bool(dsp.get("vad_gate_enabled", False)))
            self._vad_threshold.set_value(float(dsp.get("vad_threshold", 0.3)))
        except (KeyError, TypeError):
            pass

    def _load_initial(self) -> None:
        try:
            self._toggle.set_checked_no_signal(
                bool(self._bridge.get("dsp", "rnnoise_enabled", default=False))
            )
            self._vad_toggle.set_checked_no_signal(
                bool(self._bridge.get("dsp", "vad_gate_enabled", default=False))
            )
            self._vad_threshold.set_value(
                float(self._bridge.get("dsp", "vad_threshold", default=0.3))
            )
        except (KeyError, TypeError):
            pass
