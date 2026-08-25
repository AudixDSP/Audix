"""RNNoise (AI Denoiser) UI card with Windows 11-style collapsible accordion controls.

This card is *special*: the enable path is ``dsp.rnnoise_enabled`` (a flat
key under ``dsp``), not ``dsp.rnnoise.enabled``.  The VAD gate toggle
(``dsp.vad_gate_enabled``) and threshold slider (``dsp.vad_threshold``)
are logically grouped inside its collapsible body.
"""
from __future__ import annotations

from typing import Any

from PyQt6.QtCore import Qt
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

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 10, 12, 10)
        layout.setSpacing(6)

        # ── 1. Clickable Header Row ───────────────────────────────────
        self._header = CardHeaderWidget(self)
        header_layout = QHBoxLayout(self._header)
        header_layout.setContentsMargins(8, 6, 8, 6)
        header_layout.setSpacing(12)

        # Chevron indicator
        self._chevron = QLabel("▼" if self._is_expanded else "▶")
        self._chevron.setObjectName("ChevronIcon")
        self._chevron.setFixedWidth(16)
        self._chevron.setAlignment(Qt.AlignmentFlag.AlignCenter)
        header_layout.addWidget(self._chevron)

        # Title & Description
        title_col = QVBoxLayout()
        title_col.setSpacing(2)
        title = QLabel("RNNoise — AI Denoiser")
        title.setObjectName("FilterTitle")
        title_col.addWidget(title)
        desc = QLabel("Deep neural network noise suppression")
        desc.setObjectName("FilterDescription")
        title_col.addWidget(desc)

        header_layout.addLayout(title_col)
        header_layout.addStretch()

        self._toggle = ToggleSwitch()
        self._toggle.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        header_layout.addWidget(self._toggle)

        self._header.clicked.connect(self.toggle_expanded)
        layout.addWidget(self._header)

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
        vad_row.addWidget(self._vad_toggle)
        body_layout.addLayout(vad_row)

        self._vad_threshold = ParamSlider(
            "VAD Threshold", 0.0, 1.0, 0.3, 0.01, "", 2, parent=self._body
        )
        body_layout.addWidget(self._vad_threshold)

        layout.addWidget(self._body)

        # ── Wiring ────────────────────────────────────────────────────
        self._toggle.toggled_signal.connect(self._on_rnnoise_toggle)
        self._vad_toggle.toggled_signal.connect(self._on_vad_toggle)
        self._vad_threshold.value_changed.connect(self._on_vad_threshold)
        bridge.config_changed.connect(self._on_config_changed)

        self._load_initial()

    # -- Accordion Expansion ------------------------------------------------

    def toggle_expanded(self) -> None:
        self.set_expanded(not self._is_expanded)

    def set_expanded(self, expanded: bool) -> None:
        self._is_expanded = expanded
        self._chevron.setText("▼" if self._is_expanded else "▶")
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
            return
        if path == "dsp.rnnoise_enabled":
            self._toggle.set_checked_no_signal(bool(value))
        elif path == "dsp.vad_gate_enabled":
            self._vad_toggle.set_checked_no_signal(bool(value))
        elif path == "dsp.vad_threshold":
            self._vad_threshold.set_value(float(value))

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
