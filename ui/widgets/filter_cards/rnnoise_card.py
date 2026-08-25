"""RNNoise (AI Denoiser) UI card with integrated VAD gate controls.

This card is *special*: the enable path is ``dsp.rnnoise_enabled`` (a flat
key under ``dsp``), not ``dsp.rnnoise.enabled``.  The VAD gate toggle
(``dsp.vad_gate_enabled``) and threshold slider (``dsp.vad_threshold``)
are logically grouped here because they depend on RNNoise output.
"""
from __future__ import annotations

from typing import Any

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


class RNNoiseCard(QFrame):
    """RNNoise AI denoiser card — does not extend ``BaseFilterCard`` because
    its config paths do not follow the ``dsp.<section>.enabled`` convention."""

    def __init__(self, bridge: ConfigBridge, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._bridge = bridge

        self.setObjectName("FilterCard")
        self.setFrameShape(QFrame.Shape.StyledPanel)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 12, 16, 12)
        layout.setSpacing(8)

        # ── header ────────────────────────────────────────────────────
        header = QHBoxLayout()
        header.setSpacing(12)

        title_col = QVBoxLayout()
        title_col.setSpacing(2)
        title = QLabel("RNNoise — AI Denoiser")
        title.setObjectName("FilterTitle")
        title_col.addWidget(title)
        desc = QLabel("Deep neural network noise suppression")
        desc.setObjectName("FilterDescription")
        title_col.addWidget(desc)

        header.addLayout(title_col)
        header.addStretch()

        self._toggle = ToggleSwitch()
        header.addWidget(self._toggle)
        layout.addLayout(header)

        # ── separator ─────────────────────────────────────────────────
        sep = QFrame()
        sep.setFrameShape(QFrame.Shape.HLine)
        sep.setObjectName("CardSeparator")
        layout.addWidget(sep)

        # ── VAD gate sub-section ──────────────────────────────────────
        vad_row = QHBoxLayout()
        vad_label = QLabel("VAD Voice Gate")
        vad_label.setStyleSheet("color: #8b949e; font-size: 12px; font-weight: bold;")
        vad_row.addWidget(vad_label)
        vad_row.addStretch()
        self._vad_toggle = ToggleSwitch()
        vad_row.addWidget(self._vad_toggle)
        layout.addLayout(vad_row)

        self._vad_threshold = ParamSlider(
            "VAD Threshold", 0.0, 1.0, 0.3, 0.01, "", 2
        )
        layout.addWidget(self._vad_threshold)

        # ── wiring ────────────────────────────────────────────────────
        self._toggle.toggled_signal.connect(self._on_rnnoise_toggle)
        self._vad_toggle.toggled_signal.connect(self._on_vad_toggle)
        self._vad_threshold.value_changed.connect(self._on_vad_threshold)
        bridge.config_changed.connect(self._on_config_changed)

        self._load_initial()

    # -- dispatch -----------------------------------------------------------

    def _on_rnnoise_toggle(self, enabled: bool) -> None:
        self._bridge.set("dsp.rnnoise_enabled", enabled)

    def _on_vad_toggle(self, enabled: bool) -> None:
        self._bridge.set("dsp.vad_gate_enabled", enabled)

    def _on_vad_threshold(self, value: float) -> None:
        self._bridge.set("dsp.vad_threshold", value)

    # -- external changes ---------------------------------------------------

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
                bool(self._bridge.get("dsp", "rnnoise_enabled"))
            )
            self._vad_toggle.set_checked_no_signal(
                bool(self._bridge.get("dsp", "vad_gate_enabled"))
            )
            self._vad_threshold.set_value(
                float(self._bridge.get("dsp", "vad_threshold"))
            )
        except (KeyError, TypeError):
            pass
