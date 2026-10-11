"""RNNoise (AI Denoiser) UI card with Windows 11-style collapsible accordion controls.

Inherits from ``BaseFilterCard`` to share the fluid height animation, rotating chevron,
active status badges, and keyboard navigation.
"""
from __future__ import annotations

from typing import Any
from PyQt6.QtWidgets import QHBoxLayout, QLabel, QWidget

from ui.config_bridge import ConfigBridge
from ui.widgets.base_filter_card import BaseFilterCard
from ui.widgets.param_slider import ParamSlider
from ui.widgets.toggle_switch import ToggleSwitch


class RNNoiseCard(BaseFilterCard):
    """RNNoise AI denoiser card with collapsible accordion layout."""

    def __init__(
        self,
        bridge: ConfigBridge,
        parent: QWidget | None = None,
        initially_expanded: bool = False,
    ) -> None:
        super().__init__(
            bridge,
            "RNNoise — AI Denoiser",
            "dsp",
            description="AI noise suppression",
            parent=parent,
            initially_expanded=initially_expanded,
            enable_config_key="dsp.rnnoise_enabled",
        )

        # ── VAD Voice Gate Sub-Controls inside body ──
        vad_row = QHBoxLayout()
        vad_label = QLabel("VAD Voice Gate")
        vad_label.setStyleSheet("color: #8b949e; font-size: 12px; font-weight: bold;")
        vad_row.addWidget(vad_label)
        vad_row.addStretch()

        self._vad_toggle = ToggleSwitch()
        self._vad_toggle.setAccessibleName("VAD Voice Gate")
        vad_row.addWidget(self._vad_toggle)
        self._body_layout.addLayout(vad_row)

        initial_thresh = float(self._bridge.get("dsp", "vad_threshold", default=0.3))
        self._vad_threshold = ParamSlider(
            "VAD Threshold",
            0.0,
            1.0,
            initial_thresh,
            step=0.01,
            suffix="%",
            decimals=2,
            parent=self._body,
            display_as_percent=True,
        )
        self._body_layout.addWidget(self._vad_threshold)
        self._sliders["vad_threshold"] = self._vad_threshold

        # Explicit sequential tab order
        QWidget.setTabOrder(self._toggle, self._vad_toggle)
        QWidget.setTabOrder(self._vad_toggle, self._vad_threshold.slider_widget)
        QWidget.setTabOrder(self._vad_threshold.slider_widget, self._vad_threshold.value_box_widget)

        # Wiring
        self._vad_toggle.toggled_signal.connect(self._on_vad_toggle)
        self._vad_threshold.value_changed.connect(self._on_vad_threshold)

        self._load_rnnoise_initial()

    def get_focusable_options(self) -> list[QWidget]:
        options = []
        if hasattr(self, "_vad_toggle") and self._vad_toggle.isVisible():
            options.append(self._vad_toggle)
        if hasattr(self, "_vad_threshold") and self._vad_threshold.isVisible():
            options.append(self._vad_threshold.slider_widget)
        return options

    def _on_vad_toggle(self, enabled: bool) -> None:
        self._bridge.set("dsp.vad_gate_enabled", enabled)

    def _on_vad_threshold(self, value: float) -> None:
        self._bridge.set("dsp.vad_threshold", value)

    def _on_config_changed(self, path: str, value: Any) -> None:
        super()._on_config_changed(path, value)
        if path == "dsp.vad_gate_enabled":
            self._vad_toggle.set_checked_no_signal(bool(value))
        elif path == "dsp.vad_threshold":
            self._vad_threshold.set_value(float(value))
        elif path == "":
            try:
                dsp_sec = value.get("dsp", {})
                if "vad_gate_enabled" in dsp_sec:
                    self._vad_toggle.set_checked_no_signal(bool(dsp_sec["vad_gate_enabled"]))
            except (AttributeError, TypeError):
                pass

    def _load_rnnoise_initial(self) -> None:
        self.load_initial_state()
        vad_enabled = bool(self._bridge.get("dsp", "vad_gate_enabled", default=False))
        self._vad_toggle.set_checked_no_signal(vad_enabled)
        vad_thresh = float(self._bridge.get("dsp", "vad_threshold", default=0.3))
        self._vad_threshold.set_value(vad_thresh)
