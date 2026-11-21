"""Impulse Response (IR) Convolution UI card with standard keyboard navigation and accessibility."""

from __future__ import annotations

from pathlib import Path

from PyQt6.QtWidgets import QWidget

from ui.config_bridge import ConfigBridge
from ui.widgets.base_filter_card import BaseFilterCard
from ui.widgets.param_slider import ParamSlider


class IRConvolutionCard(BaseFilterCard):
    """Accordion filter card for an IR Convolution filter instance in the DSP Core signal chain.

    Features:
    - Header: Expand/collapse chevron, order index badge (#X), filter & file name,
      move up/down, remove, and standard bypass toggle switch.
    - Body:
      * Mix (Dry/Wet) slider: 0% to 100%
      * Gain slider: Output volume adjustment (-12 dB to +12 dB)
    """

    def __init__(
        self,
        bridge: ConfigBridge,
        instance_id: str,
        dsp_prefix: str,
        parent: QWidget | None = None,
        initially_expanded: bool = False,
    ) -> None:
        self.instance_id = instance_id

        ir_file = str(bridge.get(dsp_prefix, "instances", instance_id, "ir_file"))
        file_name = Path(ir_file).name if ir_file else ""
        stem = Path(ir_file).stem if ir_file else "IR Filter"
        card_title = f"[IR] {stem}"
        description = file_name if file_name else "Impulse response simulation"

        mix = float(bridge.get(dsp_prefix, "instances", instance_id, "mix"))
        gain_db = float(bridge.get(dsp_prefix, "instances", instance_id, "gain_db"))

        super().__init__(
            bridge,
            card_title,
            config_prefix=f"instances.{instance_id}",
            dsp_prefix=dsp_prefix,
            description=description,
            parent=parent,
            initially_expanded=initially_expanded,
            enable_config_key=f"instances.{instance_id}.enabled",
        )

        # ── 1. Mix (Dry/Wet) Slider (0% - 100%) ───────────────────────
        self._mix_slider = ParamSlider(
            "Mix (Dry/Wet)",
            0.0,
            1.0,
            initial=mix,
            step=0.01,
            suffix="%",
            decimals=2,
            parent=self._body,
            display_as_percent=True,
        )
        self._mix_slider.value_changed.connect(self._on_mix_changed)
        self._body_layout.addWidget(self._mix_slider)
        self._sliders["mix"] = self._mix_slider

        # ── 2. Gain Slider (-12 dB to +12 dB) ─────────────────────────
        self._gain_slider = ParamSlider(
            "Gain",
            -12.0,
            12.0,
            initial=gain_db,
            step=0.5,
            suffix="dB",
            decimals=1,
            parent=self._body,
        )
        self._gain_slider.value_changed.connect(self._on_gain_changed)
        self._body_layout.addWidget(self._gain_slider)
        self._sliders["gain_db"] = self._gain_slider

        self.load_initial_state()
        self.sync_tab_order()

    def _on_mix_changed(self, value: float) -> None:
        self._bridge.set(f"{self._dsp_prefix}.instances.{self.instance_id}.mix", value)

    def _on_gain_changed(self, value: float) -> None:
        self._bridge.set(f"{self._dsp_prefix}.instances.{self.instance_id}.gain_db", value)
