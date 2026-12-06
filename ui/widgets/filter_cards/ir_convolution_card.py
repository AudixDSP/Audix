"""Impulse Response (IR) Convolution UI card with standard keyboard navigation and accessibility."""

from __future__ import annotations

from pathlib import Path

from PyQt6.QtWidgets import QWidget

from ui.config_bridge import ConfigBridge
from ui.widgets.base_filter_card import BaseFilterCard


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
    ) -> None:
        self.instance_id = instance_id

        ir_file = str(bridge.get(dsp_prefix, "instances", instance_id, "ir_file"))
        file_name = Path(ir_file).name if ir_file else ""
        stem = Path(ir_file).stem if ir_file else "IR Filter"
        card_title = f"[IR] {stem}"
        description = file_name if file_name else "Impulse response simulation"

        super().__init__(
            bridge,
            card_title,
            config_prefix=f"instances.{instance_id}",
            dsp_prefix=dsp_prefix,
            description=description,
            parent=parent,
            enable_config_key=f"instances.{instance_id}.enabled",
        )

        self._add_slider(
            "Mix (Dry/Wet)",
            "mix",
            0.0,
            1.0,
            step=0.01,
            suffix="%",
            decimals=2,
            display_as_percent=True,
        )
        self._add_slider(
            "Gain",
            "gain_db",
            -12.0,
            12.0,
            step=0.5,
            suffix="dB",
            decimals=1,
        )

        self.load_initial_state()
        self.sync_tab_order()
