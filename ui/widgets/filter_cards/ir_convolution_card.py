"""Impulse Response (IR) Convolution UI card with standard keyboard navigation and accessibility."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from PyQt6.QtWidgets import QWidget

from ui.config_bridge import ConfigBridge
from ui.widgets.base_filter_card import BaseFilterCard
from ui.widgets.param_slider import ParamSlider


class IRConvolutionCard(BaseFilterCard):
    """Accordion filter card for an IR Convolution filter instance in the DSP Core signal chain.

    Features:
    - Header: Expand/collapse chevron, order index badge (#X), filter & file name,
      move up/down, remove, and bypass toggle switch.
    - Body (no popups):
      * Mix (Dry/Wet) slider: 0% to 100%
      * Gain slider: Output volume adjustment (-12 dB to +12 dB)
    """

    def __init__(
        self,
        bridge: ConfigBridge,
        dsp_prefix: str,
        slot_data: dict[str, Any] | None = None,
        parent: QWidget | None = None,
        initially_expanded: bool = False,
    ) -> None:
        self._updating_controls = False

        if slot_data is not None:
            self.slot_id: str = str(slot_data.get("id", ""))
            self.ir_file: str = str(slot_data.get("file", "") or "")
            file_name = Path(self.ir_file).name if self.ir_file else ""
            default_name = Path(self.ir_file).stem if self.ir_file else "IR Filter"
            self.slot_name: str = str(slot_data.get("name", "") or default_name)
            enabled = bool(slot_data.get("enabled", True))
            initial_mix = float(slot_data.get("mix", bridge.get(dsp_prefix, "ir_convolution", "mix")))
            initial_gain = float(slot_data.get("gain_db", bridge.get(dsp_prefix, "ir_convolution", "gain_db")))
            card_title = f"[IR] {self.slot_name}"
            description = file_name if file_name else "Impulse response simulation"
        else:
            self.slot_id = ""
            self.ir_file = str(bridge.get(dsp_prefix, "ir_convolution", "ir_file") or "")
            file_name = Path(self.ir_file).name if self.ir_file else ""
            self.slot_name = Path(self.ir_file).stem if self.ir_file else "Convolution"
            enabled = bool(bridge.get(dsp_prefix, "ir_convolution", "enabled"))
            initial_mix = float(bridge.get(dsp_prefix, "ir_convolution", "mix"))
            initial_gain = float(bridge.get(dsp_prefix, "ir_convolution", "gain_db"))
            card_title = f"[IR] {self.slot_name}" if self.slot_name else "IR Convolution"
            description = file_name if file_name else "Impulse response acoustic simulation"

        super().__init__(
            bridge,
            card_title,
            config_prefix="ir_convolution" if not self.slot_id else "",
            dsp_prefix=dsp_prefix,
            description=description,
            parent=parent,
            initially_expanded=initially_expanded,
            enable_config_key=None,
        )

        # Re-bind toggle switch
        self._toggle.toggled_signal.disconnect()
        self._toggle.set_checked_no_signal(enabled)
        self._header.setChecked(enabled)
        self._toggle.toggled_signal.connect(self._on_ir_toggle)

        # ── 1. Mix (Dry/Wet) Slider (0% - 100%) ───────────────────────
        self._mix_slider = ParamSlider(
            "Mix (Dry/Wet)",
            0.0,
            1.0,
            default=initial_mix,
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
            default=initial_gain,
            step=0.5,
            suffix=" dB",
            decimals=1,
            parent=self._body,
        )
        self._gain_slider.value_changed.connect(self._on_gain_changed)
        self._body_layout.addWidget(self._gain_slider)
        self._sliders["gain_db"] = self._gain_slider

        self.sync_tab_order()

    def _update_slot_prop(self, key: str, value: Any) -> None:
        """Update a specific parameter in this slot's configuration dictionary."""
        if not self.slot_id:
            return
        slots_val = self._bridge.get(self._dsp_prefix, "ir_convolution", "slots")
        if not isinstance(slots_val, list):
            return
        slots = [dict(s) for s in slots_val if isinstance(s, dict)]
        idx = next((i for i, s in enumerate(slots) if s.get("id") == self.slot_id), None)
        if idx is not None:
            slots[idx][key] = value
            self._bridge.set(f"{self._dsp_prefix}.ir_convolution.slots", slots)
            if idx == 0:
                # Keep legacy/single keys in sync with primary slot
                if key == "mix":
                    self._bridge.set(f"{self._dsp_prefix}.ir_convolution.mix", value)
                elif key == "gain_db":
                    self._bridge.set(f"{self._dsp_prefix}.ir_convolution.gain_db", value)
                elif key == "enabled":
                    self._bridge.set(f"{self._dsp_prefix}.ir_convolution.enabled", value)

    def _on_ir_toggle(self, enabled: bool) -> None:
        self._header.setChecked(enabled)
        if self.slot_id:
            self._update_slot_prop("enabled", enabled)
        else:
            self._bridge.set(f"{self._dsp_prefix}.ir_convolution.enabled", enabled)

    def _on_mix_changed(self, value: float) -> None:
        if self._updating_controls:
            return
        if self.slot_id:
            self._update_slot_prop("mix", value)
        else:
            self._bridge.set(f"{self._dsp_prefix}.ir_convolution.mix", value)

    def _on_gain_changed(self, value: float) -> None:
        if self._updating_controls:
            return
        if self.slot_id:
            self._update_slot_prop("gain_db", value)
        else:
            self._bridge.set(f"{self._dsp_prefix}.ir_convolution.gain_db", value)

    def _on_config_changed(self, path: str, value: Any) -> None:
        if not self.slot_id:
            super()._on_config_changed(path, value)
            return

        slots_path = f"{self._dsp_prefix}.ir_convolution.slots"
        if path in (slots_path, "", self._dsp_prefix):
            slots = self._bridge.get(self._dsp_prefix, "ir_convolution", "slots")
            if isinstance(slots, list):
                for s in slots:
                    if isinstance(s, dict) and s.get("id") == self.slot_id:
                        self._updating_controls = True
                        try:
                            en = bool(s.get("enabled", True))
                            self._toggle.set_checked_no_signal(en)
                            self._header.setChecked(en)
                            if "mix" in s:
                                self._mix_slider.set_value(float(s["mix"]))
                            if "gain_db" in s:
                                self._gain_slider.set_value(float(s["gain_db"]))
                        finally:
                            self._updating_controls = False
                        break
