"""Shared source bar factory for Auxiliary Inputs tabs."""

from __future__ import annotations

from collections.abc import Callable

from PyQt6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QSizePolicy,
)

from ui.config_bridge import ConfigBridge
from ui.widgets.param_slider import ParamSlider
from ui.widgets.toggle_switch import ToggleSwitch


def build_auxiliary_source_bar(
    bridge: ConfigBridge,
    *,
    section_title: str,
    config_section: str,
    toggle_accessible_name: str,
    slider_label: str,
    slider_accessible_name: str,
    on_toggled: Callable[[bool], None],
    supported: bool = True,
) -> tuple[QFrame, ToggleSwitch, ParamSlider]:
    """Build the shared top source bar (toggle switch + master volume slider)."""
    source_card = QFrame()
    source_card.setObjectName("FilterCard")
    source_row = QHBoxLayout(source_card)
    source_row.setContentsMargins(14, 8, 14, 8)
    source_row.setSpacing(12)

    lbl = QLabel(section_title)
    lbl.setObjectName("SectionHeaderLabel")
    source_row.addWidget(lbl)

    is_enabled = bool(bridge.get("background_audio", config_section, "enabled"))
    toggle = ToggleSwitch(checked=is_enabled)
    toggle.setAccessibleName(toggle_accessible_name)
    toggle.setEnabled(supported)
    toggle.toggled_signal.connect(on_toggled)
    source_row.addWidget(toggle)

    vol = float(bridge.get("background_audio", config_section, "volume"))
    vol_min = float(bridge.get("routing_matrix", "volume_min"))
    vol_max = float(bridge.get("routing_matrix", "volume_max"))
    vol_step = float(bridge.get("routing_matrix", "volume_step"))
    slider = ParamSlider(
        slider_label,
        vol_min,
        vol_max,
        vol,
        step=vol_step,
        suffix="%",
        decimals=2,
        display_as_percent=True,
    )
    slider.setAccessibleName(slider_accessible_name)
    slider.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
    slider.setEnabled(is_enabled and supported)
    slider.value_changed.connect(lambda v: bridge.set(f"background_audio.{config_section}.volume", v))
    toggle.toggled_signal.connect(lambda checked: slider.setEnabled(checked and supported))
    source_row.addWidget(slider, stretch=1)
    return source_card, toggle, slider
