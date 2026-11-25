"""VST3 individual plugin card for DSP Core."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PyQt6 import sip
from PyQt6.QtCore import QSize, Qt
from PyQt6.QtGui import QCursor
from PyQt6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QPushButton,
    QWidget,
)

from dsp.filters.vst3 import VST3Manager
from ui.config_bridge import ConfigBridge
from ui.theme import get_icon, get_theme_color
from ui.widgets.base_filter_card import BaseFilterCard
from ui.widgets.param_slider import ParamSlider
from ui.widgets.toggle_switch import ToggleSwitch


class VST3Card(BaseFilterCard):
    """Accordion card for an individual VST3 plugin loaded in the DSP Core signal chain.

    Complies with DSP Core visual language:
    - Header: Chevron, #X badge, [VST3] Title + Vendor/Category subtitle, Up/Down, Trash, Enable/Bypass.
    - Expanded Body: Blend slider, inline dynamic parameters (no popup dialog), and Open Native GUI button.
    """

    def __init__(
        self,
        bridge: ConfigBridge,
        instance_id: str,
        dsp_prefix: str,
        vst3_manager: VST3Manager | None = None,
        parent: QWidget | None = None,
        initially_expanded: bool = False,
    ) -> None:
        self.instance_id = instance_id
        self._manager = vst3_manager
        self._param_widgets: dict[str, Any] = {}
        self._gui_btn: QPushButton | None = None

        path = str(bridge.get(dsp_prefix, "instances", instance_id, "path"))
        file_name = Path(path).stem if path else "Plugin"
        card_title = f"[VST3] {file_name}"

        canonical = vst3_manager.get_canonical_plugin(instance_id) if vst3_manager else None
        vendor = getattr(canonical, "manufacturer_name", "Unknown") if canonical else "Unknown"
        category = getattr(canonical, "category", "Effect") if canonical else "Effect"
        latency = getattr(canonical, "reported_latency_samples", 0) if canonical else 0

        sub_text = f"{vendor} • {category}"
        if latency > 0:
            sub_text += f" • {latency} smp latency"

        dry_wet = float(bridge.get(dsp_prefix, "instances", instance_id, "dry_wet"))

        super().__init__(
            bridge,
            card_title,
            config_prefix=f"instances.{instance_id}",
            dsp_prefix=dsp_prefix,
            description=sub_text,
            parent=parent,
            initially_expanded=initially_expanded,
            enable_config_key=f"instances.{instance_id}.enabled",
        )
        self.setObjectName("VST3Card")

        # ── 1. Base Controls: Blend / Mix Slider ─────────────────────
        self._dry_wet_slider = ParamSlider(
            "Blend",
            0.0,
            1.0,
            initial=dry_wet,
            step=0.01,
            suffix="%",
            decimals=2,
            parent=self._body,
            display_as_percent=True,
        )
        self._dry_wet_slider.value_changed.connect(self._on_dry_wet_changed)
        self._body_layout.addWidget(self._dry_wet_slider)
        self._sliders["dry_wet"] = self._dry_wet_slider

        # ── 2. Dynamic Plugin Parameters (Inline without popup modal) ──
        self._build_dynamic_parameters(canonical)

        # ── 3. Action Button: Open Plugin Native GUI ─────────────────
        if canonical and hasattr(canonical, "show_editor"):
            self._gui_btn = QPushButton(" Open Plugin Interface", self._body)
            self._gui_btn.setObjectName("SettingsButton")
            self._gui_btn.setIcon(get_icon("fa5s.window-restore"))
            self._gui_btn.setIconSize(QSize(13, 13))
            self._gui_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
            self._gui_btn.setAccessibleName(f"Open {file_name} interface")
            self._gui_btn.clicked.connect(self._on_open_gui_clicked)
            self._body_layout.addWidget(self._gui_btn, alignment=Qt.AlignmentFlag.AlignLeft)
            self.exclude_from_arrow_nav(self._gui_btn)

        self.load_initial_state()
        self.sync_tab_order()

    def _on_dry_wet_changed(self, value: float) -> None:
        self._bridge.set(f"{self._dsp_prefix}.instances.{self.instance_id}.dry_wet", value)

    def _build_dynamic_parameters(self, canonical: Any | None) -> None:
        """Dynamically render scalar parameters exposed by the VST3 plugin without opening a modal."""
        if not canonical:
            return

        params = getattr(canonical, "parameters", None)
        if not isinstance(params, dict):
            return

        saved_params = dict(self._bridge.get(self._dsp_prefix, "instances", self.instance_id, "parameters"))
        max_inline_params = 8
        count = 0

        for p_name, p_obj in params.items():
            if count >= max_inline_params:
                break
            if p_name.lower() in ("bypass", "enabled", "dry_wet"):
                continue

            val = saved_params.get(p_name, getattr(p_obj, "value", None))
            if val is None:
                continue

            label = getattr(p_obj, "name", p_name) or p_name
            label = label.replace("_", " ").title()

            if isinstance(val, bool) or getattr(p_obj, "type", None) == "boolean":
                row = QHBoxLayout()
                lbl = QLabel(label, self._body)
                lbl.setStyleSheet("font-size: 11px; font-weight: 500;")
                toggle = ToggleSwitch(parent=self._body)
                toggle.set_checked_no_signal(bool(val))
                toggle.toggled_signal.connect(lambda chk, name=p_name: self._on_dynamic_param_toggle(name, chk))
                row.addWidget(lbl)
                row.addStretch()
                row.addWidget(toggle)
                self._body_layout.addLayout(row)
                self._param_widgets[p_name] = toggle
                count += 1
            elif isinstance(val, (int, float)):
                min_v = float(getattr(p_obj, "min_value", 0.0))
                max_v = float(getattr(p_obj, "max_value", 1.0))
                if min_v >= max_v:
                    min_v, max_v = 0.0, 1.0

                step = (max_v - min_v) / 100.0 if (max_v - min_v) > 0 else 0.01
                slider = ParamSlider(
                    label=label,
                    min_val=min_v,
                    max_val=max_v,
                    initial=float(val),
                    step=step,
                    decimals=2,
                    parent=self._body,
                )
                slider.value_changed.connect(lambda v, name=p_name: self._on_dynamic_param_slider(name, v))
                self._body_layout.addWidget(slider)
                self._param_widgets[p_name] = slider
                count += 1

    def _on_dynamic_param_toggle(self, name: str, checked: bool) -> None:
        self._bridge.set(
            f"{self._dsp_prefix}.instances.{self.instance_id}.parameters.{name}",
            checked,
        )

    def _on_dynamic_param_slider(self, name: str, value: float) -> None:
        self._bridge.set(
            f"{self._dsp_prefix}.instances.{self.instance_id}.parameters.{name}",
            value,
        )

    def _on_config_changed(self, path: str, value: Any) -> None:
        super()._on_config_changed(path, value)
        param_prefix = f"{self._config_prefix}.parameters."
        if path.startswith(param_prefix):
            p_name = path[len(param_prefix) :]
            widget = self._param_widgets.get(p_name)
            if widget is not None and not sip.isdeleted(widget) and value is not None:
                if isinstance(widget, ToggleSwitch):
                    widget.set_checked_no_signal(bool(value))
                elif isinstance(widget, ParamSlider):
                    widget.set_value(float(value))

    def _refresh_extra(self) -> None:
        try:
            params = self._bridge.get(self._dsp_prefix, "instances", self.instance_id, "parameters")
        except (KeyError, TypeError):
            return
        if not isinstance(params, dict):
            return
        for p_name, widget in self._param_widgets.items():
            if sip.isdeleted(widget) or p_name not in params:
                continue
            val = params[p_name]
            if val is None:
                continue
            if isinstance(widget, ToggleSwitch):
                widget.set_checked_no_signal(bool(val))
            elif isinstance(widget, ParamSlider):
                widget.set_value(float(val))

    def _on_open_gui_clicked(self) -> None:
        if self._manager is None:
            return
        self._manager.open_plugin_editor(self.instance_id, on_close=self._on_editor_closed)

    def _on_editor_closed(self) -> None:
        if sip.isdeleted(self):
            return
        canonical = self._manager.get_canonical_plugin(self.instance_id) if self._manager else None
        if canonical:
            for p_name, widget in self._param_widgets.items():
                if sip.isdeleted(widget):
                    continue
                val = getattr(canonical, p_name, None)
                if val is not None:
                    if isinstance(widget, ToggleSwitch):
                        widget.set_checked_no_signal(bool(val))
                    elif isinstance(widget, ParamSlider):
                        widget.set_value(float(val))

    def update_theme(self, theme_mode: str | None = None) -> None:
        super().update_theme(theme_mode)
        if self._gui_btn is not None:
            self._gui_btn.setIcon(
                get_icon(
                    "fa5s.window-restore",
                    color=get_theme_color("text_secondary", theme_mode=theme_mode),
                    theme_mode=theme_mode,
                )
            )
