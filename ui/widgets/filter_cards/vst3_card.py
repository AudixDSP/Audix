"""VST3 individual plugin card for DSP Core."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PyQt6 import sip
from PyQt6.QtCore import QSize, Qt
from PyQt6.QtGui import QCursor
from PyQt6.QtWidgets import (
    QComboBox,
    QPushButton,
    QWidget,
)

from dsp.filters.vst3 import VST3Manager
from ui.config_bridge import ConfigBridge
from ui.theme import get_icon, get_theme_color
from ui.widgets.base_filter_card import BaseFilterCard
from ui.widgets.param_slider import ParamSlider
from ui.widgets.toggle_switch import ToggleSwitch
from utils.logger import get_logger

_logger = get_logger(__name__)


def _set_combo_value_no_signal(combo: QComboBox, value: Any) -> None:
    idx = combo.findData(value)
    if idx < 0:
        idx = combo.findText(str(value))
    if idx >= 0:
        combo.blockSignals(True)
        try:
            combo.setCurrentIndex(idx)
        finally:
            combo.blockSignals(False)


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
    ) -> None:
        self.instance_id = instance_id
        self._manager = vst3_manager
        self._param_widgets: dict[str, Any] = {}
        self._gui_btn: QPushButton | None = None
        self._theme_mode: str | None = None
        self._plugin_controls_built: bool = False
        self._load_error_shown: bool = False

        path = str(bridge.get(dsp_prefix, "instances", instance_id, "path"))
        self._plugin_path = path
        file_name = Path(path).stem if path else "Plugin"
        card_title = f"[VST3] {file_name}"

        super().__init__(
            bridge,
            card_title,
            config_prefix=f"instances.{instance_id}",
            dsp_prefix=dsp_prefix,
            description="VST3 Plugin",
            parent=parent,
            enable_config_key=f"instances.{instance_id}.enabled",
        )
        self.setObjectName("VST3Card")

        # ── 1. Base Controls: Blend / Mix Slider ─────────────────────
        self._add_slider(
            "Blend",
            "dry_wet",
            0.0,
            1.0,
            step=0.01,
            suffix="%",
            decimals=2,
            display_as_percent=True,
        )

        # ── 2. Dynamic Plugin Controls (if canonical already cached) ──
        canonical = vst3_manager.get_canonical_plugin(instance_id) if vst3_manager else None
        if canonical is not None:
            self._populate_plugin_controls(canonical)

        self.load_initial_state()
        self.sync_tab_order()

    def _get_saved_parameters(self) -> dict[str, Any]:
        try:
            raw_params = self._bridge.get(self._dsp_prefix, "instances", self.instance_id, "parameters")
        except (KeyError, TypeError):
            return {}
        return dict(raw_params) if isinstance(raw_params, dict) else {}

    def _populate_plugin_controls(self, canonical: Any) -> None:
        """Populate subtitle, dynamic parameters, and native GUI button from canonical plugin."""
        if self._plugin_controls_built or canonical is None:
            return
        self._plugin_controls_built = True

        vendor = getattr(canonical, "manufacturer_name", "Unknown") or "Unknown"
        category = getattr(canonical, "category", "Effect") or "Effect"
        latency = getattr(canonical, "reported_latency_samples", 0) or 0
        sub_text = f"{vendor} • {category}"
        if latency > 0:
            sub_text += f" • {latency} smp latency"
        self.set_description(sub_text)

        self._build_dynamic_parameters(canonical)

        if hasattr(canonical, "show_editor") and self._gui_btn is None:
            file_name = Path(self._plugin_path).stem if self._plugin_path else "Plugin"
            self._gui_btn = QPushButton(" Open Plugin Interface", self._body)
            self._gui_btn.setObjectName("SettingsButton")
            self._gui_btn.setIcon(
                get_icon(
                    "fa5s.window-restore",
                    color=get_theme_color("text_secondary", theme_mode=self._theme_mode),
                )
            )
            self._gui_btn.setIconSize(QSize(13, 13))
            self._gui_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
            self._gui_btn.setAccessibleName(f"Open {file_name} interface")
            self._gui_btn.clicked.connect(self._on_open_gui_clicked)
            self._body_layout.addWidget(self._gui_btn, alignment=Qt.AlignmentFlag.AlignLeft)
            self.exclude_from_arrow_nav(self._gui_btn)

    def set_expanded(self, expanded: bool, animated: bool = True) -> None:
        """Lazily load canonical plugin on first expand so body height includes dynamic controls."""
        if expanded and not self._plugin_controls_built and self._manager is not None and self._plugin_path:
            try:
                target_rate = int(self._bridge.get("audio.target_rate"))
                frame_ms = int(self._bridge.get("audio.frame_ms"))
                frame_samples = max(1, int(round(target_rate * frame_ms / 1000.0)))
                canonical = self._manager.get_or_load_plugin(
                    instance_id=self.instance_id,
                    path=self._plugin_path,
                    channel=0,
                    sample_rate=target_rate,
                    frame_samples=frame_samples,
                    parameter_values=self._get_saved_parameters(),
                )
            except Exception as exc:
                _logger.warning("Failed to lazy-load VST3 plugin %s: %s", self.instance_id, exc)
                if not self._load_error_shown:
                    self._disable_with_warning(f"Failed to load plugin: {exc}")
                    self._load_error_shown = True
            else:
                self._populate_plugin_controls(canonical)
                self.sync_tab_order()

            self._body_layout.activate()
            cw_layout = self._content_wrapper.layout()
            if cw_layout is not None:
                cw_layout.activate()

        super().set_expanded(expanded, animated=animated)

    def sync_tab_order(self) -> None:
        """Configure navigation container for dynamic VST3 sliders and sync card Tab order."""
        for widget in self._param_widgets.values():
            if isinstance(widget, ParamSlider) and not sip.isdeleted(widget):
                widget.set_nav_container(self)
        super().sync_tab_order()

    def _build_dynamic_parameters(self, canonical: Any | None) -> None:
        """Dynamically render all scalar/boolean/choice parameters exposed by the VST3 plugin."""
        if not canonical:
            return

        params = getattr(canonical, "parameters", None)
        if not isinstance(params, dict):
            return

        saved_params = self._get_saved_parameters()

        for p_name, p_obj in params.items():
            if p_name.lower() in ("bypass", "enabled", "dry_wet"):
                continue

            val = saved_params.get(p_name)
            if val is None:
                val = getattr(canonical, p_name, None)
            if val is None:
                val = getattr(p_obj, "raw_value", None)
            if val is None:
                continue

            raw_name = getattr(p_obj, "name", None)
            label = raw_name.strip() if isinstance(raw_name, str) and raw_name.strip() else p_name.replace("_", " ").title()

            raw_valid = getattr(p_obj, "valid_values", None)
            valid_options = [v for v in raw_valid if isinstance(v, str)] if isinstance(raw_valid, (list, tuple)) and raw_valid else []

            if isinstance(val, bool) or bool(getattr(p_obj, "is_boolean", False)) or getattr(p_obj, "type", None) is bool:
                toggle = self._add_toggle_row(
                    label,
                    label_object_name=None,
                    label_style="font-size: 11px; font-weight: 500;",
                )
                toggle.set_checked_no_signal(bool(val))
                toggle.toggled_signal.connect(lambda chk, name=p_name: self._on_dynamic_param_toggle(name, chk))
                self._param_widgets[p_name] = toggle
            elif isinstance(val, str) or valid_options:
                options = list(valid_options) if valid_options else [str(val)]
                if isinstance(val, str) and val not in options:
                    options.insert(0, val)
                combo = self._add_combo_row(
                    label,
                    accessible_name=label,
                    label_width=None,
                    items=[(str(opt), opt) for opt in options],
                )
                _set_combo_value_no_signal(combo, val)
                combo.currentIndexChanged.connect(lambda _idx, name=p_name, cb=combo: self._on_dynamic_param_combo(name, cb))
                self._param_widgets[p_name] = combo
            elif isinstance(val, (int, float)):
                raw_min = getattr(p_obj, "min_value", None)
                raw_max = getattr(p_obj, "max_value", None)
                p_range = getattr(p_obj, "range", None)
                if not isinstance(raw_min, (int, float)) and isinstance(p_range, (list, tuple)) and len(p_range) >= 2:
                    raw_min = p_range[0]
                if not isinstance(raw_max, (int, float)) and isinstance(p_range, (list, tuple)) and len(p_range) >= 2:
                    raw_max = p_range[1]
                min_v = float(raw_min) if isinstance(raw_min, (int, float)) and not isinstance(raw_min, bool) else 0.0
                max_v = float(raw_max) if isinstance(raw_max, (int, float)) and not isinstance(raw_max, bool) else 1.0
                if min_v >= max_v:
                    min_v, max_v = 0.0, 1.0

                raw_step = getattr(p_obj, "step_size", None)
                if not isinstance(raw_step, (int, float)) or isinstance(raw_step, bool) or raw_step <= 0:
                    raw_step = getattr(p_obj, "approximate_step_size", None)
                if (
                    (not isinstance(raw_step, (int, float)) or isinstance(raw_step, bool) or raw_step <= 0)
                    and isinstance(p_range, (list, tuple))
                    and len(p_range) >= 3
                ):
                    raw_step = p_range[2]
                step = (
                    float(raw_step)
                    if isinstance(raw_step, (int, float)) and not isinstance(raw_step, bool) and raw_step > 0
                    else (max_v - min_v) / 100.0
                )
                if step <= 0:
                    step = 0.01

                p_type = getattr(p_obj, "type", None)
                is_int_param = p_type is int or (
                    isinstance(val, int) and not isinstance(val, bool) and step >= 1.0 and step.is_integer()
                )
                if not is_int_param and step >= 1.0 and step.is_integer() and min_v.is_integer() and max_v.is_integer():
                    is_int_param = True
                decimals = 0 if is_int_param else 2

                raw_units = getattr(p_obj, "units", None)
                raw_label = getattr(p_obj, "label", None)
                suffix = ""
                if isinstance(raw_units, str) and raw_units.strip():
                    suffix = raw_units.strip()
                elif isinstance(raw_label, str) and raw_label.strip():
                    suffix = raw_label.strip()

                slider = ParamSlider(
                    label=label,
                    min_val=min_v,
                    max_val=max_v,
                    initial=float(val),
                    step=step,
                    suffix=suffix,
                    decimals=decimals,
                    parent=self._body,
                )
                slider.set_nav_container(self)
                slider.value_changed.connect(lambda v, name=p_name: self._on_dynamic_param_slider(name, v))
                self._body_layout.addWidget(slider)
                self._param_widgets[p_name] = slider

    def _on_dynamic_param_toggle(self, name: str, checked: bool) -> None:
        self._bridge.set(
            f"{self._dsp_prefix}.instances.{self.instance_id}.parameters.{name}",
            checked,
        )

    def _on_dynamic_param_combo(self, name: str, combo: QComboBox) -> None:
        self._bridge.set(
            f"{self._dsp_prefix}.instances.{self.instance_id}.parameters.{name}",
            combo.currentData(),
        )

    def _on_dynamic_param_slider(self, name: str, value: float) -> None:
        self._bridge.set(
            f"{self._dsp_prefix}.instances.{self.instance_id}.parameters.{name}",
            value,
        )

    @staticmethod
    def _sync_widget_value(widget: Any, value: Any) -> None:
        if widget is None or sip.isdeleted(widget) or value is None:
            return
        if isinstance(widget, ToggleSwitch):
            widget.set_checked_no_signal(bool(value))
        elif isinstance(widget, ParamSlider):
            widget.set_value(float(value))
        elif isinstance(widget, QComboBox):
            _set_combo_value_no_signal(widget, value)

    def _on_config_changed(self, path: str, value: Any) -> None:
        super()._on_config_changed(path, value)
        param_prefix = f"{self._config_prefix}.parameters."
        if path.startswith(param_prefix):
            p_name = path[len(param_prefix) :]
            self._sync_widget_value(self._param_widgets.get(p_name), value)

    def _refresh_extra(self) -> None:
        try:
            params = self._bridge.get(self._dsp_prefix, "instances", self.instance_id, "parameters")
        except (KeyError, TypeError):
            return
        if not isinstance(params, dict):
            return
        for p_name, widget in self._param_widgets.items():
            if p_name in params:
                self._sync_widget_value(widget, params[p_name])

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
                val = getattr(canonical, p_name, None)
                self._sync_widget_value(widget, val)

    def update_theme(self, theme_mode: str | None = None) -> None:
        self._theme_mode = theme_mode
        super().update_theme(theme_mode)
        if self._gui_btn is not None and not sip.isdeleted(self._gui_btn):
            self._gui_btn.setIcon(
                get_icon(
                    "fa5s.window-restore",
                    color=get_theme_color("text_secondary", theme_mode=theme_mode),
                )
            )
