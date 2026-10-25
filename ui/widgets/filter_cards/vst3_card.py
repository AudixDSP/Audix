"""VST3 individual plugin card and legacy rack host card for DSP Core."""
from __future__ import annotations

from typing import Any, Callable

import qtawesome as qta
from PyQt6.QtCore import QSize, Qt
from PyQt6.QtGui import QCursor
from PyQt6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from core.vst3_manager import VST3Item, VST3Manager
from ui.accessibility import announce
from ui.config_bridge import ConfigBridge
from ui.theme import get_icon, get_theme_color
from ui.widgets.base_filter_card import BaseFilterCard
from ui.widgets.param_slider import ParamSlider
from ui.widgets.toggle_switch import ToggleSwitch


class VST3PluginCard(BaseFilterCard):
    """Accordion card for an individual VST3 plugin loaded in the DSP Core signal chain.

    Complies with DSP Core visual language:
    - Header: Chevron, #X badge, [VST3] Title + Vendor/Category subtitle, Up/Down, Trash, Enable/Bypass.
    - Expanded Body: Blend slider, inline dynamic parameters (no popup dialog), and Open Native GUI button.
    """

    def __init__(
        self,
        bridge: ConfigBridge,
        item: VST3Item,
        manager: VST3Manager,
        dsp_prefix: str,
        parent: QWidget | None = None,
        initially_expanded: bool = False,
    ) -> None:
        self.item = item
        self._manager = manager
        self._param_widgets: dict[str, Any] = {}
        self._gui_btn: QPushButton | None = None

        sub_text = f"{item.vendor} • {item.category}"
        if item.latency_samples > 0:
            sub_text += f" • {item.latency_samples} smp latency"

        super().__init__(
            bridge,
            f"[VST3] {item.name}",
            config_prefix="",
            dsp_prefix=dsp_prefix,
            description=sub_text,
            parent=parent,
            initially_expanded=initially_expanded,
            enable_config_key=None,
        )

        # Disconnect base toggle handler and re-bind to per-plugin toggle
        self._toggle.toggled_signal.disconnect()
        self._toggle.set_checked_no_signal(item.enabled)
        self._toggle.toggled_signal.connect(self._on_plugin_toggle)

        # ── 1. Base Controls: Blend / Mix Slider ─────────────────────
        self._dry_wet_slider = ParamSlider(
            "Blend",
            0.0,
            1.0,
            default=item.dry_wet,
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
        self._build_dynamic_parameters()

        # ── 3. Action Button: Open Plugin Native GUI ─────────────────
        if item.has_editor:
            self._gui_btn = QPushButton(" Open Plugin Interface", self._body)
            self._gui_btn.setObjectName("SettingsButton")
            self._gui_btn.setIcon(get_icon("fa5s.window-restore"))
            self._gui_btn.setIconSize(QSize(13, 13))
            self._gui_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
            self._gui_btn.setAccessibleName(f"Open {item.name} interface")
            self._gui_btn.clicked.connect(self._on_open_gui_clicked)
            self._body_layout.addWidget(self._gui_btn, alignment=Qt.AlignmentFlag.AlignLeft)
            self.exclude_from_arrow_nav(self._gui_btn)

        self.sync_tab_order()

    @property
    def plugin_item_id(self) -> str:
        return self.item.item_id

    def _build_dynamic_parameters(self) -> None:
        """Dynamically render all parameters of the underlying plugin directly into the card body."""
        parameters = getattr(self.item.plugin, "parameters", {}) if self.item.plugin else {}
        if not parameters:
            empty_lbl = QLabel("No adjustable parameters", self._body)
            empty_lbl.setObjectName("CardStatusLabel")
            empty_lbl.setStyleSheet("font-size: 11px; font-style: italic; color: #8b949e;")
            self._body_layout.addWidget(empty_lbl)
            return

        params_container = QWidget(self._body)
        params_container.setObjectName("VST3ParamsContainer")
        params_layout = QVBoxLayout(params_container)
        params_layout.setContentsMargins(0, 4, 0, 4)
        params_layout.setSpacing(6)

        for p_key, param in parameters.items():
            p_name = getattr(param, "name", p_key) or p_key
            python_name = getattr(param, "python_name", p_key)
            p_type = getattr(param, "type", float)
            current_val = getattr(self.item.plugin, python_name, None)

            if p_type is bool:
                row = QHBoxLayout()
                lbl = QLabel(p_name, params_container)
                lbl.setObjectName("CardFieldLabel")
                row.addWidget(lbl)
                row.addStretch(1)

                sw = ToggleSwitch(checked=bool(current_val), parent=params_container)
                sw.setAccessibleName(p_name)
                sw.toggled_signal.connect(
                    lambda chk, pn=python_name: self._on_bool_param_changed(pn, chk)
                )
                row.addWidget(sw)
                params_layout.addLayout(row)
                self._param_widgets[python_name] = sw
            else:
                min_v = float(getattr(param, "min_value", 0.0))
                max_v = float(getattr(param, "max_value", 1.0))
                step_v = float(getattr(param, "step_size", 0.01) or 0.01)
                units = getattr(param, "units", "") or ""

                if step_v >= 1.0:
                    decimals = 0
                elif step_v >= 0.1:
                    decimals = 1
                else:
                    decimals = 2

                init_v = float(current_val if current_val is not None else min_v)
                slider = ParamSlider(
                    label=p_name,
                    min_val=min_v,
                    max_val=max_v,
                    default=init_v,
                    step=step_v,
                    suffix=f" {units}" if units else "",
                    decimals=decimals,
                    parent=params_container,
                )
                slider.value_changed.connect(
                    lambda v, pn=python_name: self._on_float_param_changed(pn, v)
                )
                params_layout.addWidget(slider)
                self._sliders[python_name] = slider
                self._param_widgets[python_name] = slider

        self._body_layout.addWidget(params_container)

    def _on_plugin_toggle(self, enabled: bool) -> None:
        """Handle per-plugin enable/bypass toggle."""
        self._manager.set_plugin_enabled(self.item.item_id, enabled)
        if enabled:
            self._manager.set_master_enabled(True)
            self._bridge.set(f"{self._dsp_prefix}.vst3.enabled", True)
        announce(f"{self.item.name} {'enabled' if enabled else 'bypassed'}", self._toggle)

    def _on_dry_wet_changed(self, value: float) -> None:
        self._manager.set_plugin_dry_wet(self.item.item_id, value)

    def _on_bool_param_changed(self, param_name: str, value: bool) -> None:
        self._manager.set_plugin_parameter(self.item.item_id, param_name, bool(value))

    def _on_float_param_changed(self, param_name: str, value: float) -> None:
        self._manager.set_plugin_parameter(self.item.item_id, param_name, float(value))

    def _on_open_gui_clicked(self) -> None:
        self._manager.open_plugin_editor(self.item.item_id)

    def update_from_item(self, item: VST3Item) -> None:
        """Refresh controls when plugin parameters or states change externally."""
        self.item = item
        self._toggle.set_checked_no_signal(item.enabled)
        self._dry_wet_slider.set_value(item.dry_wet)
        if item.plugin:
            for p_name, widget in self._param_widgets.items():
                val = getattr(item.plugin, p_name, None)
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


class VST3HostCard(BaseFilterCard):
    """Legacy VST3 effects rack card retained for backward compatibility."""

    def __init__(
        self,
        bridge: ConfigBridge,
        dsp_prefix: str,
        parent: QWidget | None = None,
        vst3_manager: VST3Manager | None = None,
        on_open_vst3: Callable[[], None] | None = None,
        initially_expanded: bool = False,
    ) -> None:
        self._vst3_manager = vst3_manager
        self._on_open_vst3 = on_open_vst3

        super().__init__(
            bridge,
            "VST3 Effects Rack",
            "vst3",
            dsp_prefix=dsp_prefix,
            description="Custom plugin effects",
            parent=parent,
            initially_expanded=initially_expanded,
            enable_config_key="vst3.enabled",
        )

        status_box = QHBoxLayout()
        status_box.setSpacing(8)

        self._status_icon = QLabel()
        self._status_icon.setFixedSize(16, 16)
        status_box.addWidget(self._status_icon)

        self._status_label = QLabel()
        self._status_label.setStyleSheet("font-size: 12px; font-weight: 600;")
        status_box.addWidget(self._status_label)
        status_box.addStretch()

        self._body_layout.addLayout(status_box)

        slider_row = QHBoxLayout()
        slider_row.setContentsMargins(0, 0, 0, 0)
        slider_row.setSpacing(8)

        self._dry_wet_slider = ParamSlider(
            "Blend",
            0.0,
            1.0,
            default=1.0,
            step=0.01,
            suffix="%",
            decimals=2,
            parent=self._body,
            display_as_percent=True,
        )
        self._dry_wet_slider.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._dry_wet_slider.value_changed.connect(self._on_dry_wet_changed)
        slider_row.addWidget(self._dry_wet_slider, stretch=1)
        self._sliders["dry_wet"] = self._dry_wet_slider

        self._body_layout.addLayout(slider_row)

        if self._vst3_manager:
            self._vst3_manager.subscribe_changes(self._on_manager_changed)

        self._refresh_status()

    def set_vst3_manager(
        self,
        vst3_manager: VST3Manager | None,
        on_open_vst3: Callable[[], None] | None = None,
    ) -> None:
        if self._vst3_manager and self._vst3_manager is not vst3_manager:
            self._vst3_manager.unsubscribe_changes(self._on_manager_changed)
        self._vst3_manager = vst3_manager
        if on_open_vst3 is not None:
            self._on_open_vst3 = on_open_vst3
        if self._vst3_manager:
            self._vst3_manager.subscribe_changes(self._on_manager_changed)
        self._refresh_status()

    def _on_toggle(self, enabled: bool) -> None:
        super()._on_toggle(enabled)
        self._refresh_status()

    def _on_dry_wet_changed(self, value: float) -> None:
        self._set("vst3.dry_wet", value)

    def _on_manager_changed(self) -> None:
        self._refresh_status()

    def _refresh_status(self) -> None:
        master_enabled = bool(self._get("vst3.enabled", default=False))
        if self._vst3_manager:
            master_enabled = self._vst3_manager.master_enabled
            items = self._vst3_manager.items
            total = len(items)
            active = len([p for p in items if p.enabled])
        else:
            total = 0
            active = 0

        self._toggle.set_checked_no_signal(master_enabled)
        initial_dw = float(self._get("vst3.dry_wet", default=1.0) or 1.0)
        self._dry_wet_slider.set_value(initial_dw)

        muted_col = get_theme_color("text_muted")
        if not master_enabled:
            self._status_icon.setPixmap(get_icon("fa5s.pause-circle", color=muted_col).pixmap(14, 14))
            self._status_label.setText(f"Bypassed ({total} plugin{'s' if total != 1 else ''} loaded)")
            self._status_label.setStyleSheet(f"color: {muted_col}; font-size: 12px; font-weight: 600;")
        elif total == 0:
            self._status_icon.setPixmap(get_icon("fa5s.circle", color=muted_col).pixmap(12, 12))
            self._status_label.setText("No plugins loaded in rack")
            self._status_label.setStyleSheet(f"color: {muted_col}; font-size: 12px; font-weight: 600;")
        else:
            self._status_icon.setPixmap(qta.icon("fa5s.check-circle", color="#2ea043").pixmap(14, 14))
            self._status_label.setText(f"Active ({active} of {total} plugin{'s' if total != 1 else ''} processing)")
            self._status_label.setStyleSheet("color: #2ea043; font-size: 12px; font-weight: 600;")

    def update_theme(self, theme_mode: str | None = None) -> None:
        super().update_theme(theme_mode)
        self._refresh_status()

    def _on_config_changed(self, path: str, value: Any) -> None:
        super()._on_config_changed(path, value)
        if path in (self._path("vst3.enabled"), self._path("vst3.dry_wet"), self._path("vst3")):
            self._refresh_status()

    def closeEvent(self, event) -> None:
        if self._vst3_manager:
            self._vst3_manager.unsubscribe_changes(self._on_manager_changed)
        super().closeEvent(event)
