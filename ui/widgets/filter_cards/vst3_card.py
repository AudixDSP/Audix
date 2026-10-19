"""VST3 Plugin Rack card for the main DSP Core view (Windows 11-style accordion)."""
from __future__ import annotations

from typing import Any, Callable

import qtawesome as qta
from PyQt6.QtCore import QSize, Qt
from PyQt6.QtGui import QCursor
from PyQt6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QSizePolicy, QVBoxLayout, QWidget

from core.vst3_manager import VST3Manager
from ui.config_bridge import ConfigBridge
from ui.theme import get_icon, get_theme_color
from ui.widgets.base_filter_card import BaseFilterCard
from ui.widgets.param_slider import ParamSlider


class VST3HostCard(BaseFilterCard):
    """Main DSP Core card for VST3 effects rack: Master Bypass, active count, and fast navigation."""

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

        # ── Status and Summary Row in Card Body ───────────────────────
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

        # ── Master Dry / Wet Slider + Manage Button Row ───────────────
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

        self._manage_btn = QPushButton(" Manage VST3 Rack", self._body)
        self._open_btn = self._manage_btn
        self._manage_btn.setObjectName("SettingsButton")
        self._manage_btn.setIcon(get_icon("fa5s.cog", color=get_theme_color("text_muted")))
        self._manage_btn.setIconSize(QSize(13, 13))
        self._manage_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self._manage_btn.setAccessibleName("Manage VST3 rack")
        self._manage_btn.clicked.connect(self._navigate_to_vst3_rack)
        slider_row.addWidget(self._manage_btn)

        self._body_layout.addLayout(slider_row)

        self.exclude_from_arrow_nav(self._manage_btn)
        self.sync_tab_order()

        # Manager change subscriptions
        if self._vst3_manager:
            self._vst3_manager.subscribe_changes(self._on_manager_changed)

        self._refresh_status()

    def set_vst3_manager(
        self,
        vst3_manager: VST3Manager | None,
        on_open_vst3: Callable[[], None] | None = None,
    ) -> None:
        """Update or inject the VST3Manager reference post-construction."""
        if self._vst3_manager and self._vst3_manager is not vst3_manager:
            self._vst3_manager.unsubscribe_changes(self._on_manager_changed)
        self._vst3_manager = vst3_manager
        if on_open_vst3 is not None:
            self._on_open_vst3 = on_open_vst3
        if self._vst3_manager:
            self._vst3_manager.subscribe_changes(self._on_manager_changed)
        self._refresh_status()

    def _on_toggle(self, enabled: bool) -> None:
        """Handle master enable/bypass toggle."""
        super()._on_toggle(enabled)
        if self._vst3_manager:
            self._vst3_manager.set_master_enabled(enabled)
        self._refresh_status()

    def _on_dry_wet_changed(self, value: float) -> None:
        self._set("vst3.dry_wet", value)
        if self._vst3_manager:
            self._vst3_manager.set_master_dry_wet(value)

    def _on_manager_changed(self) -> None:
        self._refresh_status()

    def _refresh_status(self) -> None:
        """Update the visual status badge, plugin count, and icon."""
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
        """Refresh status colors and icons on theme change."""
        super().update_theme(theme_mode)
        self._refresh_status()
        if hasattr(self, "_manage_btn"):
            self._manage_btn.setIcon(get_icon("fa5s.cog", color=get_theme_color("text_muted", theme_mode=theme_mode)))

    def _navigate_to_vst3_rack(self) -> None:
        """Switch directly to the VST3 Host page in the sidebar and stack."""
        if self._on_open_vst3:
            self._on_open_vst3()
            return

        # Fallback: navigate via top-level window sidebar if available
        win = self.window()
        if hasattr(win, "_sidebar") and hasattr(win._sidebar, "select_page"):
            win._sidebar.select_page(1)
        elif hasattr(win, "_stack") and hasattr(win._stack, "slide_to_index"):
            win._stack.slide_to_index(1)

    def _refresh_extra(self) -> None:
        self._refresh_status()

    def _on_config_changed(self, path: str, value: Any) -> None:
        super()._on_config_changed(path, value)
        if path in (self._path("vst3.enabled"), self._path("vst3.dry_wet"), self._path("vst3")):
            self._refresh_status()

    def closeEvent(self, event) -> None:
        if self._vst3_manager:
            self._vst3_manager.unsubscribe_changes(self._on_manager_changed)
        super().closeEvent(event)

