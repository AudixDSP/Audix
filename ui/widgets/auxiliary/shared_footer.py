"""Shared footer controls for Auxiliary Inputs panel."""
from __future__ import annotations

from typing import Any

from PyQt6.QtWidgets import (
    QCheckBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLayout,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from core.background_audio import BackgroundAudioController
from ui.accessibility import FocusContainerMixin
from ui.config_bridge import ConfigBridge
from ui.widgets.param_slider import ParamSlider
from ui.widgets.toggle_switch import ToggleSwitch
from utils.logger import get_logger

_logger = get_logger(__name__)


class AuxiliaryFooter(QWidget, FocusContainerMixin):
    """Always-visible footer with per-source controls, master mix, bus routing, and auto-ducking."""

    def __init__(
        self,
        bridge: ConfigBridge,
        controller: BackgroundAudioController,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._bridge = bridge
        self._controller = controller
        self._bus_checkboxes: dict[str, QCheckBox] = {}
        self._bus_checkboxes_layout: QLayout | None = None

        self._setup_ui()

        self._bridge.config_changed.connect(self._on_config_changed)
        self._refresh_bus_routing_checkboxes()

    def _setup_ui(self) -> None:
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        card = QFrame()
        card.setObjectName("FilterCard")
        card_layout = QVBoxLayout(card)
        card_layout.setContentsMargins(18, 12, 18, 12)
        card_layout.setSpacing(10)

        # ── 1. Top Section: Sources + Mix + Monitor + Routing ──────────
        top_row = QHBoxLayout()
        top_row.setSpacing(14)

        # 1a. Media Player Source Column (Toggle + Volume)
        media_col = QVBoxLayout()
        media_col.setSpacing(4)
        media_header = QHBoxLayout()
        media_header.setSpacing(6)
        media_lbl = QLabel("MEDIA PLAYER")
        media_lbl.setObjectName("SectionHeaderLabel")
        media_header.addWidget(media_lbl)
        media_header.addStretch()

        is_media_enabled = bool(self._bridge.get("background_audio", "media_player", "enabled"))
        self._media_toggle = ToggleSwitch(checked=is_media_enabled)
        self._media_toggle.setAccessibleName("Media Player")
        self._media_toggle.toggled_signal.connect(self._on_media_enabled_toggled)
        media_header.addWidget(self._media_toggle)
        media_col.addLayout(media_header)

        media_vol = float(self._bridge.get("background_audio", "media_player", "volume"))
        self._media_vol_slider = ParamSlider(
            "Media Vol",
            0.0,
            2.0,
            media_vol,
            step=0.01,
            suffix="%",
            decimals=2,
            display_as_percent=True,
        )
        self._media_vol_slider.setAccessibleName("Media Volume")
        self._media_vol_slider.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        self._media_vol_slider.setEnabled(is_media_enabled)
        self._media_vol_slider.value_changed.connect(
            lambda v: self._bridge.set("background_audio.media_player.volume", v)
        )
        self._media_toggle.toggled_signal.connect(self._media_vol_slider.setEnabled)
        media_col.addWidget(self._media_vol_slider)
        top_row.addLayout(media_col)

        # 1b. App Audio Source Column (Toggle + Volume)
        app_col = QVBoxLayout()
        app_col.setSpacing(4)
        app_header = QHBoxLayout()
        app_header.setSpacing(6)
        app_lbl = QLabel("APP AUDIO")
        app_lbl.setObjectName("SectionHeaderLabel")
        app_header.addWidget(app_lbl)
        app_header.addStretch()

        is_app_enabled = bool(self._bridge.get("background_audio", "app_audio", "enabled"))
        self._app_toggle = ToggleSwitch(checked=is_app_enabled)
        self._app_toggle.setAccessibleName("App Audio")
        self._app_toggle.setEnabled(self._controller.app_source.is_supported)
        self._app_toggle.toggled_signal.connect(self._on_app_enabled_toggled)
        app_header.addWidget(self._app_toggle)
        app_col.addLayout(app_header)

        app_vol = float(self._bridge.get("background_audio", "app_audio", "volume"))
        self._app_vol_slider = ParamSlider(
            "App Vol",
            0.0,
            2.0,
            app_vol,
            step=0.01,
            suffix="%",
            decimals=2,
            display_as_percent=True,
        )
        self._app_vol_slider.setAccessibleName("App Volume")
        self._app_vol_slider.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        self._app_vol_slider.setEnabled(is_app_enabled and self._controller.app_source.is_supported)
        self._app_vol_slider.value_changed.connect(
            lambda v: self._bridge.set("background_audio.app_audio.volume", v)
        )
        self._app_toggle.toggled_signal.connect(self._app_vol_slider.setEnabled)
        app_col.addWidget(self._app_vol_slider)
        top_row.addLayout(app_col)

        # 1c. Stream Mix Master Volume Column
        mix_col = QVBoxLayout()
        mix_col.setSpacing(4)
        mix_header = QHBoxLayout()
        mix_header.setSpacing(6)
        mix_lbl = QLabel("STREAM MIX")
        mix_lbl.setObjectName("SectionHeaderLabel")
        mix_header.addWidget(mix_lbl)
        mix_header.addStretch()
        mix_col.addLayout(mix_header)

        vol_min = float(self._bridge.get("background_audio", "volume_min"))
        vol_max = float(self._bridge.get("background_audio", "volume_max"))
        vol_step = float(self._bridge.get("background_audio", "volume_step"))
        self._vol_slider = ParamSlider(
            "Mix Vol",
            vol_min,
            vol_max,
            float(self._bridge.get("background_audio", "volume")),
            step=vol_step,
            suffix="%",
            decimals=2,
            display_as_percent=True,
        )
        self._vol_slider.setAccessibleName("Mix Volume")
        self._vol_slider.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        self._vol_slider.value_changed.connect(
            lambda v: self._bridge.set("background_audio.volume", v)
        )
        mix_col.addWidget(self._vol_slider)
        top_row.addLayout(mix_col)

        # 1d. Local Media Monitor Column (Toggle + Volume)
        mon_col = QVBoxLayout()
        mon_col.setSpacing(4)
        mon_header = QHBoxLayout()
        mon_header.setSpacing(8)
        mon_lbl = QLabel("LOCAL MONITOR")
        mon_lbl.setObjectName("SectionHeaderLabel")
        mon_header.addWidget(mon_lbl)
        mon_header.addStretch()

        is_mon_enabled = bool(self._bridge.get("background_audio", "monitor_enabled"))
        self._monitor_toggle = ToggleSwitch(checked=is_mon_enabled)
        self._monitor_toggle.setAccessibleName("Monitor")
        self._monitor_toggle.toggled_signal.connect(self._on_monitor_toggled)
        mon_header.addWidget(self._monitor_toggle)
        mon_col.addLayout(mon_header)

        mon_vol = float(self._bridge.get("background_audio", "monitor_volume"))
        mon_min = float(self._bridge.get("background_audio", "monitor_volume_min"))
        mon_max = float(self._bridge.get("background_audio", "monitor_volume_max"))
        mon_step = float(self._bridge.get("background_audio", "monitor_volume_step"))
        self._monitor_vol_slider = ParamSlider(
            "Monitor Vol",
            mon_min,
            mon_max,
            mon_vol,
            step=mon_step,
            suffix="%",
            decimals=2,
            display_as_percent=True,
        )
        self._monitor_vol_slider.setAccessibleName("Monitor Volume")
        self._monitor_vol_slider.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        self._monitor_vol_slider.setEnabled(is_mon_enabled)
        self._monitor_vol_slider.value_changed.connect(
            lambda v: self._bridge.set("background_audio.monitor_volume", v)
        )
        self._monitor_toggle.toggled_signal.connect(self._monitor_vol_slider.setEnabled)
        mon_col.addWidget(self._monitor_vol_slider)
        top_row.addLayout(mon_col)

        # 1e. Bus Routing Selector
        routing_col = QVBoxLayout()
        routing_col.setSpacing(4)
        routing_header = QHBoxLayout()
        routing_header.setSpacing(6)
        routing_lbl = QLabel("BUS ROUTING")
        routing_lbl.setObjectName("SectionHeaderLabel")
        routing_header.addWidget(routing_lbl)
        routing_header.addStretch()
        routing_col.addLayout(routing_header)

        self._bus_checkboxes_container = QWidget()
        self._bus_checkboxes_container.setStyleSheet(
            """
            QCheckBox#BusRoutingCheckBox {
                font-size: 11px;
                font-weight: 500;
                spacing: 5px;
                padding: 1px 2px;
            }
            QCheckBox#BusRoutingCheckBox::indicator {
                width: 14px;
                height: 14px;
            }
            """
        )
        self._bus_checkboxes_layout = QHBoxLayout(self._bus_checkboxes_container)
        self._bus_checkboxes_layout.setContentsMargins(0, 4, 0, 4)
        self._bus_checkboxes_layout.setSpacing(8)
        self._bus_checkboxes: dict[str, QCheckBox] = {}
        routing_col.addWidget(self._bus_checkboxes_container)
        routing_col.addStretch()
        top_row.addLayout(routing_col)

        card_layout.addLayout(top_row)

        # Divider line
        divider = QFrame()
        divider.setFrameShape(QFrame.Shape.HLine)
        divider.setObjectName("SectionDivider")
        card_layout.addWidget(divider)

        # ── 2. Bottom Section: Auto-Ducking ───────────────────────────
        duck_row = QHBoxLayout()
        duck_row.setSpacing(14)

        duck_header = QHBoxLayout()
        duck_header.setSpacing(8)
        duck_lbl = QLabel("AUTO-DUCKING")
        duck_lbl.setObjectName("SectionHeaderLabel")
        duck_header.addWidget(duck_lbl)

        is_duck_enabled = bool(self._bridge.get("background_audio", "ducking", "enabled"))
        self._duck_toggle = ToggleSwitch(checked=is_duck_enabled)
        self._duck_toggle.setAccessibleName("Auto-Ducking")
        self._duck_toggle.toggled_signal.connect(self._on_duck_toggled)
        duck_header.addWidget(self._duck_toggle)
        duck_row.addLayout(duck_header)

        duck_threshold = float(self._bridge.get("background_audio", "ducking", "threshold_db"))
        self._duck_threshold_slider = ParamSlider(
            "Threshold",
            -60.0,
            -10.0,
            duck_threshold,
            step=0.5,
            suffix=" dB",
            decimals=1,
        )
        self._duck_threshold_slider.setAccessibleName("Ducking Threshold")
        self._duck_threshold_slider.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._duck_threshold_slider.setEnabled(is_duck_enabled)
        self._duck_threshold_slider.value_changed.connect(
            lambda v: self._bridge.set("background_audio.ducking.threshold_db", v)
        )
        duck_row.addWidget(self._duck_threshold_slider, stretch=1)

        duck_attenuation = float(self._bridge.get("background_audio", "ducking", "attenuation_db"))
        self._duck_attenuation_slider = ParamSlider(
            "Reduction",
            0.0,
            30.0,
            duck_attenuation,
            step=0.5,
            suffix=" dB",
            decimals=1,
        )
        self._duck_attenuation_slider.setAccessibleName("Ducking Reduction")
        self._duck_attenuation_slider.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._duck_attenuation_slider.setEnabled(is_duck_enabled)
        self._duck_attenuation_slider.value_changed.connect(
            lambda v: self._bridge.set("background_audio.ducking.attenuation_db", v)
        )
        duck_row.addWidget(self._duck_attenuation_slider, stretch=1)

        card_layout.addLayout(duck_row)
        main_layout.addWidget(card)

        self.set_focus_root_layout(main_layout)
        self._sync_footer_focus()

    def _sync_footer_focus(self) -> None:
        """Chain Tab order across all footer controls."""
        self.sync_dynamic_focus_chain(
            self._media_toggle,
            self._media_vol_slider.slider_widget,
            self._app_toggle,
            self._app_vol_slider.slider_widget,
            self._vol_slider.slider_widget,
            self._monitor_toggle,
            self._monitor_vol_slider.slider_widget,
            list(self._bus_checkboxes.values()),
            self._duck_toggle,
            self._duck_threshold_slider.slider_widget,
            self._duck_attenuation_slider.slider_widget,
        )

    # -- User Interactions -------------------------------------------------

    def _on_media_enabled_toggled(self, checked: bool) -> None:
        self._bridge.set("background_audio.media_player.enabled", checked)

    def _on_app_enabled_toggled(self, checked: bool) -> None:
        self._bridge.set("background_audio.app_audio.enabled", checked)

    def _on_monitor_toggled(self, checked: bool) -> None:
        self._bridge.set("background_audio.monitor_enabled", checked)

    def _on_duck_toggled(self, checked: bool) -> None:
        self._bridge.set("background_audio.ducking.enabled", checked)
        self._duck_threshold_slider.setEnabled(checked)
        self._duck_attenuation_slider.setEnabled(checked)
        self._controller.set_ducking_enabled(checked)

    def _on_bus_routing_toggled(self, bus_id: str, checked: bool) -> None:
        selected = [b_id for b_id, cb in self._bus_checkboxes.items() if cb.isChecked()]
        self._bridge.set("background_audio.target_buses", selected)

    # -- Configuration Synchronization -------------------------------------

    def _refresh_bus_routing_checkboxes(self) -> None:
        """Dynamically populate target bus checkboxes based on registered buses."""
        if self._bus_checkboxes_layout is None:
            return
        while self._bus_checkboxes_layout.count() > 0:
            item = self._bus_checkboxes_layout.takeAt(0)
            w = item.widget()
            if w:
                w.deleteLater()
        self._bus_checkboxes.clear()

        buses = self._bridge.get_buses()
        target_buses = self._controller.target_buses
        if target_buses is None:
            target_buses = []

        for bus_id, bus_info in buses.items():
            name = bus_info.get("name", bus_id)
            cb = QCheckBox(name)
            cb.setObjectName("BusRoutingCheckBox")
            cb.setAccessibleName(name)
            cb.setChecked(bus_id in target_buses)
            cb.toggled.connect(lambda checked, b=bus_id: self._on_bus_routing_toggled(b, checked))
            self._bus_checkboxes[bus_id] = cb
            self._bus_checkboxes_layout.addWidget(cb)
        self._bus_checkboxes_layout.addStretch(1)
        self._sync_footer_focus()

    def _on_config_changed(self, path: str, value: Any) -> None:
        if path in ("bus.added", "bus.deleted") or (path.startswith("buses.") and path.endswith(".name")):
            self._refresh_bus_routing_checkboxes()
        elif path == "background_audio.media_player.enabled":
            checked = bool(value)
            self._media_toggle.set_checked_no_signal(checked)
            self._media_vol_slider.setEnabled(checked)
        elif path == "background_audio.media_player.volume":
            self._media_vol_slider.set_value(float(value))
        elif path == "background_audio.app_audio.enabled":
            checked = bool(value)
            self._app_toggle.set_checked_no_signal(checked)
            self._app_vol_slider.setEnabled(checked and self._controller.app_source.is_supported)
        elif path == "background_audio.app_audio.volume":
            self._app_vol_slider.set_value(float(value))
        elif path == "background_audio.volume":
            self._vol_slider.set_value(float(value))
            self._controller.set_volume(float(value))
        elif path == "background_audio.monitor_volume":
            self._monitor_vol_slider.set_value(float(value))
            self._controller.set_monitor_volume(float(value))
        elif path == "background_audio.monitor_enabled":
            checked = bool(value)
            self._monitor_toggle.set_checked_no_signal(checked)
            self._monitor_vol_slider.setEnabled(checked)
            self._controller.set_monitor_enabled(checked)
        elif path == "background_audio.ducking.enabled":
            checked = bool(value)
            self._duck_toggle.set_checked_no_signal(checked)
            self._duck_threshold_slider.setEnabled(checked)
            self._duck_attenuation_slider.setEnabled(checked)
            self._controller.set_ducking_enabled(checked)
        elif path == "background_audio.ducking.threshold_db":
            val = float(value)
            self._duck_threshold_slider.set_value(val)
            self._controller.set_ducking_threshold(val)
        elif path == "background_audio.ducking.attenuation_db":
            val = float(value)
            self._duck_attenuation_slider.set_value(val)
            self._controller.set_ducking_attenuation(val)
        elif path == "background_audio.target_buses":
            targets = list(value) if isinstance(value, list) else []
            for b_id, cb in self._bus_checkboxes.items():
                cb.blockSignals(True)
                cb.setChecked(b_id in targets)
                cb.blockSignals(False)
        elif path == "":
            self._refresh_bus_routing_checkboxes()
            try:
                bg = value["background_audio"]
                if "media_player" in bg and isinstance(bg["media_player"], dict):
                    mp = bg["media_player"]
                    if "enabled" in mp:
                        mp_en = bool(mp["enabled"])
                        self._media_toggle.set_checked_no_signal(mp_en)
                        self._media_vol_slider.setEnabled(mp_en)
                    if "volume" in mp:
                        self._media_vol_slider.set_value(float(mp["volume"]))
                if "app_audio" in bg and isinstance(bg["app_audio"], dict):
                    aa = bg["app_audio"]
                    if "enabled" in aa:
                        aa_en = bool(aa["enabled"])
                        self._app_toggle.set_checked_no_signal(aa_en)
                        self._app_vol_slider.setEnabled(aa_en and self._controller.app_source.is_supported)
                    if "volume" in aa:
                        self._app_vol_slider.set_value(float(aa["volume"]))
                if "target_buses" in bg and isinstance(bg["target_buses"], list):
                    targets = list(bg["target_buses"])
                    for b_id, cb in self._bus_checkboxes.items():
                        cb.blockSignals(True)
                        cb.setChecked(b_id in targets)
                        cb.blockSignals(False)
                if "volume" in bg:
                    vol = float(bg["volume"])
                    self._vol_slider.set_value(vol)
                    self._controller.set_volume(vol)
                if "monitor_volume" in bg:
                    mvol = float(bg["monitor_volume"])
                    self._monitor_vol_slider.set_value(mvol)
                    self._controller.set_monitor_volume(mvol)
                if "monitor_enabled" in bg:
                    menabled = bool(bg["monitor_enabled"])
                    self._monitor_toggle.set_checked_no_signal(menabled)
                    self._monitor_vol_slider.setEnabled(menabled)
                    self._controller.set_monitor_enabled(menabled)
                if "ducking" in bg and isinstance(bg["ducking"], dict):
                    duck = bg["ducking"]
                    if "enabled" in duck:
                        d_enabled = bool(duck["enabled"])
                        self._duck_toggle.set_checked_no_signal(d_enabled)
                        self._duck_threshold_slider.setEnabled(d_enabled)
                        self._duck_attenuation_slider.setEnabled(d_enabled)
                        self._controller.set_ducking_enabled(d_enabled)
                    if "threshold_db" in duck:
                        d_thresh = float(duck["threshold_db"])
                        self._duck_threshold_slider.set_value(d_thresh)
                        self._controller.set_ducking_threshold(d_thresh)
                    if "attenuation_db" in duck:
                        d_atten = float(duck["attenuation_db"])
                        self._duck_attenuation_slider.set_value(d_atten)
                        self._controller.set_ducking_attenuation(d_atten)
            except (KeyError, TypeError) as exc:
                _logger.debug("Config error restoring ducking config: %s", exc)

    def update_theme(self, theme_mode: str | None = None) -> None:
        """Theme update notification hook."""
        pass
