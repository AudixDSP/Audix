"""Shared footer controls for Auxiliary Inputs panel."""

from __future__ import annotations

from typing import Any

from PyQt6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from core.auxiliary import BackgroundAudioController
from ui.accessibility import FocusContainerMixin, sync_tab_order
from ui.config_bridge import ConfigBridge
from ui.widgets.param_slider import ParamSlider
from ui.widgets.toggle_switch import ToggleSwitch
from utils.logger import get_logger

_logger = get_logger(__name__)


class AuxiliaryFooter(QWidget, FocusContainerMixin):
    """Always-visible footer hosting shared auto-ducking controls."""

    def __init__(
        self,
        bridge: ConfigBridge,
        controller: BackgroundAudioController,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._bridge = bridge
        self._controller = controller

        self._setup_ui()
        self._bridge.config_changed.connect(self._on_config_changed)

    def _setup_ui(self) -> None:
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        card = QFrame()
        card.setObjectName("FilterCard")
        card_layout = QVBoxLayout(card)
        card_layout.setContentsMargins(18, 12, 18, 12)
        card_layout.setSpacing(10)

        # ── Auto-Ducking (Shared across all auxiliary sources) ────────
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
        self._duck_threshold_slider.value_changed.connect(lambda v: self._bridge.set("background_audio.ducking.threshold_db", v))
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
        self._duck_attenuation_slider.value_changed.connect(lambda v: self._bridge.set("background_audio.ducking.attenuation_db", v))
        duck_row.addWidget(self._duck_attenuation_slider, stretch=1)

        card_layout.addLayout(duck_row)
        main_layout.addWidget(card)

        self.set_focus_root_layout(main_layout)
        self._sync_footer_focus()

    def _sync_footer_focus(self) -> None:
        """Chain Tab order across all footer controls."""
        sync_tab_order(
            self._duck_toggle,
            self._duck_threshold_slider.slider_widget,
            self._duck_attenuation_slider.slider_widget,
        )

    # -- User Interactions -------------------------------------------------

    def _on_duck_toggled(self, checked: bool) -> None:
        self._bridge.set("background_audio.ducking.enabled", checked)
        self._duck_threshold_slider.setEnabled(checked)
        self._duck_attenuation_slider.setEnabled(checked)
        self._sync_footer_focus()

    # -- Configuration Synchronization -------------------------------------

    def _on_config_changed(self, path: str, value: Any) -> None:
        if path == "background_audio.ducking.enabled":
            checked = bool(value)
            self._duck_toggle.set_checked_no_signal(checked)
            self._duck_threshold_slider.setEnabled(checked)
            self._duck_attenuation_slider.setEnabled(checked)
            self._sync_footer_focus()
        elif path == "background_audio.ducking.threshold_db":
            self._duck_threshold_slider.set_value(float(value))
        elif path == "background_audio.ducking.attenuation_db":
            self._duck_attenuation_slider.set_value(float(value))
        elif path == "":
            try:
                bg = value["background_audio"]
                if "ducking" in bg and isinstance(bg["ducking"], dict):
                    duck = bg["ducking"]
                    if "enabled" in duck:
                        d_enabled = bool(duck["enabled"])
                        self._duck_toggle.set_checked_no_signal(d_enabled)
                        self._duck_threshold_slider.setEnabled(d_enabled)
                        self._duck_attenuation_slider.setEnabled(d_enabled)
                    if "threshold_db" in duck:
                        self._duck_threshold_slider.set_value(float(duck["threshold_db"]))
                    if "attenuation_db" in duck:
                        self._duck_attenuation_slider.set_value(float(duck["attenuation_db"]))
            except (KeyError, TypeError) as exc:
                _logger.debug("Config error restoring auxiliary footer config: %s", exc)

    def update_theme(self, theme_mode: str | None = None) -> None:
        """Theme update notification hook."""
        pass
