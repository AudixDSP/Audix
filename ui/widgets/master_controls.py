"""Master controls: input gain, background-audio volume, sidetone, presets."""
from __future__ import annotations

from typing import Any

from PyQt6.QtWidgets import QComboBox, QHBoxLayout, QLabel, QVBoxLayout, QWidget

from ui.config_bridge import ConfigBridge
from ui.widgets.param_slider import ParamSlider
from ui.widgets.toggle_switch import ToggleSwitch


class MasterControls(QWidget):
    """Horizontal strip of global master controls for the top bar."""

    def __init__(self, bridge: ConfigBridge, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._bridge = bridge

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(16)

        # ── input gain ────────────────────────────────────────────────
        self._gain = ParamSlider(
            "Input Gain",
            bridge.get("engine", "input_gain_min"),
            bridge.get("engine", "input_gain_max"),
            bridge.get("engine", "input_gain"),
            step=0.1,
            suffix="×",
            decimals=1,
        )
        self._gain.setMinimumWidth(280)
        layout.addWidget(self._gain)

        # ── background audio volume ───────────────────────────────────
        self._bg_vol = ParamSlider(
            "BG Volume",
            0.0,
            2.0,
            bridge.get("background_audio", "volume"),
            step=0.05,
            suffix="×",
            decimals=2,
        )
        self._bg_vol.setMinimumWidth(250)
        layout.addWidget(self._bg_vol)

        # ── sidetone toggle ───────────────────────────────────────────
        st_col = QVBoxLayout()
        st_col.setSpacing(2)
        st_lbl = QLabel("Sidetone")
        st_lbl.setObjectName("DeviceLabel")
        st_col.addWidget(st_lbl)
        self._sidetone = ToggleSwitch(checked=bridge.get("sidetone", "enabled"))
        st_col.addWidget(self._sidetone)
        layout.addLayout(st_col)

        # ── force mono toggle ─────────────────────────────────────────
        mono_col = QVBoxLayout()
        mono_col.setSpacing(2)
        mono_lbl = QLabel("Force Mono")
        mono_lbl.setObjectName("DeviceLabel")
        mono_col.addWidget(mono_lbl)
        self._mono = ToggleSwitch(checked=bridge.get("engine", "force_mono"))
        mono_col.addWidget(self._mono)
        layout.addLayout(mono_col)

        # ── preset combo (placeholder) ────────────────────────────────
        pr_col = QVBoxLayout()
        pr_col.setSpacing(2)
        pr_lbl = QLabel("Preset")
        pr_lbl.setObjectName("DeviceLabel")
        pr_col.addWidget(pr_lbl)
        self._preset = QComboBox()
        self._preset.setMinimumHeight(32)
        self._preset.addItems(["Default", "Gaming", "Music", "Meeting"])
        pr_col.addWidget(self._preset)
        layout.addLayout(pr_col)

        layout.addStretch()

        # ── signal wiring ─────────────────────────────────────────────
        self._gain.value_changed.connect(
            lambda v: self._bridge.set("engine.input_gain", v)
        )
        self._bg_vol.value_changed.connect(
            lambda v: self._bridge.set("background_audio.volume", v)
        )
        self._sidetone.toggled_signal.connect(
            lambda v: self._bridge.set("sidetone.enabled", v)
        )
        self._mono.toggled_signal.connect(
            lambda v: self._bridge.set("engine.force_mono", v)
        )
        bridge.config_changed.connect(self._on_config_changed)

    # -- external change reflection -----------------------------------------

    def _on_config_changed(self, path: str, value: Any) -> None:
        if path == "":
            self._handle_full_reset(value)
            return
        if path == "engine.input_gain":
            self._gain.set_value(float(value))
        elif path == "background_audio.volume":
            self._bg_vol.set_value(float(value))
        elif path == "sidetone.enabled":
            self._sidetone.set_checked_no_signal(bool(value))
        elif path == "engine.force_mono":
            self._mono.set_checked_no_signal(bool(value))

    def _handle_full_reset(self, snapshot: dict) -> None:
        try:
            self._gain.set_value(float(snapshot["engine"]["input_gain"]))
            self._mono.set_checked_no_signal(bool(snapshot["engine"]["force_mono"]))
        except (KeyError, TypeError):
            pass
        try:
            self._bg_vol.set_value(float(snapshot["background_audio"]["volume"]))
        except (KeyError, TypeError):
            pass
        try:
            self._sidetone.set_checked_no_signal(bool(snapshot["sidetone"]["enabled"]))
        except (KeyError, TypeError):
            pass
