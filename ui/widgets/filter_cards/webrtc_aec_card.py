"""WebRTC Acoustic Echo Cancellation (AEC3) UI card."""

from __future__ import annotations

import contextlib
from typing import Any

from PyQt6.QtWidgets import QWidget

from core.device_manager import AudioDeviceManager
from dsp.filters.webrtc import get_webrtc_binding
from ui.config_bridge import ConfigBridge
from ui.widgets._device_combo import collect_audio_devices, default_device_index, populate_device_combo, select_device_combo
from ui.widgets.base_filter_card import BaseFilterCard


class WebRTCAECCard(BaseFilterCard):
    """Acoustic Echo Cancellation (WebRTC AEC3) card with collapsible accordion layout."""

    def __init__(
        self,
        bridge: ConfigBridge,
        dsp_prefix: str,
        parent: QWidget | None = None,
        device_manager: AudioDeviceManager | None = None,
        watch_bridge: Any | None = None,
    ) -> None:
        super().__init__(
            bridge,
            "WebRTC Acoustic Echo Cancellation",
            "webrtc_aec",
            dsp_prefix=dsp_prefix,
            description="Speaker loopback cancellation (AEC3)",
            parent=parent,
            enable_config_key="webrtc_aec.enabled",
        )

        self._dm = device_manager
        self._watch_bridge = watch_bridge or bridge.watch_bridge

        # Warning banner if WebRTC APM native library is unavailable
        if get_webrtc_binding() is None:
            self._disable_with_warning(
                "WebRTC APM library not found. AEC is disabled.",
                "WebRTC APM library not available",
            )

        # ── Reference Output Device ──
        self._ref_combo = self._add_combo_row(
            "Reference Device:",
            accessible_name="Reference Output Device",
            label_width=120,
        )

        # ── Enforce High-Pass Switch ──
        self._add_toggle_row("Enforce High-Pass", "enforce_high_pass")

        # ── Stream Delay Slider ──
        self._add_slider(
            "Stream Delay",
            "stream_delay_ms",
            min_val=0.0,
            max_val=200.0,
            step=1.0,
            suffix=" ms",
            decimals=0,
            single_step=1.0,
        )

        self.sync_tab_order()

        self._ref_combo.currentIndexChanged.connect(self._on_ref_device_changed)
        if self._watch_bridge is not None:
            self._watch_bridge.devices_changed.connect(self._populate_devices)

        super().load_initial_state()
        self._populate_devices()

    def _populate_devices(self, _changeset: Any = None) -> None:
        current_selection = self._ref_combo.currentText() or str(self._get("webrtc_aec.reference_device") or "")
        items = collect_audio_devices("output", self._dm, self._watch_bridge, require_index=True)
        default_out = default_device_index("output", self._dm, self._watch_bridge)
        selected, matched = populate_device_combo(self._ref_combo, items, current_selection, default_out)
        if not matched and selected and selected != current_selection:
            self._set("webrtc_aec.reference_device", selected)

    def _on_ref_device_changed(self) -> None:
        selected_name = self._ref_combo.currentText()
        if selected_name:
            self._set("webrtc_aec.reference_device", selected_name)

    def _select_reference_device(self, val: str) -> None:
        default_out = default_device_index("output", self._dm, self._watch_bridge)
        selected, matched = select_device_combo(self._ref_combo, val, default_out)
        if not matched and selected:
            self._set("webrtc_aec.reference_device", selected)

    def _on_config_changed(self, path: str, value: Any) -> None:
        super()._on_config_changed(path, value)
        if path == self._path("webrtc_aec.reference_device"):
            self._select_reference_device(str(value or ""))
        elif path == "device.host_api_name":
            self._populate_devices()

    def _refresh_extra(self) -> None:
        ref_val = str(self._get("webrtc_aec.reference_device") or "")
        self._select_reference_device(ref_val)

    def cleanup(self) -> None:
        if self._watch_bridge is not None:
            with contextlib.suppress(TypeError, RuntimeError):
                self._watch_bridge.devices_changed.disconnect(self._populate_devices)
        super().cleanup()
