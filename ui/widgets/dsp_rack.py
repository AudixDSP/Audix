"""DSP Core: scrollable container for the device/preset settings and ordered filter-card chain."""
from __future__ import annotations

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import QScrollArea, QVBoxLayout, QWidget

from core.device_mgr import AudioDeviceManager
from ui.config_bridge import ConfigBridge
from ui.widgets.device_panel import DeviceSettingsPanel
from ui.widgets.filter_cards import (
    AGCCard,
    CompressorCard,
    DeepFilterCard,
    DeEsserCard,
    HighPassCard,
    IRConvolutionCard,
    LimiterCard,
    NoiseGateCard,
    RNNoiseCard,
    TransientRemovalCard,
    VST3HostCard,
    WebRTCAECCard,
    WebRTCAGCCard,
    WebRTCNSCard,
    WebRTCTransientCard,
)


class DSPCore(QScrollArea):
    """Vertically scrollable DSP Core view containing:
    1. Audio Devices (Left) & Controls/Presets (Right) 2-column header panel at the top.
    2. One card per DSP filter, ordered to match ``DSPPipeline.create_standard``.

    Adding a new filter card is a one-line change: append the widget
    class to the ``_CARD_CLASSES`` tuple.
    """

    # Pipeline order — matches dsp/pipeline.py create_standard().
    _CARD_CLASSES = (
        HighPassCard,
        WebRTCAECCard,
        TransientRemovalCard,
        WebRTCTransientCard,
        NoiseGateCard,
        WebRTCNSCard,
        DeepFilterCard,
        RNNoiseCard,
        IRConvolutionCard,
        VST3HostCard,
        DeEsserCard,
        AGCCard,
        WebRTCAGCCard,
        CompressorCard,
        LimiterCard,
    )

    device_changed = pyqtSignal(int)

    def __init__(
        self,
        bridge: ConfigBridge,
        device_manager: AudioDeviceManager | None = None,
        parent: QWidget | None = None,
        vst3_manager=None,
        on_open_vst3=None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("DSPCore")
        self.setAccessibleName("DSP Core")
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setWidgetResizable(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)

        container = QWidget()
        container.setObjectName("RackContainer")
        container.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        layout = QVBoxLayout(container)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(12)

        # ── 1. Device Settings Cards Row (Input & Output Settings) ─────
        if device_manager is not None:
            self._device_settings = DeviceSettingsPanel(device_manager, bridge, self)
            self._device_settings.device_changed.connect(self.device_changed)
        else:
            self._device_settings = None

        if self._device_settings is not None:
            layout.addWidget(self._device_settings)

        # ── 2. Filter Cards Chain ──────────────────────────────────────
        self._cards = []
        for cls in self._CARD_CLASSES:
            if cls is VST3HostCard:
                card = cls(bridge, vst3_manager=vst3_manager, on_open_vst3=on_open_vst3)
            else:
                card = cls(bridge)
            self._cards.append(card)
            layout.addWidget(card)

        layout.addStretch()
        self.setWidget(container)

    def set_vst3_manager(self, vst3_manager, on_open_vst3=None) -> None:
        """Inject or update VST3Manager reference on the embedded VST3HostCard."""
        for card in self._cards:
            if isinstance(card, VST3HostCard):
                card.set_vst3_manager(vst3_manager, on_open_vst3)

    @property
    def device_settings(self) -> DeviceSettingsPanel | None:
        return self._device_settings

    def selected_input(self) -> int | None:
        if self._device_settings is not None:
            return self._device_settings.selected_input()
        return None

    def selected_output(self) -> int | None:
        if self._device_settings is not None:
            return self._device_settings.selected_output()
        return None

    def refresh_devices(self) -> None:
        if self._device_settings is not None:
            self._device_settings.refresh_devices()

    def update_theme(self, theme_mode: str | None = None) -> None:
        """Propagate theme update to device settings and child cards."""
        if self._device_settings is not None:
            self._device_settings.update_theme(theme_mode)
        for card in self._cards:
            if hasattr(card, "update_theme"):
                card.update_theme(theme_mode)

