"""DSP rack: scrollable container for the ordered filter-card chain."""
from __future__ import annotations

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QScrollArea, QVBoxLayout, QWidget

from ui.config_bridge import ConfigBridge
from ui.widgets.filter_cards import (
    AGCCard,
    CompressorCard,
    DeEsserCard,
    HighPassCard,
    LimiterCard,
    NoiseGateCard,
    RNNoiseCard,
    TransientRemovalCard,
)


class DSPRack(QScrollArea):
    """Vertically scrollable rack containing one card per DSP filter,
    ordered to match ``DSPPipeline.create_standard``.

    Adding a new filter card is a one-line change: append the widget
    class to the ``_CARD_CLASSES`` tuple.
    """

    # Pipeline order — matches dsp/pipeline.py create_standard().
    _CARD_CLASSES = (
        HighPassCard,
        TransientRemovalCard,
        NoiseGateCard,
        RNNoiseCard,
        DeEsserCard,
        AGCCard,
        CompressorCard,
        LimiterCard,
    )

    def __init__(self, bridge: ConfigBridge, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("DSPRack")
        self.setWidgetResizable(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)

        container = QWidget()
        container.setObjectName("RackContainer")
        layout = QVBoxLayout(container)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(12)

        self._cards = [cls(bridge) for cls in self._CARD_CLASSES]
        for card in self._cards:
            layout.addWidget(card)

        layout.addStretch()
        self.setWidget(container)
