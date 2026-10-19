"""De-Esser UI card."""
from __future__ import annotations

from PyQt6.QtWidgets import QWidget

from ui.config_bridge import ConfigBridge
from ui.widgets.base_filter_card import BaseFilterCard


class DeEsserCard(BaseFilterCard):
    """Band-pass sibilance detector with fast gain reduction."""

    _MIN_GAP_HZ = 500.0

    def __init__(self, bridge: ConfigBridge, dsp_prefix: str, parent: QWidget | None = None) -> None:
        super().__init__(
            bridge,
            "De-Esser",
            "deesser",
            dsp_prefix=dsp_prefix,
            description="Tame harsh sibilance",
            parent=parent,
        )
        self._low_slider = self._add_slider("Low Freq", "low_hz", 1000.0, 10000.0, 5000.0, 10.0, " Hz", 0)
        self._high_slider = self._add_slider("High Freq", "high_hz", 2000.0, 16000.0, 8000.0, 10.0, " Hz", 0)
        self._add_slider("Threshold", "threshold_db", -40.0, 0.0, -15.0, 0.5, " dB", 1)
        self._add_slider("Ratio", "ratio", 1.0, 20.0, 4.0, 0.1, ":1", 1)
        self._add_slider("Attack", "attack_ms", 0.1, 20.0, 1.0, 0.1, " ms", 1)
        self._add_slider("Release", "release_ms", 5.0, 200.0, 20.0, 1.0, " ms", 0)

        # Wire up bidirectional clamping to ensure low_hz + _MIN_GAP_HZ <= high_hz
        self._low_slider.value_changed.connect(self._on_low_freq_changed)
        self._high_slider.value_changed.connect(self._on_high_freq_changed)

        self.load_initial_state()

    def _on_low_freq_changed(self, low_val: float) -> None:
        high_val = self._high_slider.value()
        if low_val > high_val - self._MIN_GAP_HZ:
            new_high = min(self._high_slider._max, low_val + self._MIN_GAP_HZ)
            self._high_slider.set_value(new_high)
            self._set("deesser.high_hz", new_high)

    def _on_high_freq_changed(self, high_val: float) -> None:
        low_val = self._low_slider.value()
        if high_val < low_val + self._MIN_GAP_HZ:
            new_low = max(self._low_slider._min, high_val - self._MIN_GAP_HZ)
            self._low_slider.set_value(new_low)
            self._set("deesser.low_hz", new_low)
