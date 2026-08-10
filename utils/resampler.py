"""Canonical frame constants and persistent boundary sample-rate converters."""
from __future__ import annotations

import samplerate


class StreamingResampler:
    """Keeps a libsamplerate converter alive across hardware chunks."""

    def __init__(self, channels: int, converter: str) -> None:
        self._resampler = samplerate.Resampler(converter, channels=channels)

    def process(self, samples, ratio: float):
        return self._resampler.process(samples, ratio, end_of_input=False)
