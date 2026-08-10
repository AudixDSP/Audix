"""Canonical frame constants and persistent boundary sample-rate converters."""
from __future__ import annotations

import samplerate

TARGET_RATE = 48_000
FRAME_MS = 10
FRAME_SAMPLES = TARGET_RATE * FRAME_MS // 1000


class StreamingResampler:
    """Keeps a libsamplerate converter alive across hardware chunks."""

    def __init__(self, channels: int) -> None:
        self._resampler = samplerate.Resampler("sinc_fastest", channels=channels)

    def process(self, samples, ratio: float):
        return self._resampler.process(samples, ratio, end_of_input=False)
