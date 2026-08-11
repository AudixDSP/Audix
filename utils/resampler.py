"""Canonical frame constants and persistent boundary sample-rate converters."""
from __future__ import annotations

import samplerate
import threading


class StreamingResampler:
    """Keeps a libsamplerate converter alive across hardware chunks."""

    def __init__(self, channels: int, converter: str) -> None:
        self.channels = channels
        self.converter = converter
        self._lock = threading.RLock()
        # libsamplerate objects are not guaranteed to be thread-safe; protect
        # calls and lifecycle with a lock.
        self._resampler = samplerate.Resampler(converter, channels=channels)

    def process(self, samples, ratio: float):
        with self._lock:
            # If close() was called, recreate the resampler lazily to avoid
            # raising in the audio thread; the constructor is relatively
            # inexpensive compared to an audio glitch.
            if self._resampler is None:
                self._resampler = samplerate.Resampler(self.converter, channels=self.channels)
            return self._resampler.process(samples, ratio, end_of_input=False)

    def reset(self) -> None:
        with self._lock:
            if hasattr(self._resampler, "reset"):
                self._resampler.reset()
            else:
                self._resampler = samplerate.Resampler(self.converter, channels=self.channels)

    def close(self) -> None:
        with self._lock:
            self._resampler = None
