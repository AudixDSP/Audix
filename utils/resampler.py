"""Canonical frame constants and persistent boundary sample-rate converters."""
from __future__ import annotations

import numpy as np
import samplerate


class StreamingResampler:
    """Keeps a libsamplerate converter alive across hardware chunks."""

    def __init__(self, channels: int, converter: str = "sinc_fastest") -> None:
        self.channels = channels
        self.converter = converter or "sinc_fastest"
        # Now that reset() is safely routed to the Tier-2 thread (P0-1),
        # this resampler is strictly accessed by a single thread.
        # No lock is needed, adhering to the lock-free Tier-2 architecture.
        self._resampler = samplerate.Resampler(converter, channels=channels)

    def process(self, samples, ratio: float, out=None):
        # If close() was called, recreate the resampler lazily to avoid
        # raising in the audio thread; the constructor is relatively
        # inexpensive compared to an audio glitch.
        if self._resampler is None:
            self._resampler = samplerate.Resampler(self.converter, channels=self.channels)
        if out is not None:
            try:
                return self._resampler.process(samples, ratio, end_of_input=False, out=out)
            except TypeError:
                processed = self._resampler.process(samples, ratio, end_of_input=False)
                valid_rows = min(processed.shape[0], out.shape[0])
                if valid_rows:
                    np.copyto(out[:valid_rows], processed[:valid_rows])
                return out[:valid_rows]
        return self._resampler.process(samples, ratio, end_of_input=False)

    def reset(self) -> None:
        if hasattr(self._resampler, "reset"):
            self._resampler.reset()
        else:
            self._resampler = samplerate.Resampler(self.converter, channels=self.channels)

    def close(self) -> None:
        self._resampler = None
