"""Audio source protocol for auxiliary background audio inputs."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class AudioSource(Protocol):
    """Protocol for an auxiliary background audio source.

    Each source writes canonical audio (48 kHz, float32, canonical frame size, 2 channels)
    into its own pre-allocated lock-free SPSC ring. Producers only push; they never mix.
    """

    @property
    def name(self) -> str:
        """Unique identifier name for this source."""
        ...

    @property
    def is_enabled(self) -> bool:
        """Whether this source is currently enabled."""
        ...

    @property
    def volume(self) -> float:
        """Current volume multiplier for this source (0.0 to 2.0)."""
        ...

    def pull_frame(self, out: np.ndarray) -> bool:
        """Pull one canonical frame into the pre-allocated output buffer.

        Must only be called from the mixer thread ('bg-audio-mixer').
        Returns True if active audio was placed in out; False if underrun/inactive.
        On underrun, out must be filled with silence (0.0).
        """
        ...

    def reset(self) -> None:
        """Reset internal buffers and state without steady-state allocations."""
        ...

    def close(self) -> None:
        """Release native resources, stream handles, and background threads."""
        ...
