"""Pre-allocated zero-allocation ring accumulator for canonical audio frames."""

from __future__ import annotations

from typing import Any

import numpy as np


class FrameAccumulator:
    """Pre-allocated ring accumulator supporting mono (1D) and multichannel (2D) audio.

    Provides lock-free, zero-allocation sample buffering on the Tier-2 audio thread with
    support for arbitrary block pushes and fixed canonical frame pops across wraparounds.
    """

    def __init__(self, capacity: int, channels: int = 1, dtype: Any = np.float32) -> None:
        self._capacity = max(1, int(capacity))
        self._channels = max(1, int(channels))
        shape = (self._capacity, self._channels) if self._channels > 1 else (self._capacity,)
        self._buffer = np.zeros(shape, dtype=dtype)
        self._head = 0
        self._length = 0

    @property
    def capacity(self) -> int:
        return self._capacity

    @property
    def channels(self) -> int:
        return self._channels

    @property
    def length(self) -> int:
        return self._length

    @length.setter
    def length(self, val: int) -> None:
        n = int(val)
        if n < 0 or n > self._capacity:
            raise ValueError(f"Accumulator length {n} out of range [0, {self._capacity}]")
        self._length = n

    @property
    def head(self) -> int:
        return self._head

    @head.setter
    def head(self, val: int) -> None:
        h = int(val)
        if h < 0 or h >= self._capacity:
            raise ValueError(f"Accumulator head {h} out of range [0, {self._capacity - 1}]")
        self._head = h

    @property
    def buffer(self) -> np.ndarray:
        return self._buffer

    def push(self, samples: np.ndarray) -> None:
        """Push incoming samples into the ring buffer with wraparound support."""
        length = samples.shape[0]
        if length == 0:
            return
        if self._length + length > self._capacity:
            raise ValueError(f"Accumulator overflow: length {self._length} + {length} > capacity {self._capacity}")
        write_index = (self._head + self._length) % self._capacity
        first_write = min(length, self._capacity - write_index)
        np.copyto(self._buffer[write_index : write_index + first_write], samples[:first_write])
        if first_write < length:
            np.copyto(self._buffer[: length - first_write], samples[first_write:])
        self._length += length

    def pop_frame(self, out: np.ndarray, frame_samples: int) -> bool:
        """Pop exactly `frame_samples` into pre-allocated `out` buffer.

        Returns True if a frame was popped, False if not enough samples.
        """
        if frame_samples <= 0:
            raise ValueError(f"frame_samples must be positive, got {frame_samples}")
        if self._length < frame_samples:
            return False
        first_copy = min(frame_samples, self._capacity - self._head)
        np.copyto(out[:first_copy], self._buffer[self._head : self._head + first_copy])
        if first_copy < frame_samples:
            np.copyto(out[first_copy:frame_samples], self._buffer[: frame_samples - first_copy])
        self._head = (self._head + frame_samples) % self._capacity
        self._length -= frame_samples
        return True

    def reset(self) -> None:
        """Reset head and length without re-allocating memory."""
        self._head = 0
        self._length = 0
