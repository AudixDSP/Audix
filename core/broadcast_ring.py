"""Single-writer shared broadcast ring buffer and fractional cubic interpolating readers."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RingEpoch:
    """Immutable epoch metadata representing a continuous audio timeline segment."""

    generation: int
    base_pos: int
    track_origin: int


class BroadcastRing:
    """Fixed-capacity ring buffer holding decoded, unscaled audio timeline frames.

    Single-writer ownership: only the producer thread writes to data and write_pos.
    Multiple reader threads read from data and write_pos without taking locks.
    """

    def __init__(self, capacity_frames: int, channels: int) -> None:
        self.capacity: int = int(capacity_frames)
        self.channels: int = int(channels)
        self.data: np.ndarray = np.zeros((self.capacity, self.channels), dtype=np.float32)
        self.write_pos: int = 0
        self.epoch: RingEpoch = RingEpoch(generation=0, base_pos=0, track_origin=0)

    def write(self, block: np.ndarray) -> None:
        """Copy block (n, channels) into the ring with wrap-around, then advance write_pos."""
        n = block.shape[0]
        if n == 0:
            return
        pos = self.write_pos
        cap = self.capacity
        if n > cap:
            pos += n - cap
            block = block[-cap:]
            n = cap
        start = pos % cap
        first = min(n, cap - start)
        self.data[start : start + first, :] = block[:first, :]
        if n > first:
            self.data[: n - first, :] = block[first:, :]
        # write_pos is assigned AFTER data copy so readers never see unwritten frames
        self.write_pos = pos + n

    def start_new_epoch(self, track_origin: int) -> None:
        """Atomically start a new timeline epoch at the current write_pos."""
        old = self.epoch
        self.epoch = RingEpoch(old.generation + 1, self.write_pos, int(track_origin))


class RingReader:
    """Pre-allocated fractional cubic (Catmull-Rom) interpolating reader for one consumer."""

    def __init__(self, frame_samples: int, channels: int) -> None:
        n = int(frame_samples)
        ch = int(channels)
        self.frame_samples: int = n
        self.channels: int = ch

        # Pre-allocated scratch arrays for zero-allocation reading on Tier-2
        self.arange_n = np.arange(n, dtype=np.float64)
        self.pos = np.empty(n, dtype=np.float64)
        self.floor_buf = np.empty(n, dtype=np.float64)
        self.idx0 = np.empty(n, dtype=np.int64)
        self.idx = np.empty(n, dtype=np.int64)

        self.t = np.empty((n, 1), dtype=np.float32)
        self.t2 = np.empty((n, 1), dtype=np.float32)
        self.t3 = np.empty((n, 1), dtype=np.float32)

        self.w0 = np.empty((n, 1), dtype=np.float32)
        self.w1 = np.empty((n, 1), dtype=np.float32)
        self.w2 = np.empty((n, 1), dtype=np.float32)
        self.w3 = np.empty((n, 1), dtype=np.float32)

        self.p0 = np.empty((n, ch), dtype=np.float32)
        self.p1 = np.empty((n, ch), dtype=np.float32)
        self.p2 = np.empty((n, ch), dtype=np.float32)
        self.p3 = np.empty((n, ch), dtype=np.float32)
        self.acc = np.empty((n, ch), dtype=np.float32)

    def read(
        self,
        ring: BroadcastRing,
        start_pos: float,
        step: float,
        out: np.ndarray,
        n: int | None = None,
    ) -> None:
        """Fill out[:n] with samples interpolated at positions start_pos + step * arange(n)."""
        count = self.frame_samples if n is None else int(n)
        if count <= 0:
            return
        if count > self.frame_samples:
            raise ValueError(f"Requested read count {count} exceeds frame_samples {self.frame_samples}")

        arange_n = self.arange_n[:count]
        pos = self.pos[:count]
        floor_buf = self.floor_buf[:count]
        idx0 = self.idx0[:count]
        idx = self.idx[:count]
        t = self.t[:count]
        t2 = self.t2[:count]
        t3 = self.t3[:count]
        w0 = self.w0[:count]
        w1 = self.w1[:count]
        w2 = self.w2[:count]
        w3 = self.w3[:count]
        p0 = self.p0[:count]
        p1 = self.p1[:count]
        p2 = self.p2[:count]
        p3 = self.p3[:count]
        acc = self.acc[:count]

        # pos = start_pos + step * arange(count)
        np.multiply(arange_n, step, out=pos)
        np.add(pos, start_pos, out=pos)

        # idx0 = floor(pos), t = pos - idx0
        np.floor(pos, out=floor_buf)
        idx0[:] = floor_buf
        np.subtract(pos, floor_buf, out=floor_buf)
        t[:, 0] = floor_buf

        # Powers of t
        np.multiply(t, t, out=t2)
        np.multiply(t2, t, out=t3)

        # Catmull-Rom weights:
        # w0 = 0.5 * (-t^3 + 2t^2 - t)
        np.multiply(t2, 2.0, out=w0)
        np.subtract(w0, t3, out=w0)
        np.subtract(w0, t, out=w0)
        np.multiply(w0, 0.5, out=w0)

        # w1 = 0.5 * (3t^3 - 5t^2 + 2)
        np.multiply(t3, 3.0, out=w1)
        np.multiply(t2, 5.0, out=w2)
        np.subtract(w1, w2, out=w1)
        np.add(w1, 2.0, out=w1)
        np.multiply(w1, 0.5, out=w1)

        # w2 = 0.5 * (-3t^3 + 4t^2 + t)
        np.multiply(t2, 4.0, out=w2)
        np.multiply(t3, 3.0, out=w3)
        np.subtract(w2, w3, out=w2)
        np.add(w2, t, out=w2)
        np.multiply(w2, 0.5, out=w2)

        # w3 = 0.5 * (t^3 - t^2)
        np.subtract(t3, t2, out=w3)
        np.multiply(w3, 0.5, out=w3)

        # Gather four neighbours with wrap-around
        # p0: idx0 - 1
        np.subtract(idx0, 1, out=idx)
        np.take(ring.data, idx, axis=0, out=p0, mode="wrap")

        # p1: idx0
        idx[:] = idx0
        np.take(ring.data, idx, axis=0, out=p1, mode="wrap")

        # p2: idx0 + 1
        np.add(idx0, 1, out=idx)
        np.take(ring.data, idx, axis=0, out=p2, mode="wrap")

        # p3: idx0 + 2
        np.add(idx0, 2, out=idx)
        np.take(ring.data, idx, axis=0, out=p3, mode="wrap")

        # out = w0*p0 + w1*p1 + w2*p2 + w3*p3 using acc as temporary
        if out.ndim == 1 and self.channels > 1:
            raise ValueError(f"1D output buffer incompatible with {self.channels}-channel ring")
        dest = out[:count] if out.ndim > 1 else out[:count, None]
        np.multiply(w0, p0, out=dest)
        np.multiply(w1, p1, out=acc)
        np.add(dest, acc, out=dest)
        np.multiply(w2, p2, out=acc)
        np.add(dest, acc, out=dest)
        np.multiply(w3, p3, out=acc)
        np.add(dest, acc, out=dest)
