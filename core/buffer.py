"""Lock-free single-producer single-consumer ring buffer for audio frames."""

from __future__ import annotations

import queue
import threading
import time
from typing import Any

import numpy as np


class BoundedFrameQueue:
    """A lock-free SPSC buffer for fixed-shape NumPy audio frames."""

    def __init__(
        self,
        capacity: int,
        frame_shape: tuple[int, ...],
        dtype: Any = np.float32,
        signal_consumer: bool = False,
    ) -> None:
        self._capacity = capacity
        self._frame_shape = tuple(frame_shape)
        self._slot_count = capacity + 1
        self._buffer = np.empty((self._slot_count, *self._frame_shape), dtype=dtype, order="C")
        self._lengths = np.zeros(self._slot_count, dtype=np.int32)
        self._empty_slot = np.empty((0, *self._frame_shape[1:]), dtype=dtype)
        self._read_index = 0
        self._write_index = 0
        self._signal_consumer = signal_consumer
        if signal_consumer:
            self._wake: threading.Lock | None = threading.Lock()
            self._wake.acquire()
            self._event: threading.Event | None = None
        else:
            self._wake = None
            self._event = threading.Event()

    @property
    def slot_count(self) -> int:
        return self._slot_count

    @property
    def write_index(self) -> int:
        return self._write_index

    @property
    def read_index(self) -> int:
        return self._read_index

    def _signal(self) -> None:
        if self._wake is not None and self._wake.locked():
            try:  # noqa: SIM105
                self._wake.release()
            except RuntimeError:
                # Boundary: lock was concurrently released by waiting thread; safe no-op
                pass

    def wake(self) -> None:
        """Interrupt a waiting consumer without committing data."""
        self._signal()
        if self._event is not None:
            self._event.set()

    def reserve_write(self) -> np.ndarray:
        next_write = (self._write_index + 1) % self._slot_count
        if next_write == self._read_index:
            return self._empty_slot
        return self._buffer[self._write_index]

    def commit_write(self, valid_rows: int) -> bool:
        if valid_rows == 0:
            return False
        if not 0 <= valid_rows <= self._frame_shape[0]:
            raise ValueError(f"Valid row count must be between 0 and {self._frame_shape[0]}, got {valid_rows}")
        next_write = (self._write_index + 1) % self._slot_count
        if next_write == self._read_index:
            return False
        self._lengths[self._write_index] = valid_rows
        self._write_index = next_write
        if self._signal_consumer:
            self._signal()
        elif self._event is not None:
            self._event.set()
        return True

    def reserve_read(self) -> tuple[np.ndarray, int]:
        if self._write_index == self._read_index:
            raise queue.Empty
        index = self._read_index
        return self._buffer[index], int(self._lengths[index])

    def commit_read(self) -> None:
        if self._write_index == self._read_index:
            raise queue.Empty
        self._read_index = (self._read_index + 1) % self._slot_count
        if self._event is not None and self._write_index == self._read_index:
            self._event.clear()

    def get_nowait(self) -> tuple[np.ndarray, int]:
        slot, valid_rows = self.reserve_read()
        self.commit_read()
        return slot, valid_rows

    def wait_for_data(self, timeout: float) -> bool:
        """Wait for data to become available or timeout/interrupt."""
        if not self.empty():
            return True
        if self._wake is not None:
            self._wake.acquire(timeout=timeout)
            return not self.empty()
        if self._event is not None:
            self._event.wait(timeout=timeout)
        return not self.empty()

    def get(self, timeout: float) -> tuple[np.ndarray, int]:
        if not self._signal_consumer:
            if self._write_index == self._read_index:
                if self._event is not None:
                    if not self._event.wait(timeout=timeout):
                        raise queue.Empty
                elif self._write_index == self._read_index:
                    raise queue.Empty
            return self.get_nowait()

        deadline = time.monotonic() + timeout
        while True:
            if not self.empty():
                return self.get_nowait()
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise queue.Empty
            if self._wake is not None:
                self._wake.acquire(timeout=remaining)

    def clear(self) -> None:
        self._read_index = self._write_index
        if self._event is not None:
            self._event.clear()

    def empty(self) -> bool:
        return self._write_index == self._read_index

    @property
    def size(self) -> int:
        """Return the number of slots currently available to be read."""
        return (self._write_index - self._read_index) % self._slot_count


class OutputQueueDrainer:
    """Manages real-time safe draining of a BoundedFrameQueue into an output buffer with backlog management."""

    def __init__(self, backlog_high: int = 4, backlog_target: int = 2) -> None:
        self.backlog_high = backlog_high
        self.backlog_target = backlog_target
        self.pending_output: np.ndarray | None = None
        self.pending_length: int = 0
        self.pending_offset: int = 0
        self._holding_slot: bool = False

    def reset(self) -> None:
        """Reset internal pending buffer references without allocations."""
        self.pending_output = None
        self.pending_length = 0
        self.pending_offset = 0
        self._holding_slot = False

    def drain(
        self,
        queue_obj: BoundedFrameQueue | None,
        outdata: np.ndarray,
        frames: int,
        volume: float = 1.0,
    ) -> None:
        """Drain queue audio into outdata in-place, applying volume and trimming excessive backlog."""
        outdata.fill(0.0)
        if queue_obj is None:
            return

        q_size = queue_obj.size if isinstance(queue_obj.size, int) else 0
        if q_size > self.backlog_high:
            if self._holding_slot:
                try:  # noqa: SIM105
                    queue_obj.commit_read()
                except queue.Empty:
                    pass
                self.pending_output = None
                self.pending_length = 0
                self.pending_offset = 0
                self._holding_slot = False
            while (queue_obj.size if isinstance(queue_obj.size, int) else 0) > self.backlog_target:
                try:
                    queue_obj.get_nowait()
                except queue.Empty:
                    break

        offset = 0
        while offset < frames:
            if self.pending_output is None or self.pending_offset >= self.pending_length:
                if self._holding_slot:
                    queue_obj.commit_read()
                    self._holding_slot = False
                if queue_obj.empty():
                    break
                try:
                    self.pending_output, self.pending_length = queue_obj.reserve_read()
                    self._holding_slot = True
                    self.pending_offset = 0
                except queue.Empty:
                    break

            available = self.pending_length - self.pending_offset
            count = min(frames - offset, available)
            src = self.pending_output[self.pending_offset : self.pending_offset + count]
            dst = outdata[offset : offset + count]
            if volume != 1.0:
                np.multiply(src, volume, out=dst)
            else:
                np.copyto(dst, src)
            self.pending_offset += count
            offset += count
            if self._holding_slot and self.pending_offset >= self.pending_length:
                queue_obj.commit_read()
                self._holding_slot = False

        np.clip(outdata, -1.0, 1.0, out=outdata)
