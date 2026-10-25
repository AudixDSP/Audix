"""Lock-free single-producer single-consumer ring buffer for audio frames."""
from __future__ import annotations

import queue
import threading
import time
from typing import Tuple

import numpy as np


class BoundedFrameQueue:
    """A lock-free SPSC buffer for fixed-shape NumPy audio frames."""

    def __init__(
        self,
        capacity: int,
        frame_shape: Tuple[int, ...],
        dtype: np.dtype = np.float32,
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
            self._wake = threading.Lock()
            self._wake.acquire()
        else:
            self._wake = None

    def _signal(self) -> None:
        if self._wake is not None and self._wake.locked():
            try:
                self._wake.release()
            except RuntimeError:
                pass

    def wake(self) -> None:
        """Interrupt a waiting consumer without committing data."""
        self._signal()

    def reserve_write(self) -> np.ndarray:
        next_write = (self._write_index + 1) % self._slot_count
        if next_write == self._read_index:
            return self._empty_slot
        return self._buffer[self._write_index]

    def commit_write(self, valid_rows: int) -> bool:
        if valid_rows == 0:
            return False
        if not 0 <= valid_rows <= self._frame_shape[0]:
            raise ValueError(
                f"Valid row count must be between 0 and {self._frame_shape[0]}, got {valid_rows}"
            )
        next_write = (self._write_index + 1) % self._slot_count
        if next_write == self._read_index:
            return False
        self._lengths[self._write_index] = valid_rows
        self._write_index = next_write
        if self._signal_consumer:
            self._signal()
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
        deadline = time.monotonic() + timeout
        while self.empty():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            time.sleep(min(remaining, 0.001))
        return not self.empty()

    def get(self, timeout: float) -> tuple[np.ndarray, int]:
        if not self._signal_consumer:
            if self._write_index == self._read_index:
                deadline = time.monotonic() + timeout
                while self._write_index == self._read_index:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise queue.Empty
                    time.sleep(min(remaining, 0.001))
            return self.get_nowait()

        deadline = time.monotonic() + timeout
        while True:
            if not self.empty():
                return self.get_nowait()
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise queue.Empty
            self._wake.acquire(timeout=remaining)

    def clear(self) -> None:
        self._read_index = self._write_index

    def empty(self) -> bool:
        return self._write_index == self._read_index

    @property
    def size(self) -> int:
        """Return the number of slots currently available to be read."""
        return (self._write_index - self._read_index) % self._slot_count

    def qsize(self) -> int:
        """Compatible alias matching Queue.qsize()."""
        return self.size
