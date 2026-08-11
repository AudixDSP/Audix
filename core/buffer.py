"""Bounded frame queues used to decouple callbacks from processing."""
from __future__ import annotations

import queue
import threading
from typing import Generic, TypeVar

T = TypeVar("T")


class BoundedFrameQueue(Generic[T]):
    """A bounded queue that drops stale frames instead of blocking producers."""

    def __init__(self, capacity: int) -> None:
        self._queue: queue.Queue[T] = queue.Queue(maxsize=capacity)
        self._lock = threading.Lock()

    def put_latest(self, item: T) -> bool:
        # Use lock to make put_latest atomic relative to other producers/consumers
        # using the same queue object. The underlying Queue methods are thread-safe
        # but we need to implement "drop oldest" semantics atomically.
        with self._lock:
            if self._queue.full():
                try:
                    self._queue.get_nowait()
                except queue.Empty:
                    pass
            try:
                self._queue.put_nowait(item)
                return True
            except queue.Full:
                return False

    def get_nowait(self) -> T:
        return self._queue.get_nowait()

    def get(self, timeout: float) -> T:
        return self._queue.get(timeout=timeout)

    def clear(self) -> None:
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                return

    def empty(self) -> bool:
        return self._queue.empty()
