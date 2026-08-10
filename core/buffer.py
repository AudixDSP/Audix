"""Bounded frame queues used to decouple callbacks from processing."""
from __future__ import annotations

import queue
from typing import Generic, TypeVar

T = TypeVar("T")


class BoundedFrameQueue(Generic[T]):
    """A bounded queue that drops stale frames instead of blocking producers."""

    def __init__(self, capacity: int = 64) -> None:
        self._queue: queue.Queue[T] = queue.Queue(maxsize=capacity)

    def put_latest(self, item: T) -> bool:
        try:
            self._queue.put_nowait(item)
            return True
        except queue.Full:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                return False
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
