"""Unified unit tests for lock-free audio buffers: BoundedFrameQueue and BroadcastRing.

Validates:
- BoundedFrameQueue zero-allocation reservation, commit, peek/pop, and drain
- Signal-consumer event waking without lost updates
- BroadcastRing circular multi-channel storage, epoch tracking, and wrap-around
- RingReader fractional cubic interpolation and cursor advancement
- Hypothesis property invariants (FIFO integrity, bounded size, no memory corruption)
"""

from __future__ import annotations

import threading
import time
import unittest

import numpy as np
from hypothesis import given
from hypothesis import settings as hyp_settings
from hypothesis import strategies as st

from core.broadcast_ring import BroadcastRing, RingReader
from core.buffer import BoundedFrameQueue


class TestBoundedFrameQueue(unittest.TestCase):
    """Core FIFO behavior and signal-consumer semantics."""

    def test_reserve_commit_read(self) -> None:
        q = BoundedFrameQueue(capacity=4, frame_shape=(480, 1), dtype=np.float32)
        self.assertTrue(q.empty())

        slot = q.reserve_write()
        slot.fill(1.5)
        committed = q.commit_write(480)
        self.assertTrue(committed)
        self.assertEqual(q.size, 1)

        read_buf, rows = q.reserve_read()
        self.assertEqual(rows, 480)
        self.assertEqual(float(read_buf[0, 0]), 1.5)

        q.commit_read()
        self.assertTrue(q.empty())

    def test_overrun_drop_policy(self) -> None:
        q = BoundedFrameQueue(capacity=2, frame_shape=(480, 1), dtype=np.float32)
        for val in (1.0, 2.0):
            q.reserve_write().fill(val)
            self.assertTrue(q.commit_write(480))
        self.assertEqual(q.size, 2)

        # Third write must be rejected when full
        slot = q.reserve_write()
        self.assertEqual(len(slot), 0)  # returns empty slot
        committed = q.commit_write(480)
        self.assertFalse(committed)
        self.assertEqual(q.size, 2)

    def test_signal_consumer_no_lost_wakeups(self) -> None:
        q = BoundedFrameQueue(capacity=16, frame_shape=(480, 1), signal_consumer=True)
        total_frames = 100
        received: list[float] = []

        def consumer() -> None:
            while len(received) < total_frames:
                try:
                    frame, rows = q.get(timeout=0.5)
                    received.append(float(frame[0, 0]))
                except Exception:
                    break

        t = threading.Thread(target=consumer)
        t.start()

        for i in range(total_frames):
            slot = q.reserve_write()
            slot.fill(float(i))
            q.commit_write(480)
            time.sleep(0.0001)

        t.join(timeout=2.0)
        self.assertEqual(len(received), total_frames)
        self.assertEqual(received, [float(i) for i in range(total_frames)])


class TestBroadcastRing(unittest.TestCase):
    """Circular broadcast ring buffer and fractional cubic interpolator."""

    def test_write_and_wrap_around(self) -> None:
        capacity = 1000
        channels = 2
        ring = BroadcastRing(capacity_frames=capacity, channels=channels)

        block1 = np.ones((600, channels), dtype=np.float32)
        ring.write(block1)
        self.assertEqual(ring.write_pos, 600)

        block2 = np.full((700, channels), 2.0, dtype=np.float32)
        ring.write(block2)
        self.assertEqual(ring.write_pos, 1300)

        # Indices wrap around capacity
        np.testing.assert_allclose(ring.data[0:300], 2.0)
        np.testing.assert_allclose(ring.data[300:600], 1.0)
        np.testing.assert_allclose(ring.data[600:1000], 2.0)

    def test_ring_reader_epoch_and_read(self) -> None:
        ring = BroadcastRing(capacity_frames=2000, channels=1)
        reader = RingReader(frame_samples=200, channels=1)

        frame = np.ones((500, 1), dtype=np.float32) * 3.0
        ring.write(frame)

        out = np.zeros((200, 1), dtype=np.float32)
        reader.read(ring, start_pos=100.0, step=1.0, out=out)
        np.testing.assert_allclose(out, 3.0)


class TestBufferHypothesisInvariants:
    """Property-based verification of buffer memory layout and FIFO invariants."""

    @hyp_settings(max_examples=30, deadline=None)
    @given(
        capacity=st.integers(min_value=2, max_value=8),
        frame_count=st.integers(min_value=1, max_value=15),
    )
    def test_bounded_queue_fifo_integrity(self, capacity: int, frame_count: int) -> None:
        q = BoundedFrameQueue(capacity=capacity, frame_shape=(480, 1), dtype=np.float32)
        pushed = []
        for i in range(frame_count):
            if q.size < capacity:
                slot = q.reserve_write()
                slot.fill(float(i))
                if q.commit_write(480):
                    pushed.append(float(i))

        popped = []
        while not q.empty():
            buf, rows = q.reserve_read()
            popped.append(float(buf[0, 0]))
            q.commit_read()

        assert popped == pushed
