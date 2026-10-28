"""Unit tests for FrameAccumulator ring buffer."""
from __future__ import annotations

import unittest
import numpy as np

from utils.frame_accumulator import FrameAccumulator


class TestFrameAccumulator(unittest.TestCase):
    def test_mono_basic_push_and_pop(self) -> None:
        acc = FrameAccumulator(capacity=1000, channels=1)
        self.assertEqual(acc.capacity, 1000)
        self.assertEqual(acc.channels, 1)
        self.assertEqual(acc.length, 0)
        self.assertEqual(acc.head, 0)

        # Push 400 samples
        data1 = np.arange(400, dtype=np.float32)
        acc.push(data1)
        self.assertEqual(acc.length, 400)

        # Try pop 480 (not enough)
        out = np.zeros(480, dtype=np.float32)
        popped = acc.pop_frame(out, 480)
        self.assertFalse(popped)
        self.assertEqual(acc.length, 400)

        # Push another 200 samples
        data2 = np.arange(400, 600, dtype=np.float32)
        acc.push(data2)
        self.assertEqual(acc.length, 600)

        # Pop 480
        popped = acc.pop_frame(out, 480)
        self.assertTrue(popped)
        self.assertEqual(acc.length, 120)
        np.testing.assert_array_equal(out, np.arange(480, dtype=np.float32))

    def test_multichannel_push_and_pop(self) -> None:
        acc = FrameAccumulator(capacity=1000, channels=2)
        self.assertEqual(acc.channels, 2)

        data = np.ones((500, 2), dtype=np.float32) * 2.5
        acc.push(data)
        self.assertEqual(acc.length, 500)

        out = np.zeros((480, 2), dtype=np.float32)
        self.assertTrue(acc.pop_frame(out, 480))
        self.assertEqual(acc.length, 20)
        np.testing.assert_allclose(out, 2.5)

    def test_wraparound_push_and_pop(self) -> None:
        # Sized so wraparound occurs quickly
        acc = FrameAccumulator(capacity=100, channels=1)

        # Push 80 samples, pop 60 -> head at 60, length 20
        acc.push(np.arange(80, dtype=np.float32))
        out60 = np.zeros(60, dtype=np.float32)
        self.assertTrue(acc.pop_frame(out60, 60))
        self.assertEqual(acc.head, 60)
        self.assertEqual(acc.length, 20)
        np.testing.assert_array_equal(out60, np.arange(60, dtype=np.float32))

        # Push 50 samples: 60 + 20 = 80 -> wraps around [80:100] and [0:30]
        push_data = np.arange(80, 130, dtype=np.float32)
        acc.push(push_data)
        self.assertEqual(acc.length, 70)

        # Pop 60 samples: head is at 60 -> reads [60:100] and [0:20] (wraparound pop)
        popped_out = np.zeros(60, dtype=np.float32)
        self.assertTrue(acc.pop_frame(popped_out, 60))
        self.assertEqual(acc.head, 20)
        self.assertEqual(acc.length, 10)
        expected = np.arange(60, 120, dtype=np.float32)
        np.testing.assert_array_equal(popped_out, expected)

        # Pop remaining 10 samples
        remaining = np.zeros(10, dtype=np.float32)
        self.assertTrue(acc.pop_frame(remaining, 10))
        self.assertEqual(acc.length, 0)
        self.assertEqual(acc.head, 30)
        np.testing.assert_array_equal(remaining, np.arange(120, 130, dtype=np.float32))

    def test_overflow_raises_value_error(self) -> None:
        acc = FrameAccumulator(capacity=100, channels=1)
        acc.push(np.zeros(80, dtype=np.float32))
        with self.assertRaises(ValueError):
            acc.push(np.zeros(21, dtype=np.float32))

    def test_reset(self) -> None:
        acc = FrameAccumulator(capacity=100, channels=1)
        acc.push(np.arange(50, dtype=np.float32))
        acc.reset()
        self.assertEqual(acc.head, 0)
        self.assertEqual(acc.length, 0)


if __name__ == "__main__":
    unittest.main()
