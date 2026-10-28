"""Unit tests for GainRamp in-place interpolation helper."""
from __future__ import annotations

import unittest
import numpy as np

from utils.gain_ramp import GainRamp


class TestGainRamp(unittest.TestCase):
    def test_unity_gain_is_bit_exact_identity(self) -> None:
        ramp = GainRamp(frame_samples=480, initial_gain=1.0)
        frame = np.ones(480, dtype=np.float32) * 0.75
        orig = frame.copy()
        ramp.apply(frame, target_gain=1.0)
        np.testing.assert_array_equal(frame, orig)

    def test_steady_state_non_unity(self) -> None:
        ramp = GainRamp(frame_samples=480, initial_gain=2.0)
        frame = np.ones(480, dtype=np.float32) * 0.5
        ramp.apply(frame, target_gain=2.0)
        np.testing.assert_allclose(frame, 1.0)

    def test_ramp_on_gain_change_1d(self) -> None:
        ramp = GainRamp(frame_samples=480, initial_gain=1.0)
        frame = np.ones(480, dtype=np.float32)
        ramp.apply(frame, target_gain=3.0)
        self.assertAlmostEqual(frame[0], 1.0, places=4)
        self.assertAlmostEqual(frame[-1], 3.0, places=4)
        self.assertEqual(ramp.current_gain, 3.0)

        # Subsequent call with same target gain is steady state
        frame2 = np.ones(480, dtype=np.float32)
        ramp.apply(frame2, target_gain=3.0)
        np.testing.assert_allclose(frame2, 3.0)

    def test_ramp_on_gain_change_2d(self) -> None:
        ramp = GainRamp(frame_samples=480, initial_gain=0.5)
        frame = np.ones((480, 2), dtype=np.float32)
        ramp.apply(frame, target_gain=2.5)
        self.assertAlmostEqual(frame[0, 0], 0.5, places=4)
        self.assertAlmostEqual(frame[0, 1], 0.5, places=4)
        self.assertAlmostEqual(frame[-1, 0], 2.5, places=4)
        self.assertAlmostEqual(frame[-1, 1], 2.5, places=4)

    def test_reset(self) -> None:
        ramp = GainRamp(frame_samples=480, initial_gain=3.0)
        ramp.reset(1.0)
        self.assertEqual(ramp.current_gain, 1.0)


if __name__ == "__main__":
    unittest.main()
