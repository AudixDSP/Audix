"""Unit tests for DuckingProcessor."""

from __future__ import annotations

import unittest

import numpy as np

from core.ducking import AutoDucker, DuckingProcessor


class TestDuckingProcessor(unittest.TestCase):
    def test_initial_state(self):
        ducker = DuckingProcessor(sample_rate=48000, frame_samples=480, enabled=True, threshold_db=-30.0)
        self.assertTrue(ducker.enabled)
        self.assertEqual(ducker.threshold_db, -30.0)
        self.assertEqual(ducker.state, "idle")
        self.assertEqual(ducker.current_gain, 1.0)
        self.assertEqual(ducker.envelope, 1.0)

    def test_disabled_returns_unity(self):
        ducker = DuckingProcessor(sample_rate=48000, frame_samples=480, enabled=False)
        frame = np.ones(480, dtype=np.float32)
        start, end = ducker.process_frame(frame)
        self.assertEqual(start, 1.0)
        self.assertEqual(end, 1.0)
        self.assertEqual(ducker.state, "idle")

    def test_ducking_attack_hold_release(self):
        ducker = DuckingProcessor(
            sample_rate=48000,
            frame_samples=480,
            enabled=True,
            threshold_db=-20.0,
            attenuation_db=12.0,
            attack_ms=10.0,
            hold_ms=20.0,
            release_ms=20.0,
        )
        # 1. Loud frame (> -20 dBFS, e.g. 0.5 amplitude -> -6 dBFS)
        loud_frame = np.full(480, 0.5, dtype=np.float32)
        start, end = ducker.process_frame(loud_frame)
        self.assertEqual(start, 1.0)
        self.assertLess(end, 1.0)
        self.assertEqual(ducker.state, "attack")

        # Let attack reach near target (~0.251)
        for _ in range(10):
            ducker.process_frame(loud_frame)
        self.assertAlmostEqual(ducker.current_gain, 10.0 ** (-12.0 / 20.0), places=2)

        # 2. Quiet frame (silence) -> hold state
        quiet_frame = np.zeros(480, dtype=np.float32)
        ducker.process_frame(quiet_frame)
        self.assertEqual(ducker.state, "hold")

        # 3. Exhaust hold frames -> release state
        for _ in range(5):
            ducker.process_frame(quiet_frame)
        self.assertIn(ducker.state, ("hold", "release"))

        for _ in range(20):
            ducker.process_frame(quiet_frame)
        self.assertEqual(ducker.state, "idle")
        self.assertAlmostEqual(ducker.current_gain, 1.0, places=2)

    def test_alias_autoducker(self):
        self.assertIs(AutoDucker, DuckingProcessor)


if __name__ == "__main__":
    unittest.main()
