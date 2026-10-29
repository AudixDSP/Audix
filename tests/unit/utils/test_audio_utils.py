"""Unified unit tests for Audix utility modules: FrameAccumulator, GainRamp, AudioStreams, and Paths.

Validates:
- FrameAccumulator mono/multichannel circular sliding window push/pop invariants
- GainRamp smooth sample-level linear gain interpolation and steady-state identity
- stop_and_close safe teardown resilience for sounddevice and PyAudio streams
- Centralized path resolution, side-effect freedom, and atomic file replace
"""
from __future__ import annotations

import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch
import numpy as np

from utils.audio_streams import stop_and_close
from utils.frame_accumulator import FrameAccumulator
from utils.gain_ramp import GainRamp
from utils.paths import (
    app_data_dir,
    atomic_replace,
    bundled_ir_dir,
    bundled_root,
    bundled_vst3_dir,
    ensure_dir,
    get_application_name,
    user_config_path,
)


class TestFrameAccumulator(unittest.TestCase):
    """Ring buffer sliding window accumulator tests."""

    def test_mono_push_and_pop(self) -> None:
        acc = FrameAccumulator(capacity=1000, channels=1)
        self.assertEqual(acc.capacity, 1000)
        self.assertEqual(acc.channels, 1)

        # Push 400 samples
        acc.push(np.arange(400, dtype=np.float32))
        self.assertEqual(acc.length, 400)

        # Pop 480 fails because buffer has only 400
        out = np.zeros(480, dtype=np.float32)
        self.assertFalse(acc.pop_frame(out, 480))
        self.assertEqual(acc.length, 400)

        # Push another 200 samples (total 600)
        acc.push(np.arange(400, 600, dtype=np.float32))
        self.assertEqual(acc.length, 600)

        # Pop 480 succeeds
        self.assertTrue(acc.pop_frame(out, 480))
        self.assertEqual(acc.length, 120)
        np.testing.assert_array_equal(out, np.arange(480, dtype=np.float32))

    def test_multichannel_push_and_pop(self) -> None:
        acc = FrameAccumulator(capacity=1000, channels=2)
        data = np.ones((500, 2), dtype=np.float32) * 2.5
        acc.push(data)
        self.assertEqual(acc.length, 500)

        out = np.zeros((480, 2), dtype=np.float32)
        self.assertTrue(acc.pop_frame(out, 480))
        self.assertEqual(acc.length, 20)
        np.testing.assert_array_equal(out, data[:480])


class TestGainRamp(unittest.TestCase):
    """Linear sample-by-sample gain interpolation helper."""

    def test_unity_gain_is_bit_exact_identity(self) -> None:
        ramp = GainRamp(frame_samples=480, initial_gain=1.0)
        frame = np.ones(480, dtype=np.float32) * 0.75
        orig = frame.copy()
        ramp.apply(frame, target_gain=1.0)
        np.testing.assert_array_equal(frame, orig)

    def test_ramp_on_gain_change_1d_and_2d(self) -> None:
        ramp = GainRamp(frame_samples=480, initial_gain=1.0)
        frame = np.ones(480, dtype=np.float32)
        ramp.apply(frame, target_gain=3.0)
        self.assertAlmostEqual(float(frame[0]), 1.0, places=4)
        self.assertAlmostEqual(float(frame[-1]), 3.0, places=4)
        self.assertEqual(ramp.current_gain, 3.0)

        # 2D ramp
        ramp2 = GainRamp(frame_samples=480, initial_gain=0.5)
        frame2 = np.ones((480, 2), dtype=np.float32)
        ramp2.apply(frame2, target_gain=2.5)
        self.assertAlmostEqual(float(frame2[0, 0]), 0.5, places=4)
        self.assertAlmostEqual(float(frame2[-1, 0]), 2.5, places=4)


class TestAudioStreamsTeardown(unittest.TestCase):
    """Safe stream closure resilience."""

    def test_stop_and_close_safe_on_none_and_exceptions(self) -> None:
        # None stream must not crash
        stop_and_close(None, "none stream")

        # Sounddevice / PyAudio stream exception safety
        stream = MagicMock()
        stream.stop.side_effect = RuntimeError("device unplugged")
        stream.close.side_effect = OSError("close failure")
        stop_and_close(stream, "failing stream")
        stream.stop.assert_called_once()
        stream.close.assert_called_once()


class TestPathResolution(unittest.TestCase):
    """Path resolution and atomic file replacement."""

    def test_application_name_and_bundled_roots(self) -> None:
        self.assertEqual(get_application_name(), "Audix")
        root = bundled_root()
        self.assertTrue(root.is_dir())
        self.assertTrue((root / "config-default.json").is_file())
        self.assertEqual(bundled_ir_dir(), root / "assets" / "ir_profiles")
        self.assertEqual(bundled_vst3_dir(), root / "assets" / "vst3")

    def test_atomic_replace(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            src = Path(tmp_dir) / "config.tmp"
            dst = Path(tmp_dir) / "config.json"
            src.write_text('{"key": "value"}', encoding="utf-8")
            atomic_replace(src, dst)
            self.assertTrue(dst.is_file())
            self.assertEqual(dst.read_text(encoding="utf-8"), '{"key": "value"}')
