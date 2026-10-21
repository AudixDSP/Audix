"""Unit tests for BroadcastRing and RingReader fractional cubic interpolator."""
from __future__ import annotations

import unittest
import numpy as np

from core.broadcast_ring import BroadcastRing, RingEpoch, RingReader


class TestBroadcastRing(unittest.TestCase):
    """Test suite for BroadcastRing storage, epochs, and wrap-around semantics."""

    def test_write_more_than_capacity_wrap_around(self) -> None:
        """Verify writing more than capacity wraps around and updates write_pos monotonically."""
        capacity = 1000
        channels = 2
        ring = BroadcastRing(capacity_frames=capacity, channels=channels)
        self.assertEqual(ring.write_pos, 0)
        self.assertEqual(ring.epoch.generation, 0)

        # Write 600 frames (value 1.0)
        block1 = np.ones((600, channels), dtype=np.float32)
        ring.write(block1)
        self.assertEqual(ring.write_pos, 600)
        np.testing.assert_allclose(ring.data[:600], 1.0)
        np.testing.assert_allclose(ring.data[600:], 0.0)

        # Write 700 frames (value 2.0) -> total 1300 > 1000
        block2 = np.full((700, channels), 2.0, dtype=np.float32)
        ring.write(block2)
        self.assertEqual(ring.write_pos, 1300)

        # In ring data:
        # First 400 frames of block2 were written to indices 600..999
        # Remaining 300 frames of block2 were wrapped to indices 0..299
        # Indices 300..599 still hold block1 (1.0)
        np.testing.assert_allclose(ring.data[0:300], 2.0)
        np.testing.assert_allclose(ring.data[300:600], 1.0)
        np.testing.assert_allclose(ring.data[600:1000], 2.0)

    def test_start_new_epoch(self) -> None:
        """Verify start_new_epoch increments generation and records write_pos and track_origin."""
        ring = BroadcastRing(capacity_frames=4800, channels=2)
        self.assertEqual(ring.epoch, RingEpoch(generation=0, base_pos=0, track_origin=0))

        ring.write(np.zeros((960, 2), dtype=np.float32))
        ring.start_new_epoch(track_origin=12345)

        self.assertEqual(ring.epoch.generation, 1)
        self.assertEqual(ring.epoch.base_pos, 960)
        self.assertEqual(ring.epoch.track_origin, 12345)


class TestRingReaderInterpolation(unittest.TestCase):
    """Test suite for RingReader fractional Catmull-Rom cubic interpolation."""

    def test_integer_position_step_one_bit_identical(self) -> None:
        """At integer position with step 1.0, interpolated output must be bit-identical to source."""
        capacity = 9600
        channels = 2
        ring = BroadcastRing(capacity_frames=capacity, channels=channels)

        # Generate pseudo-random float32 audio
        rng = np.random.default_rng(42)
        random_audio = rng.uniform(-1.0, 1.0, (capacity, channels)).astype(np.float32)
        ring.write(random_audio)

        n = 480
        reader = RingReader(frame_samples=n, channels=channels)
        out = np.empty((n, channels), dtype=np.float32)

        for start_pos in [0.0, 10.0, 500.0, 2400.0, 9000.0]:
            reader.read(ring, start_pos=start_pos, step=1.0, out=out)
            idx_start = int(start_pos)
            expected = ring.data[idx_start : idx_start + n]
            self.assertTrue(
                np.array_equal(out, expected),
                f"Output at start_pos={start_pos} was not bit-identical to source data",
            )

    def test_linear_ramp_step_fractional_exact(self) -> None:
        """Catmull-Rom is exact for linear signals; with step=1.0005 max error < 1e-5."""
        capacity = 96000
        channels = 2
        ring = BroadcastRing(capacity_frames=capacity, channels=channels)

        # Linear ramp f(x) = slope * x + intercept
        slope = 0.00005
        intercept = 0.1
        timeline = np.arange(capacity, dtype=np.float64) * slope + intercept
        ring.data[:, 0] = timeline.astype(np.float32)
        ring.data[:, 1] = timeline.astype(np.float32)
        ring.write_pos = capacity

        n = 480
        reader = RingReader(frame_samples=n, channels=channels)
        out = np.empty((n, channels), dtype=np.float32)

        start_pos = 1234.5
        step = 1.0005
        reader.read(ring, start_pos=start_pos, step=step, out=out)

        exact_positions = start_pos + step * np.arange(n, dtype=np.float64)
        expected = (slope * exact_positions + intercept).astype(np.float32)

        max_err_ch0 = np.max(np.abs(out[:, 0] - expected))
        max_err_ch1 = np.max(np.abs(out[:, 1] - expected))
        self.assertLess(max_err_ch0, 1e-5)
        self.assertLess(max_err_ch1, 1e-5)

    def test_10khz_sine_rms_retention_at_half_offset(self) -> None:
        """A 10 kHz sine read at fractional offset of 0.5 keeps its RMS within 0.7 dB of original."""
        sample_rate = 48000
        freq = 10000.0
        n_samples = 48000
        channels = 2

        t = np.arange(n_samples, dtype=np.float64) / sample_rate
        sine_wave = np.sin(2.0 * np.pi * freq * t).astype(np.float32)

        ring = BroadcastRing(capacity_frames=n_samples, channels=channels)
        ring.data[:, 0] = sine_wave
        ring.data[:, 1] = sine_wave
        ring.write_pos = n_samples

        orig_rms = float(np.sqrt(np.mean(sine_wave[:4800] ** 2)))

        # Read 10 blocks (4800 samples total) at fractional offset 0.5 with step 1.0
        n = 480
        reader = RingReader(frame_samples=n, channels=channels)
        blocks = []
        pos = 100.5
        for _ in range(10):
            buf = np.empty((n, channels), dtype=np.float32)
            reader.read(ring, start_pos=pos, step=1.0, out=buf)
            blocks.append(buf.copy())
            pos += n

        interp_audio = np.concatenate(blocks, axis=0)
        interp_rms = float(np.sqrt(np.mean(interp_audio[:, 0] ** 2)))

        rms_diff_db = abs(20.0 * np.log10(interp_rms / orig_rms))
        self.assertLess(
            rms_diff_db,
            0.7,
            f"10 kHz sine attenuated by {rms_diff_db:.3f} dB (must be < 0.7 dB)",
        )


if __name__ == "__main__":
    unittest.main()
