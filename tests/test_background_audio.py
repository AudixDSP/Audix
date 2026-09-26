"""Unit tests for BackgroundAudioController playback and volume mixing."""
import unittest
from unittest.mock import MagicMock
import numpy as np

from core.background_audio import BackgroundAudioController, LoadedTrackAudio


class TestBackgroundAudioController(unittest.TestCase):
    """Test suite for BackgroundAudioController mixing, volume ramping, and bounds."""

    def setUp(self) -> None:
        self.controller = BackgroundAudioController(target_rate=48000, channels=2)
        num_samples = 48000
        mono = np.ones(num_samples, dtype=np.float32)
        multi = np.ones((num_samples, 2), dtype=np.float32)
        self.controller._active_audio = LoadedTrackAudio(
            index=0,
            path="test_track.mp3",
            multi=multi,
            mono=mono,
            duration_seconds=1.0,
            num_samples=num_samples,
        )
        self.controller._current_index = 0
        self.controller._playlist = [MagicMock()]
        self.controller._playing = True
        self.controller._paused = False
        self.controller._volume = 1.0
        self.controller._last_volume = 1.0

    def tearDown(self) -> None:
        self.controller.close()

    def test_volume_ramping_mono(self) -> None:
        """Verify smooth linear ramp on mono mixing when volume is adjusted."""
        self.controller.set_volume(0.4)
        output = np.zeros(480, dtype=np.float32)
        self.controller.mix_into(output, mono=True)

        expected_ramp = np.linspace(1.0, 0.4, 480, dtype=np.float32)
        np.testing.assert_allclose(output, expected_ramp, rtol=1e-5, atol=1e-5)
        self.assertEqual(self.controller._last_volume, 0.4)

        # Subsequent frame at steady volume should use the fast path without ramp
        output2 = np.zeros(480, dtype=np.float32)
        self.controller.mix_into(output2, mono=True)
        np.testing.assert_allclose(output2, 0.4, rtol=1e-5, atol=1e-5)

    def test_volume_ramping_multi(self) -> None:
        """Verify smooth linear ramp on multi-channel mixing across all channels."""
        self.controller.set_volume(0.6)
        output = np.zeros((480, 2), dtype=np.float32)
        self.controller.mix_into(output, mono=False)

        expected_ramp = np.repeat(np.linspace(1.0, 0.6, 480, dtype=np.float32)[:, np.newaxis], 2, axis=1)
        np.testing.assert_allclose(output, expected_ramp, rtol=1e-5, atol=1e-5)
        self.assertEqual(self.controller._last_volume, 0.6)

    def test_volume_clamping(self) -> None:
        """Verify volume is clamped within [0.0, 2.0]."""
        self.controller.set_volume(-0.5)
        self.assertEqual(self.controller.volume, 0.0)

        self.controller.set_volume(5.0)
        self.assertEqual(self.controller.volume, 2.0)

        self.controller.set_volume(0.75)
        self.assertEqual(self.controller.volume, 0.75)

    def test_low_volume_mixing(self) -> None:
        """Verify that faint 1% (0.01) volume works smoothly without clipping or distortion."""
        self.controller.set_volume(0.01)
        output = np.zeros(480, dtype=np.float32)
        self.controller.mix_into(output, mono=True)
        self.assertEqual(self.controller.volume, 0.01)

        # Steady state should be exactly 0.01
        output2 = np.zeros(480, dtype=np.float32)
        self.controller.mix_into(output2, mono=True)
        np.testing.assert_allclose(output2, 0.01, rtol=1e-5, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
