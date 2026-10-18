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


class TestAutoDuckerDSP(unittest.TestCase):
    """Unit tests for AutoDucker sidechain RMS detector and 3-stage envelope logic."""

    def test_rms_level_detector(self) -> None:
        """Verify sidechain RMS level calculation for mono, stereo, and silence."""
        from core.background_audio import AutoDucker

        # 1. Total silence
        silent_frame = np.zeros(480, dtype=np.float32)
        rms_db = AutoDucker.compute_rms_db(silent_frame)
        self.assertLessEqual(rms_db, -100.0)

        # 2. Constant 1.0 (0 dBFS)
        unity_frame = np.ones(480, dtype=np.float32)
        rms_db = AutoDucker.compute_rms_db(unity_frame)
        self.assertAlmostEqual(rms_db, 0.0, places=2)

        # 3. Known amplitude: 0.1 (-20 dBFS)
        amp_frame = np.full(480, 0.1, dtype=np.float32)
        rms_db = AutoDucker.compute_rms_db(amp_frame)
        self.assertAlmostEqual(rms_db, -20.0, places=2)

        # 4. Multi-channel (stereo) frame
        stereo_frame = np.full((480, 2), 0.1, dtype=np.float32)
        rms_db_stereo = AutoDucker.compute_rms_db(stereo_frame)
        self.assertAlmostEqual(rms_db_stereo, -20.0, places=2)

    def test_attack_hold_release_state_machine(self) -> None:
        """Verify 3-stage Attack -> Hold -> Release envelope transitions and pumping prevention."""
        from core.background_audio import AutoDucker

        ducker = AutoDucker(
            sample_rate=48000,
            frame_samples=480,
            enabled=True,
            threshold_db=-35.0,
            attenuation_db=12.0,  # ~0.2512 linear target
            attack_ms=25.0,
            hold_ms=400.0,        # 40 frames @ 10ms
            release_ms=500.0,
        )

        target_gain = 10.0 ** (-12.0 / 20.0)
        self.assertEqual(ducker.current_gain, 1.0)
        self.assertEqual(ducker.state, "idle")

        # 1. ATTACK stage: Loud speech frame (-10 dBFS > -35 dBFS threshold)
        loud_mic = np.full(480, 0.316, dtype=np.float32)  # ~ -10 dBFS
        start_g, end_g = ducker.process_frame(loud_mic)
        self.assertEqual(ducker.state, "attack")
        self.assertLess(end_g, 1.0)
        self.assertGreater(end_g, target_gain)

        # Process multiple speech frames until fully ducked
        for _ in range(25):
            ducker.process_frame(loud_mic)
        self.assertAlmostEqual(ducker.current_gain, target_gain, places=3)

        # 2. HOLD stage: Speech stops (silence frame, e.g. pause between words)
        silent_mic = np.zeros(480, dtype=np.float32)

        # Over the first 30 frames (300ms < 400ms hold), gain must NOT release!
        for _ in range(30):
            ducker.process_frame(silent_mic)
            self.assertEqual(ducker.state, "hold")
            self.assertAlmostEqual(ducker.current_gain, target_gain, places=3)

        # 3. RELEASE stage: After remaining 10 frames of silence (total 40 frames = 400ms hold)
        for _ in range(10):
            ducker.process_frame(silent_mic)

        # 41st frame: hold counter exhausted, release commences
        start_g, end_g = ducker.process_frame(silent_mic)
        self.assertEqual(ducker.state, "release")
        self.assertGreater(end_g, target_gain)

        # Over successive silent frames, gain recovers smoothly back to 1.0
        for _ in range(350):
            ducker.process_frame(silent_mic)
        self.assertAlmostEqual(ducker.current_gain, 1.0, places=3)
        self.assertEqual(ducker.state, "idle")

    def test_interruption_during_release(self) -> None:
        """Verify that speech resuming during release immediately re-triggers attack smoothly."""
        from core.background_audio import AutoDucker

        ducker = AutoDucker(
            sample_rate=48000,
            frame_samples=480,
            enabled=True,
            threshold_db=-35.0,
            attenuation_db=12.0,
            attack_ms=25.0,
            hold_ms=20.0,  # short 2-frame hold for fast test
            release_ms=500.0,
        )

        loud_mic = np.full(480, 0.5, dtype=np.float32)
        silent_mic = np.zeros(480, dtype=np.float32)

        # Attack until ducked
        for _ in range(10):
            ducker.process_frame(loud_mic)

        # Hold (2 frames)
        ducker.process_frame(silent_mic)
        ducker.process_frame(silent_mic)

        # Release (gain starts recovering)
        for _ in range(5):
            ducker.process_frame(silent_mic)
        self.assertEqual(ducker.state, "release")
        mid_release_gain = ducker.current_gain

        # User starts speaking again mid-release
        ducker.process_frame(loud_mic)
        self.assertEqual(ducker.state, "attack")
        self.assertLess(ducker.current_gain, mid_release_gain)

    def test_bypass_behavior(self) -> None:
        """Verify that when disabled, ducker bypasses attenuation entirely."""
        from core.background_audio import AutoDucker

        ducker = AutoDucker(enabled=False)
        loud_mic = np.ones(480, dtype=np.float32)

        start_g, end_g = ducker.process_frame(loud_mic)
        self.assertEqual(start_g, 1.0)
        self.assertEqual(end_g, 1.0)
        self.assertEqual(ducker.current_gain, 1.0)


class TestBackgroundAudioDuckingIntegration(unittest.TestCase):
    """Integration test for BackgroundAudioController mixing with Auto-Ducking."""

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
        self.controller._last_effective_gain = 1.0

    def tearDown(self) -> None:
        self.controller.close()

    def test_mixing_with_ducking_enabled(self) -> None:
        """Verify background audio is attenuated when mic input exceeds threshold."""
        self.controller.set_ducking_enabled(True)
        self.controller.set_ducking_threshold(-35.0)
        self.controller.set_ducking_attenuation(12.0)  # ~0.2512 linear target

        # 1. Silent microphone -> full music volume mixed into output
        output_silent = np.zeros(480, dtype=np.float32)
        silent_mic = np.zeros(480, dtype=np.float32)
        self.controller.mix_into(output_silent, mono=True, mic_frame=silent_mic)
        np.testing.assert_allclose(output_silent, 1.0, rtol=1e-4, atol=1e-4)

        # 2. Loud microphone speech -> music is ducked over consecutive frames
        loud_mic = np.full(480, 0.5, dtype=np.float32)
        for _ in range(15):
            out = np.zeros(480, dtype=np.float32)
            self.controller.mix_into(out, mono=True, mic_frame=loud_mic)

        target_gain = 10.0 ** (-12.0 / 20.0)
        np.testing.assert_allclose(out, target_gain, rtol=1e-2, atol=1e-2)


class TestBackgroundAudioBusRouting(unittest.TestCase):
    """Test suite for BackgroundAudioController bus routing selectivity."""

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
        self.controller._last_effective_gain = 1.0

    def tearDown(self) -> None:
        self.controller.close()

    def test_bus_routing_selectivity(self) -> None:
        # Default target buses: ["bus_1"]
        self.controller.set_target_buses(["bus_1"])
        self.assertTrue(self.controller.is_bus_targeted("bus_1"))
        self.assertFalse(self.controller.is_bus_targeted("bus_2"))

        # Mix into bus_1 -> receives audio
        out_bus1 = np.zeros(480, dtype=np.float32)
        self.controller.mix_into(out_bus1, mono=True, bus_id="bus_1")
        np.testing.assert_allclose(out_bus1, 1.0, atol=1e-4)

        # Mix into bus_2 -> untouched (zeros)
        out_bus2 = np.zeros(480, dtype=np.float32)
        self.controller.mix_into(out_bus2, mono=True, bus_id="bus_2")
        np.testing.assert_allclose(out_bus2, 0.0, atol=1e-4)

        # Route to both bus_1 and bus_2
        self.controller.set_target_buses(["bus_1", "bus_2"])
        out_bus2_routed = np.zeros(480, dtype=np.float32)
        self.controller.mix_into(out_bus2_routed, mono=True, bus_id="bus_2")
        np.testing.assert_allclose(out_bus2_routed, 1.0, atol=1e-4)


if __name__ == "__main__":
    unittest.main()
