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
        self.controller.register_bus("bus_1")
        self.controller.set_target_buses(["bus_1"])

    def tearDown(self) -> None:
        self.controller.close()

    def test_volume_ramping_mono(self) -> None:
        """Verify smooth linear ramp on mono mixing when volume is adjusted."""
        self.controller.set_volume(0.4)
        self.controller._tick_once()
        output = np.zeros(480, dtype=np.float32)
        self.controller.mix_into(output, mono=True, bus_id="bus_1")

        expected_ramp = np.linspace(1.0, 0.4, 480, dtype=np.float32)
        np.testing.assert_allclose(output, expected_ramp, rtol=1e-5, atol=1e-5)
        self.assertEqual(self.controller._last_volume, 0.4)

        # Subsequent frame at steady volume should use the fast path without ramp
        self.controller._tick_once()
        output2 = np.zeros(480, dtype=np.float32)
        self.controller.mix_into(output2, mono=True, bus_id="bus_1")
        np.testing.assert_allclose(output2, 0.4, rtol=1e-5, atol=1e-5)

    def test_volume_ramping_multi(self) -> None:
        """Verify smooth linear ramp on multi-channel mixing across all channels."""
        self.controller.set_volume(0.6)
        self.controller._tick_once()
        output = np.zeros((480, 2), dtype=np.float32)
        self.controller.mix_into(output, mono=False, bus_id="bus_1")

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
        self.controller._tick_once()
        output = np.zeros(480, dtype=np.float32)
        self.controller.mix_into(output, mono=True, bus_id="bus_1")
        self.assertEqual(self.controller.volume, 0.01)

        # Steady state should be exactly 0.01
        self.controller._tick_once()
        output2 = np.zeros(480, dtype=np.float32)
        self.controller.mix_into(output2, mono=True, bus_id="bus_1")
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
        self.controller.register_bus("bus_1")
        self.controller.set_target_buses(["bus_1"])

    def tearDown(self) -> None:
        self.controller.close()

    def test_mixing_with_ducking_enabled(self) -> None:
        """Verify background audio is attenuated when mic input exceeds threshold."""
        self.controller.set_ducking_enabled(True)
        self.controller.set_ducking_threshold(-35.0)
        self.controller.set_ducking_attenuation(12.0)  # ~0.2512 linear target

        # 1. Silent microphone -> full music volume mixed into output
        self.controller._tick_once()
        output_silent = np.zeros(480, dtype=np.float32)
        silent_mic = np.zeros(480, dtype=np.float32)
        self.controller.mix_into(output_silent, mono=True, mic_frame=silent_mic, bus_id="bus_1")
        np.testing.assert_allclose(output_silent, 1.0, rtol=1e-4, atol=1e-4)

        # 2. Loud microphone speech -> music is ducked over consecutive frames
        loud_mic = np.full(480, 0.5, dtype=np.float32)
        for _ in range(15):
            self.controller._tick_once()
            out = np.zeros(480, dtype=np.float32)
            self.controller.mix_into(out, mono=True, mic_frame=loud_mic, bus_id="bus_1")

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
        self.controller.register_bus("bus_1")
        self.controller.register_bus("bus_2")

    def tearDown(self) -> None:
        self.controller.close()

    def test_bus_routing_selectivity(self) -> None:
        # Default target buses: ["bus_1"]
        self.controller.set_target_buses(["bus_1"])
        self.assertTrue(self.controller.is_bus_targeted("bus_1"))
        self.assertFalse(self.controller.is_bus_targeted("bus_2"))

        # Render 1 frame
        self.controller._tick_once()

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
        self.controller._tick_once()
        out_bus1_routed = np.zeros(480, dtype=np.float32)
        out_bus2_routed = np.zeros(480, dtype=np.float32)
        self.controller.mix_into(out_bus1_routed, mono=True, bus_id="bus_1")
        self.controller.mix_into(out_bus2_routed, mono=True, bus_id="bus_2")
        np.testing.assert_allclose(out_bus1_routed, 1.0, atol=1e-4)
        np.testing.assert_allclose(out_bus2_routed, 1.0, atol=1e-4)


class TestBackgroundAudioMultiBusProducer(unittest.TestCase):
    """Unit tests for multi-bus producer thread, queue routing, and independent duckers."""

    def setUp(self) -> None:
        self.controller = BackgroundAudioController(target_rate=48000, channels=2)
        num_samples = 48000
        # Ramp track: linear values from 0.0 to 1.0
        ramp = np.linspace(0.0, 1.0, num_samples, dtype=np.float32)
        multi = np.column_stack([ramp, ramp])
        mono = ramp
        self.ramp_audio = ramp
        self.controller._active_audio = LoadedTrackAudio(
            index=0,
            path="ramp_track.wav",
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

    def test_tick_advances_position_and_delivers_identical_contiguous_audio(self) -> None:
        """Calling _tick_once() N times advances position by N*480 with identical audio on both buses."""
        self.controller.register_bus("bus_1")
        self.controller.register_bus("bus_2")
        self.controller.set_target_buses(["bus_1", "bus_2"])

        N = 4
        for _ in range(N):
            self.controller._tick_once()

        self.assertEqual(self.controller._position, N * 480)

        # Drain audio from both buses
        bus1_chunks = []
        bus2_chunks = []
        for _ in range(N):
            out1 = np.zeros(480, dtype=np.float32)
            out2 = np.zeros(480, dtype=np.float32)
            self.controller.mix_into(out1, mono=True, bus_id="bus_1")
            self.controller.mix_into(out2, mono=True, bus_id="bus_2")
            bus1_chunks.append(out1)
            bus2_chunks.append(out2)

        bus1_full = np.concatenate(bus1_chunks)
        bus2_full = np.concatenate(bus2_chunks)

        # Both buses receive identical audio
        np.testing.assert_allclose(bus1_full, bus2_full, rtol=1e-5, atol=1e-5)
        # Matches ramp track contiguously
        np.testing.assert_allclose(bus1_full, self.ramp_audio[: N * 480], rtol=1e-5, atol=1e-5)

    def test_untargeted_bus_receives_nothing(self) -> None:
        """An untargeted registered bus does not receive queued frames."""
        self.controller.register_bus("bus_1")
        self.controller.register_bus("bus_2")
        self.controller.set_target_buses(["bus_1"])  # bus_2 not targeted

        self.controller._tick_once()

        out1 = np.zeros(480, dtype=np.float32)
        out2 = np.zeros(480, dtype=np.float32)
        self.controller.mix_into(out1, mono=True, bus_id="bus_1")
        self.controller.mix_into(out2, mono=True, bus_id="bus_2")

        # bus_1 received audio
        np.testing.assert_allclose(out1, self.ramp_audio[:480], atol=1e-5)
        # bus_2 received nothing (remains zero)
        np.testing.assert_allclose(out2, 0.0, atol=1e-5)

    def test_empty_target_list_routes_to_no_bus(self) -> None:
        """An empty target list routes to no bus at all."""
        self.controller.register_bus("bus_1")
        self.controller.register_bus("bus_2")
        self.controller.set_target_buses([])

        self.assertFalse(self.controller.is_bus_targeted("bus_1"))
        self.assertFalse(self.controller.is_bus_targeted("bus_2"))

        self.controller._tick_once()

        out1 = np.zeros(480, dtype=np.float32)
        out2 = np.zeros(480, dtype=np.float32)
        self.controller.mix_into(out1, mono=True, bus_id="bus_1")
        self.controller.mix_into(out2, mono=True, bus_id="bus_2")

        np.testing.assert_allclose(out1, 0.0, atol=1e-5)
        np.testing.assert_allclose(out2, 0.0, atol=1e-5)

    def test_ducking_on_bus1_attenuates_only_bus1(self) -> None:
        """Loud mic frame on bus_1 attenuates only bus_1's background audio."""
        self.controller.register_bus("bus_1")
        self.controller.register_bus("bus_2")
        self.controller.set_target_buses(["bus_1", "bus_2"])
        self.controller.set_ducking_enabled(True)
        self.controller.set_ducking_threshold(-35.0)
        self.controller.set_ducking_attenuation(12.0)  # ~0.2512 linear target

        loud_mic = np.full(480, 0.5, dtype=np.float32)  # -6 dBFS (loud speech)
        silent_mic = np.zeros(480, dtype=np.float32)

        # Process several ticks to let ducking attack develop on bus_1
        for _ in range(15):
            self.controller._tick_once()
            out1 = np.zeros(480, dtype=np.float32)
            out2 = np.zeros(480, dtype=np.float32)
            self.controller.mix_into(out1, mono=True, mic_frame=loud_mic, bus_id="bus_1")
            self.controller.mix_into(out2, mono=True, mic_frame=silent_mic, bus_id="bus_2")

        target_gain = 10.0 ** (-12.0 / 20.0)
        # bus_1 should be ducked toward target_gain
        voice1 = self.controller._bus_voices["bus_1"]
        voice2 = self.controller._bus_voices["bus_2"]
        self.assertAlmostEqual(voice1.ducker.current_gain, target_gain, places=2)
        # bus_2 should remain unducked at unity gain
        self.assertAlmostEqual(voice2.ducker.current_gain, 1.0, places=2)

    def test_close_stops_mixer_thread(self) -> None:
        """close() stops the 'bg-audio-mixer' daemon producer thread."""
        thread = self.controller._mixer_thread
        self.assertTrue(thread.is_alive())
        self.controller.close()
        thread.join(timeout=2.0)
        self.assertFalse(thread.is_alive())


class TestBackgroundAudioSPSCQueueContract(unittest.TestCase):
    """Unit tests for lock-free single-producer single-consumer queue contract and safety."""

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

    def test_producer_drops_frame_when_queue_full(self) -> None:
        """Register a bus, fill queue to capacity, tick once more: no exception, size not decreased, dropped_frames increased."""
        self.controller.register_bus("bus_1")
        self.controller.set_target_buses(["bus_1"])
        voice = self.controller._bus_voices["bus_1"]

        # Capacity of BoundedFrameQueue is 8
        for _ in range(8):
            self.controller._tick_once()

        self.assertEqual(voice.queue.size, 8)
        self.assertEqual(voice.dropped_frames, 0)

        # Producer ticks once more with full queue
        self.controller._tick_once()

        # Producer must never consume: size unchanged, dropped_frames incremented
        self.assertEqual(voice.queue.size, 8)
        self.assertEqual(voice.dropped_frames, 1)

    def test_consumer_trim_latency_cap(self) -> None:
        """With 8 frames queued, one mix_into call leaves at most 4 frames queued and mixes newest-available frame."""
        self.controller.register_bus("bus_1")
        self.controller.set_target_buses(["bus_1"])
        voice = self.controller._bus_voices["bus_1"]

        # Write 8 distinct frames directly to voice queue
        for i in range(8):
            slot = voice.queue.reserve_write()
            slot.fill(float(i + 1))
            committed = voice.queue.commit_write(480)
            self.assertTrue(committed)

        self.assertEqual(voice.queue.size, 8)

        output = np.zeros(480, dtype=np.float32)
        self.controller.mix_into(output, mono=True, mic_frame=None, bus_id="bus_1")

        # After consumer trim to 4 frames and consuming 1 frame, at most 4 frames queued (specifically 3)
        self.assertLessEqual(voice.queue.size, 4)
        self.assertEqual(voice.queue.size, 3)
        # Verify frame 5 (value 5.0) was mixed (trimmed frames 1..4, head of remaining 4 frames consumed)
        np.testing.assert_allclose(output, 5.0, atol=1e-5)

    def test_target_buses_flush_and_unregister_bus_safety(self) -> None:
        """set_target_buses([]) sets flush_gen and mix_into empties queue; unregister_bus leaves queue indices untouched."""
        self.controller.register_bus("bus_1")
        self.controller.set_target_buses(["bus_1"])
        voice = self.controller._bus_voices["bus_1"]

        for _ in range(3):
            self.controller._tick_once()
        self.assertEqual(voice.queue.size, 3)
        self.assertEqual(voice.flush_gen, 0)
        self.assertEqual(voice.flush_seen, 0)

        # Untarget bus_1 -> flush_gen increments, but queue is not cleared by control thread
        self.controller.set_target_buses([])
        self.assertEqual(voice.flush_gen, 1)
        self.assertEqual(voice.queue.size, 3)

        # Next mix_into call from Tier-2 consumer thread clears the queue
        output = np.zeros(480, dtype=np.float32)
        self.controller.mix_into(output, mono=True, mic_frame=None, bus_id="bus_1")
        self.assertEqual(voice.flush_seen, 1)
        self.assertEqual(voice.queue.size, 0)
        np.testing.assert_allclose(output, 0.0, atol=1e-5)

        # Verify unregister_bus does not touch queue indices
        self.controller.register_bus("bus_2")
        self.controller.set_target_buses(["bus_2"])
        voice_2 = self.controller._bus_voices["bus_2"]
        for _ in range(2):
            self.controller._tick_once()
        size_before = voice_2.queue.size
        self.assertGreater(size_before, 0)

        self.controller.unregister_bus("bus_2")
        self.assertNotIn("bus_2", self.controller._bus_voices)
        self.assertEqual(voice_2.queue.size, size_before)


if __name__ == "__main__":
    unittest.main()
