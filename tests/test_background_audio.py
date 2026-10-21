"""Unit tests for BackgroundAudioController playback and volume mixing."""
import time
import unittest
from unittest.mock import MagicMock, patch
import numpy as np

from core.background_audio import (
    BackgroundAudioController,
    LoadedTrackAudio,
    _TARGET_LAG_FRAMES,
    _MAX_LAG_FRAMES,
)


class TestBackgroundAudioController(unittest.TestCase):
    """Test suite for BackgroundAudioController mixing, volume ramping, and bounds."""

    def setUp(self) -> None:
        self.controller = BackgroundAudioController(target_rate=48000, channels=2, start_producer=False)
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

        # Warm up bus_1 so reader attaches to epoch and ring is primed with lead frames
        self.controller._tick_once()
        dummy = np.zeros(480, dtype=np.float32)
        self.controller.mix_into(dummy, mono=True, bus_id="bus_1")
        self.controller._tick_once()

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
        voice = self.controller._bus_voices['bus_1']
        self.assertEqual(voice.last_volume, 0.4)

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
        voice = self.controller._bus_voices['bus_1']
        self.assertEqual(voice.last_volume, 0.6)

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
        """Verify that when disabled, AutoDucker returns unity gain 1.0 with zero overhead."""
        from core.background_audio import AutoDucker

        ducker = AutoDucker(enabled=False)
        loud_mic = np.full(480, 0.9, dtype=np.float32)

        start_g, end_g = ducker.process_frame(loud_mic)
        self.assertEqual(start_g, 1.0)
        self.assertEqual(end_g, 1.0)
        self.assertEqual(ducker.current_gain, 1.0)
        self.assertEqual(ducker.state, "idle")


class TestBackgroundAudioDuckingIntegration(unittest.TestCase):
    """Integration test suite for BackgroundAudioController mixing with AutoDucker."""

    def setUp(self) -> None:
        self.controller = BackgroundAudioController(target_rate=48000, channels=2, start_producer=False)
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

        # Warm up bus_1
        self.controller._tick_once()
        dummy = np.zeros(480, dtype=np.float32)
        self.controller.mix_into(dummy, mono=True, bus_id="bus_1")
        self.controller._tick_once()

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
        self.controller = BackgroundAudioController(target_rate=48000, channels=2, start_producer=False)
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
        self.controller.set_target_buses(["bus_1"])

        # Warm up bus_1
        self.controller._tick_once()
        dummy = np.zeros(480, dtype=np.float32)
        self.controller.mix_into(dummy, mono=True, bus_id="bus_1")
        self.controller._tick_once()

    def tearDown(self) -> None:
        self.controller.close()

    def test_bus_routing_selectivity(self) -> None:
        # Default target buses: ["bus_1"]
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
        self.controller = BackgroundAudioController(target_rate=48000, channels=2, start_producer=False)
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
        """Calling _tick_once() N times advances position with identical contiguous audio on both buses."""
        self.controller.register_bus("bus_1")
        self.controller.register_bus("bus_2")
        self.controller.set_target_buses(["bus_1", "bus_2"])

        # Warm up both buses
        self.controller._tick_once()
        dummy = np.zeros(480, dtype=np.float32)
        self.controller.mix_into(dummy, mono=True, bus_id="bus_1")
        self.controller.mix_into(dummy, mono=True, bus_id="bus_2")
        self.controller._tick_once()

        voice1 = self.controller._bus_voices["bus_1"]
        voice2 = self.controller._bus_voices["bus_2"]

        N = 10
        start_sample = int(round(voice1.read_pos))
        bus1_chunks = []
        bus2_chunks = []
        for _ in range(N):
            self.controller._tick_once()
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
        # Matches ramp track contiguously with high accuracy
        expected = self.ramp_audio[start_sample : start_sample + N * 480]
        np.testing.assert_allclose(bus1_full, expected, atol=1e-3)

    def test_untargeted_bus_receives_nothing(self) -> None:
        """An untargeted registered bus does not receive audio."""
        self.controller.register_bus("bus_1")
        self.controller.register_bus("bus_2")
        self.controller.set_target_buses(["bus_1"])  # bus_2 not targeted

        # Warm up bus_1
        self.controller._tick_once()
        dummy = np.zeros(480, dtype=np.float32)
        self.controller.mix_into(dummy, mono=True, bus_id="bus_1")
        self.controller._tick_once()

        out1 = np.zeros(480, dtype=np.float32)
        out2 = np.zeros(480, dtype=np.float32)
        self.controller.mix_into(out1, mono=True, bus_id="bus_1")
        self.controller.mix_into(out2, mono=True, bus_id="bus_2")

        # bus_1 received audio
        voice1 = self.controller._bus_voices["bus_1"]
        start_sample = int(round(voice1.read_pos)) - 480
        np.testing.assert_allclose(out1, self.ramp_audio[start_sample : start_sample + 480], atol=1e-3)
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

        # Warm up both buses
        self.controller._tick_once()
        dummy = np.zeros(480, dtype=np.float32)
        self.controller.mix_into(dummy, mono=True, bus_id="bus_1")
        self.controller.mix_into(dummy, mono=True, bus_id="bus_2")
        self.controller._tick_once()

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
        threaded_controller = BackgroundAudioController(target_rate=48000, channels=2, start_producer=True)
        thread = threaded_controller._mixer_thread
        self.assertTrue(thread.is_alive())
        threaded_controller.close()
        thread.join(timeout=2.0)
        self.assertFalse(thread.is_alive())


class TestBackgroundAudioSPSCQueueContract(unittest.TestCase):
    """Unit tests for lock-free single-producer single-consumer ring contract, pacing, and latency cap."""

    def setUp(self) -> None:
        self.controller = BackgroundAudioController(target_rate=48000, channels=2, start_producer=False)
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
        """Producer respects consumption lead limit and does not over-run unconsumed ring buffers."""
        self.controller.register_bus("bus_1")
        self.controller.set_target_buses(["bus_1"])

        # Warm up bus_1
        self.controller._tick_once()
        dummy = np.zeros(480, dtype=np.float32)
        self.controller.mix_into(dummy, mono=True, bus_id="bus_1")
        self.controller._tick_once()

        lead_write_pos = self.controller._ring.write_pos
        self.assertGreater(lead_write_pos, 0)

        # Producer ticks once more while consumer has not advanced:
        # write_pos must not advance past lead limit
        self.controller._tick_once()
        self.assertEqual(self.controller._ring.write_pos, lead_write_pos)

    def test_consumer_trim_latency_cap(self) -> None:
        """When reader lag exceeds _MAX_LAG_FRAMES * frame_samples, hard resync restores lag to target."""
        self.controller.register_bus("bus_1")
        self.controller.set_target_buses(["bus_1"])
        voice = self.controller._bus_voices["bus_1"]

        # Warm up
        self.controller._tick_once()
        dummy = np.zeros(480, dtype=np.float32)
        self.controller.mix_into(dummy, mono=True, bus_id="bus_1")
        self.controller._tick_once()

        self.assertEqual(voice.resyncs, 0)

        # Simulate lag exceeding _MAX_LAG_FRAMES (30 frames)
        max_lag_samples = _MAX_LAG_FRAMES * 480
        voice.read_pos = float(self.controller._ring.write_pos - (max_lag_samples + 480))

        output = np.zeros(480, dtype=np.float32)
        self.controller.mix_into(output, mono=True, mic_frame=None, bus_id="bus_1")

        # Hard resync triggered
        self.assertEqual(voice.resyncs, 1)
        # After resync and consuming 1 frame, remaining lag is (_TARGET_LAG_FRAMES - 1) * 480
        self.assertAlmostEqual(self.controller._ring.write_pos - voice.read_pos, (_TARGET_LAG_FRAMES - 1) * 480, delta=1.0)

    def test_target_buses_flush_and_unregister_bus_safety(self) -> None:
        """set_target_buses([]) sets flush_gen and mix_into resets epoch_seen; unregister_bus removes cleanly without mutating voice."""
        self.controller.register_bus("bus_1")
        self.controller.set_target_buses(["bus_1"])
        voice = self.controller._bus_voices["bus_1"]

        self.controller._tick_once()
        dummy = np.zeros(480, dtype=np.float32)
        self.controller.mix_into(dummy, mono=True, bus_id="bus_1")
        self.controller._tick_once()

        self.assertEqual(voice.flush_gen, 0)
        self.assertEqual(voice.flush_seen, 0)

        # Untarget bus_1 -> flush_gen increments
        self.controller.set_target_buses([])
        self.assertEqual(voice.flush_gen, 1)

        # Next mix_into call from Tier-2 consumer thread updates flush_seen and resets epoch_seen
        output = np.zeros(480, dtype=np.float32)
        self.controller.mix_into(output, mono=True, mic_frame=None, bus_id="bus_1")
        self.assertEqual(voice.flush_seen, 1)
        self.assertIsNone(voice.epoch_seen)
        np.testing.assert_allclose(output, 0.0, atol=1e-5)

        # Verify unregister_bus removes cleanly without mutating voice
        self.controller.register_bus("bus_2")
        self.controller.set_target_buses(["bus_2"])
        voice_2 = self.controller._bus_voices["bus_2"]
        self.controller.unregister_bus("bus_2")
        self.assertNotIn("bus_2", self.controller._bus_voices)


class TestBroadcastRingIntegration(unittest.TestCase):
    """Integration test suite for multi-bus broadcast ring, drift control, epochs, and pacing."""

    def test_drift_convergence(self) -> None:
        """Simulate bus B clock 0.1% slower (skip mix_into every 1000 iter) over 20000 ticks.
        Assert resyncs == 0, underruns == 0 after warm-up, and final lag within +/- 2 frames of target.
        """
        controller = BackgroundAudioController(target_rate=48000, channels=2, start_producer=False)
        num_samples = 48000 * 250
        ramp = np.linspace(0.0, 1.0, num_samples, dtype=np.float32)
        multi = np.column_stack([ramp, ramp])
        controller._active_audio = LoadedTrackAudio(
            index=0,
            path="long_ramp.wav",
            multi=multi,
            mono=ramp,
            duration_seconds=250.0,
            num_samples=num_samples,
        )
        controller._current_index = 0
        controller._playlist = [MagicMock()]
        controller._playing = True
        controller.register_bus("bus_A")
        controller.register_bus("bus_B")
        controller.set_target_buses(["bus_A", "bus_B"])

        # Warm up
        controller._tick_once()
        dummy = np.zeros(480, dtype=np.float32)
        controller.mix_into(dummy, mono=True, bus_id="bus_A")
        controller.mix_into(dummy, mono=True, bus_id="bus_B")
        controller._tick_once()

        voice_A = controller._bus_voices["bus_A"]
        voice_B = controller._bus_voices["bus_B"]
        warmup_underruns_A = voice_A.underruns
        warmup_underruns_B = voice_B.underruns

        out_A = np.zeros(480, dtype=np.float32)
        out_B = np.zeros(480, dtype=np.float32)

        for i in range(20000):
            controller._tick_once()
            controller.mix_into(out_A, mono=True, bus_id="bus_A")
            if i % 1000 != 999:
                controller.mix_into(out_B, mono=True, bus_id="bus_B")

        self.assertEqual(voice_A.resyncs, 0)
        self.assertEqual(voice_B.resyncs, 0)
        self.assertEqual(voice_A.underruns, warmup_underruns_A)
        self.assertEqual(voice_B.underruns, warmup_underruns_B)

        final_lag_B_frames = (controller._ring.write_pos - voice_B.read_pos) / 480.0
        self.assertLessEqual(
            abs(final_lag_B_frames - _TARGET_LAG_FRAMES),
            2.0,
            f"Final lag of B ({final_lag_B_frames:.2f}) not within +/- 2 frames of {_TARGET_LAG_FRAMES}",
        )
        controller.close()

    def test_seek_and_track_change_start_new_epoch(self) -> None:
        """Seek and track change start a new epoch; next mixed samples come from new position for all buses."""
        controller = BackgroundAudioController(target_rate=48000, channels=2, start_producer=False)
        num_samples = 48000 * 10
        ramp = np.arange(num_samples, dtype=np.float32)
        multi = np.column_stack([ramp, ramp])
        controller._active_audio = LoadedTrackAudio(
            index=0,
            path="long_track.wav",
            multi=multi,
            mono=ramp,
            duration_seconds=10.0,
            num_samples=num_samples,
        )
        controller._current_index = 0
        controller._playlist = [MagicMock()]
        controller._playing = True
        controller.register_bus("bus_1")
        controller.register_bus("bus_2")
        controller.set_target_buses(["bus_1", "bus_2"])

        # Warm up
        controller._tick_once()
        dummy = np.zeros(480, dtype=np.float32)
        controller.mix_into(dummy, mono=True, bus_id="bus_1")
        controller.mix_into(dummy, mono=True, bus_id="bus_2")
        controller._tick_once()

        gen0 = controller._ring.epoch.generation

        # Seek to 2.0 seconds (sample 96000)
        controller.seek(2.0)
        controller._tick_once()

        self.assertGreater(controller._ring.epoch.generation, gen0)
        self.assertEqual(controller._ring.epoch.track_origin, 96000)

        out1 = np.zeros(480, dtype=np.float32)
        out2 = np.zeros(480, dtype=np.float32)
        controller.mix_into(out1, mono=True, bus_id="bus_1")
        controller.mix_into(out2, mono=True, bus_id="bus_2")

        # Mixed samples must be around sample 96000 (new position), not old ring content
        self.assertGreaterEqual(out1[0], 96000.0)
        self.assertGreaterEqual(out2[0], 96000.0)
        controller.close()

    def test_retarget_buses_resync_and_stop_consumption(self) -> None:
        """Retargeting adds bus -> resyncs to live position (resyncs unchanged, epoch_seen reset); removing stops consumption."""
        controller = BackgroundAudioController(target_rate=48000, channels=2, start_producer=False)
        num_samples = 48000 * 5
        ramp = np.arange(num_samples, dtype=np.float32)
        controller._active_audio = LoadedTrackAudio(
            index=0,
            path="track.wav",
            multi=np.column_stack([ramp, ramp]),
            mono=ramp,
            duration_seconds=5.0,
            num_samples=num_samples,
        )
        controller._current_index = 0
        controller._playlist = [MagicMock()]
        controller._playing = True
        controller.register_bus("bus_1")
        controller.register_bus("bus_2")
        controller.set_target_buses(["bus_1"])

        # Warm up bus_1 and run 5 ticks
        controller._tick_once()
        dummy = np.zeros(480, dtype=np.float32)
        controller.mix_into(dummy, mono=True, bus_id="bus_1")
        for _ in range(5):
            controller._tick_once()
            controller.mix_into(dummy, mono=True, bus_id="bus_1")

        # Now target both bus_1 and bus_2
        controller.set_target_buses(["bus_1", "bus_2"])
        voice2 = controller._bus_voices["bus_2"]
        self.assertGreater(voice2.flush_gen, voice2.flush_seen)

        # Mix bus_2 -> resyncs to live position without incrementing resyncs
        out2 = np.zeros(480, dtype=np.float32)
        controller.mix_into(out2, mono=True, bus_id="bus_2")
        self.assertEqual(voice2.resyncs, 0)
        self.assertIs(voice2.epoch_seen, controller._ring.epoch)
        self.assertGreater(out2[0], 0.0)

        # Untarget bus_1 -> consumption stops
        controller.set_target_buses(["bus_2"])
        voice1 = controller._bus_voices["bus_1"]
        pos_before = voice1.read_pos
        out1 = np.zeros(480, dtype=np.float32)
        controller.mix_into(out1, mono=True, bus_id="bus_1")
        self.assertEqual(voice1.read_pos, pos_before)
        np.testing.assert_allclose(out1, 0.0)
        controller.close()

    def test_idle_and_demand_pacing(self) -> None:
        """IDLE mode paces playhead in real time; DEMAND mode never advances > _TARGET_LAG_FRAMES + 1 ahead of reader."""
        controller = BackgroundAudioController(target_rate=48000, channels=2, start_producer=False)
        num_samples = 48000 * 5
        ramp = np.arange(num_samples, dtype=np.float32)
        controller._active_audio = LoadedTrackAudio(
            index=0,
            path="track.wav",
            multi=np.column_stack([ramp, ramp]),
            mono=ramp,
            duration_seconds=5.0,
            num_samples=num_samples,
        )
        controller._current_index = 0
        controller._playlist = [MagicMock()]
        controller._playing = True

        # IDLE mode with no voices: simulate 10 ticks spaced by 10 ms
        current_time = 1000.0
        with patch("time.monotonic") as mock_time:
            mock_time.return_value = current_time
            controller._tick_once()

            for _ in range(9):
                current_time += 0.010
                mock_time.return_value = current_time
                controller._tick_once()

        self.assertEqual(controller._position, 10 * 480)

        # Register voice and consume
        controller.register_bus("bus_1")
        controller.set_target_buses(["bus_1"])
        controller._tick_once()
        dummy = np.zeros(480, dtype=np.float32)
        controller.mix_into(dummy, mono=True, bus_id="bus_1")

        # Demand mode: call _tick_once() multiple times without consumer advancing
        voice1 = controller._bus_voices["bus_1"]
        for _ in range(10):
            controller._tick_once()

        max_allowed_write = voice1.read_pos + (_TARGET_LAG_FRAMES + 1) * 480
        self.assertLessEqual(controller._ring.write_pos, max_allowed_write + 480)
        controller.close()

    def test_global_volume_per_voice_ramp_and_unscaled_ring(self) -> None:
        """Global volume ramps per voice; ring remains unscaled float; monitor frame gets scaled copy."""
        controller = BackgroundAudioController(target_rate=48000, channels=2, start_producer=False)
        num_samples = 48000
        mono = np.ones(num_samples, dtype=np.float32)
        multi = np.ones((num_samples, 2), dtype=np.float32)
        controller._active_audio = LoadedTrackAudio(
            index=0,
            path="unity.wav",
            multi=multi,
            mono=mono,
            duration_seconds=1.0,
            num_samples=num_samples,
        )
        controller._current_index = 0
        controller._playlist = [MagicMock()]
        controller._playing = True
        controller.register_bus("bus_1")
        controller.set_target_buses(["bus_1"])

        # Enable monitor mock
        controller._monitor = MagicMock()
        controller._monitor.is_enabled = True

        # Warm up
        controller._tick_once()
        dummy = np.zeros(480, dtype=np.float32)
        controller.mix_into(dummy, mono=True, bus_id="bus_1")
        controller._tick_once()

        # Consume frame so consumer advances
        controller.mix_into(dummy, mono=True, bus_id="bus_1")

        # Change volume to 0.5
        controller.set_volume(0.5)
        controller._tick_once()

        # Verify ring data remains unscaled (1.0)
        np.testing.assert_allclose(controller._ring.data[:480], 1.0, atol=1e-5)

        # Verify monitor received scaled copy
        self.assertTrue(controller._monitor.push_frame.called)
        pushed_frame = controller._monitor.push_frame.call_args[0][0]
        self.assertAlmostEqual(float(pushed_frame[0, 0]), 1.0, places=2)
        self.assertAlmostEqual(float(pushed_frame[-1, 0]), 0.5, places=2)

        # Verify voice mixes with smooth ramp
        out = np.zeros(480, dtype=np.float32)
        controller.mix_into(out, mono=True, bus_id="bus_1")
        expected_ramp = np.linspace(1.0, 0.5, 480, dtype=np.float32)
        np.testing.assert_allclose(out, expected_ramp, rtol=1e-5, atol=1e-5)
        controller.close()


if __name__ == "__main__":
    unittest.main()
