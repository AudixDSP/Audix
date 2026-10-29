"""Tests for Task 4: Glitch resilience, adaptive output jitter buffer, and backlog processing."""
from __future__ import annotations

import unittest
import queue
import time
import numpy as np

from core.engine import AudioEngine
from utils.config import ConfigManager


class TestEngineResilience(unittest.TestCase):
    def setUp(self) -> None:
        self.config = ConfigManager.load()
        self.config.factory_reset()
        self.stream_config = {
            "input_rate": 48000.0,
            "output_rate": 48000.0,
            "input_block": 480,
            "output_block": 480,
            "in_channels": 1,
            "out_channels": 2,
        }
        self.engine = AudioEngine(self.stream_config, self.config, bus_id="bus_1")
        # Ensure bypass chain so audio passes cleanly without alteration
        self.config.set("buses.bus_1.dsp.chain", [])

    def tearDown(self) -> None:
        self.engine.stop()
        self.config.factory_reset()
        self.config.close()

    def test_1_input_backlog_within_cap_fully_processed(self) -> None:
        """A backlog of 6 input blocks (cap 8) is fully processed without drops."""
        self.engine.stop()  # Stop worker thread for deterministic manual driving
        self.engine.input_queue.clear()
        self.engine.output_queue.clear()
        self.engine._input_backlog_max_frames = 8

        # Enqueue 6 distinct blocks with known DC values
        for i in range(6):
            slot = self.engine.input_queue.reserve_write()
            val = float(i + 1) * 0.1
            slot[:480, 0] = val
            self.engine.input_queue.commit_write(480)

        self.assertEqual(self.engine.input_queue.size, 6)
        initial_drops = self.engine.dropped_frames

        # Run backlog processor
        self.engine._process_input_backlog()

        # No frames should have been dropped
        self.assertEqual(self.engine.dropped_frames, initial_drops)
        self.assertEqual(self.engine._input_overflow_drops, 0)
        self.assertEqual(self.engine.input_queue.size, 6)

        # Process all 6 frames through mono pipeline
        for _ in range(6):
            chunk, rows = self.engine.input_queue.get_nowait()
            self.engine._process_mono(chunk, rows)

        self.assertEqual(self.engine.output_queue.size, 6)
        # Verify sequential ordering in output queue
        for i in range(6):
            expected_val = float(i + 1) * 0.1
            slot, count = self.engine.output_queue.get_nowait()
            self.assertEqual(count, 480)
            np.testing.assert_allclose(slot[:count, 0], expected_val, atol=1e-5)

    def test_2_input_backlog_exceeding_cap_drops_oldest_to_half(self) -> None:
        """A backlog of 20 blocks with cap 8: oldest dropped down to 4, drops counted exactly."""
        self.engine.stop()
        self.engine.input_queue.clear()
        self.engine.output_queue.clear()
        self.engine._input_backlog_max_frames = 8

        # Enqueue 20 blocks with sequence tags
        for i in range(20):
            slot = self.engine.input_queue.reserve_write()
            slot[:480, 0] = float(i)
            self.engine.input_queue.commit_write(480)

        self.assertEqual(self.engine.input_queue.size, 20)
        initial_drops = self.engine.dropped_frames

        # Process input backlog: 20 > 8, should drop down to 8 // 2 = 4
        self.engine._process_input_backlog()

        expected_dropped = 20 - 4
        self.assertEqual(self.engine.input_queue.size, 4)
        self.assertEqual(self.engine.dropped_frames - initial_drops, expected_dropped)
        self.assertEqual(self.engine._input_overflow_drops, expected_dropped)

        # Remaining blocks must be 16, 17, 18, 19 in order
        for idx in range(16, 20):
            chunk, rows = self.engine.input_queue.get_nowait()
            self.assertEqual(rows, 480)
            np.testing.assert_allclose(chunk[:rows, 0], float(idx), atol=1e-5)

    def test_3_output_not_primed_emits_silence_until_target(self) -> None:
        """Output callback emits silence and does not consume until queue.size >= target; then primes and plays."""
        self.engine.output_queue.clear()
        self.engine._out_primed = False
        self.engine._out_target = 2

        # 1. Feed 1 frame (less than target of 2)
        slot = self.engine.output_queue.reserve_write()
        slot[:480, :] = 0.75
        self.engine.output_queue.commit_write(480)
        self.assertEqual(self.engine.output_queue.size, 1)

        outdata = np.zeros((480, 2), dtype=np.float32)
        self.engine.output_callback(outdata, 480, None, 0)

        # Must emit silence and NOT consume the frame
        np.testing.assert_allclose(outdata, 0.0)
        self.assertFalse(self.engine._out_primed)
        self.assertEqual(self.engine.output_queue.size, 1)

        # 2. Feed second frame so size reaches target (2 >= 2)
        slot2 = self.engine.output_queue.reserve_write()
        slot2[:480, :] = 0.50
        self.engine.output_queue.commit_write(480)
        self.assertEqual(self.engine.output_queue.size, 2)

        self.engine.output_callback(outdata, 480, None, 0)

        # Must prime and play the first queued frame
        self.assertTrue(self.engine._out_primed)
        self.assertEqual(self.engine.output_queue.size, 1)
        np.testing.assert_allclose(outdata, 0.75, atol=1e-5)

    def test_4_underrun_event_behavior_and_saturation(self) -> None:
        """Underrun raises target by 1 up to max, counts once per event, and saturates at max."""
        self.engine.output_queue.clear()
        self.engine._output_prefill_min_frames = 2
        self.engine._output_prefill_max_frames = 4
        self.engine._out_target = 2
        self.engine._out_primed = True  # Primed state

        initial_underruns = self.engine._output_underruns
        outdata = np.zeros((480, 2), dtype=np.float32)

        # Empty queue triggers underrun event
        self.engine.output_callback(outdata, 480, None, 0)
        self.assertEqual(self.engine._output_underruns, initial_underruns + 1)
        self.assertFalse(self.engine._out_primed)
        self.assertEqual(self.engine._out_target, 3)

        # Subsequent callback while unprimed & empty does NOT increment underruns again
        self.engine.output_callback(outdata, 480, None, 0)
        self.assertEqual(self.engine._output_underruns, initial_underruns + 1)
        self.assertFalse(self.engine._out_primed)
        self.assertEqual(self.engine._out_target, 3)

        # Prime again by queuing 3 frames and consuming them to reach empty primed state
        for _ in range(3):
            s = self.engine.output_queue.reserve_write()
            s[:480, :] = 0.1
            self.engine.output_queue.commit_write(480)

        self.engine.output_callback(outdata, 480, None, 0)  # primes and plays frame 1
        self.assertTrue(self.engine._out_primed)
        self.engine.output_callback(outdata, 480, None, 0)  # plays frame 2
        self.engine.output_callback(outdata, 480, None, 0)  # plays frame 3, queue is now empty

        # Next callback: underrun #2, target adapts to 4
        self.engine.output_callback(outdata, 480, None, 0)
        self.assertEqual(self.engine._output_underruns, initial_underruns + 2)
        self.assertEqual(self.engine._out_target, 4)

        # Prime again at target 4
        for _ in range(4):
            s = self.engine.output_queue.reserve_write()
            s[:480, :] = 0.1
            self.engine.output_queue.commit_write(480)

        for _ in range(4):
            self.engine.output_callback(outdata, 480, None, 0)
        self.assertTrue(self.engine._out_primed)

        # Next callback: underrun #3, target saturates at max (4)
        self.engine.output_callback(outdata, 480, None, 0)
        self.assertEqual(self.engine._output_underruns, initial_underruns + 3)
        self.assertEqual(self.engine._out_target, 4)  # Saturated at max=4

    def test_5_quiet_period_adapts_down(self) -> None:
        """After the computed number of callbacks without underrun, target decreases by 1 down to min."""
        self.engine.output_queue.clear()
        self.engine._output_prefill_min_frames = 2
        self.engine._output_prefill_max_frames = 8
        self.engine._out_target = 4
        self.engine._out_primed = True
        self.engine._out_quiet_callbacks = 0
        threshold = self.engine._out_quiet_threshold

        outdata = np.zeros((480, 2), dtype=np.float32)

        # Run threshold - 1 successful callbacks with data
        for _ in range(threshold - 1):
            s = self.engine.output_queue.reserve_write()
            s[:480, :] = 0.2
            self.engine.output_queue.commit_write(480)
            self.engine.output_callback(outdata, 480, None, 0)

        self.assertEqual(self.engine._out_target, 4)

        # The threshold-th callback triggers adaptation down
        s = self.engine.output_queue.reserve_write()
        s[:480, :] = 0.2
        self.engine.output_queue.commit_write(480)
        self.engine.output_callback(outdata, 480, None, 0)
        self.assertEqual(self.engine._out_target, 3)
        self.assertEqual(self.engine._out_quiet_callbacks, 0)

        # Run another threshold callbacks
        for _ in range(threshold):
            s = self.engine.output_queue.reserve_write()
            s[:480, :] = 0.2
            self.engine.output_queue.commit_write(480)
            self.engine.output_callback(outdata, 480, None, 0)

        self.assertEqual(self.engine._out_target, 2)

        # Another threshold callbacks should not decrement below min (2)
        for _ in range(threshold):
            s = self.engine.output_queue.reserve_write()
            s[:480, :] = 0.2
            self.engine.output_queue.commit_write(480)
            self.engine.output_callback(outdata, 480, None, 0)

        self.assertEqual(self.engine._out_target, 2)

    def test_6_output_trim_above_headroom_burst_not_trimmed(self) -> None:
        """Queue size above target + headroom is trimmed to target + 1; a burst of (target + headroom) is not trimmed."""
        self.engine.output_queue.clear()
        self.engine._out_target = 2
        self.engine._output_trim_headroom_frames = 4
        self.engine._out_primed = True
        high_watermark = 2 + 4  # 6

        outdata = np.zeros((480, 2), dtype=np.float32)
        initial_drops = self.engine.dropped_frames
        initial_trim_drops = self.engine._output_trim_drops

        # 1. Enqueue exactly high_watermark (6) frames
        for _ in range(high_watermark):
            s = self.engine.output_queue.reserve_write()
            s[:480, :] = 0.3
            self.engine.output_queue.commit_write(480)

        self.assertEqual(self.engine.output_queue.size, 6)
        self.engine.output_callback(outdata, 480, None, 0)

        # No trim should have occurred (size == high_watermark is allowed)
        self.assertEqual(self.engine.dropped_frames, initial_drops)
        self.assertEqual(self.engine._output_trim_drops, initial_trim_drops)
        # 1 frame was consumed by output_callback, 5 remain
        self.assertEqual(self.engine.output_queue.size, 5)

        # 2. Now queue up to 12 frames (above high_watermark 6)
        for _ in range(7):  # 5 + 7 = 12
            s = self.engine.output_queue.reserve_write()
            s[:480, :] = 0.3
            self.engine.output_queue.commit_write(480)

        self.assertEqual(self.engine.output_queue.size, 12)

        # Output callback trims to target + 1 = 3, then consumes 1 frame -> 2 left
        self.engine.output_callback(outdata, 480, None, 0)

        expected_trim = 12 - 3  # 9
        self.assertEqual(self.engine._output_trim_drops - initial_trim_drops, expected_trim)
        self.assertEqual(self.engine.dropped_frames - initial_drops, expected_trim)
        self.assertEqual(self.engine.output_queue.size, 2)

    def test_7_adaptive_buffering_disabled_target_static(self) -> None:
        """When adaptive_buffering=False: target never changes on underrun or quiet callbacks."""
        self.config.set("audio.adaptive_buffering", False)
        self.assertFalse(self.engine._adaptive_buffering)
        self.assertEqual(self.engine._out_target, self.engine._output_prefill_min_frames)

        target_fixed = self.engine._out_target

        # Trigger underrun
        self.engine._out_primed = True
        self.engine.output_queue.clear()
        outdata = np.zeros((480, 2), dtype=np.float32)
        self.engine.output_callback(outdata, 480, None, 0)

        self.assertEqual(self.engine._out_target, target_fixed)
        self.assertFalse(self.engine._out_primed)

        # Run quiet callbacks
        self.engine._out_primed = True
        for _ in range(self.engine._out_quiet_threshold + 10):
            s = self.engine.output_queue.reserve_write()
            s[:480, :] = 0.1
            self.engine.output_queue.commit_write(480)
            self.engine.output_callback(outdata, 480, None, 0)

        self.assertEqual(self.engine._out_target, target_fixed)

    def test_8_reset_request_clears_queue_preserves_target(self) -> None:
        """Reset request: primed set to False, target preserved, queue cleared."""
        self.engine._out_target = 6
        self.engine._out_primed = True

        for _ in range(4):
            s = self.engine.output_queue.reserve_write()
            s[:480, :] = 0.5
            self.engine.output_queue.commit_write(480)

        self.assertEqual(self.engine.output_queue.size, 4)

        # Trigger output reset
        self.engine._reset_output_requested.set()
        outdata = np.zeros((480, 2), dtype=np.float32)
        self.engine.output_callback(outdata, 480, None, 0)

        self.assertFalse(self.engine._out_primed)
        self.assertEqual(self.engine._out_target, 6)
        self.assertEqual(self.engine.output_queue.size, 0)
        np.testing.assert_allclose(outdata, 0.0)

    def test_9_non_adaptive_equivalent_audio_counter_ramp(self) -> None:
        """With enough prefill and steady frames, output samples equal pipeline output sample-for-sample."""
        self.engine.stop()
        self.engine.input_queue.clear()
        self.engine.output_queue.clear()
        self.engine._out_primed = False
        target = self.engine._out_target  # 2

        # 1. Prefill queue with target frames of silence to establish priming
        for _ in range(target):
            prefill_slot = np.zeros((480, 1), dtype=np.float32)
            self.engine._process_mono(prefill_slot, 480)

        num_frames = 10
        total_samples = num_frames * 480
        ramp_source = (np.arange(total_samples, dtype=np.float32) + 1.0) / float(total_samples)

        outdata = np.zeros((480, 2), dtype=np.float32)
        recorded_samples = []

        # 2. Stream ramp frames steadily (1 processed, 1 consumed per 10 ms cycle)
        for f in range(num_frames):
            frame_data = ramp_source[f * 480:(f + 1) * 480].reshape(-1, 1)
            self.engine._process_mono(frame_data, 480)
            self.engine.output_callback(outdata, 480, None, 0)
            recorded_samples.append(outdata[:, 0].copy())

        # 3. Drain remaining buffered ramp frames
        for _ in range(target):
            self.engine.output_callback(outdata, 480, None, 0)
            recorded_samples.append(outdata[:, 0].copy())

        # The first `target` callbacks output the prefill silence; the subsequent `num_frames` are the ramp
        ramp_reconstructed = np.concatenate(recorded_samples[target:])
        np.testing.assert_allclose(ramp_reconstructed, ramp_source, atol=1e-5)

    def test_10_config_validation_rules(self) -> None:
        """ConfigManager._validate rejects out-of-range or invalid types for all new keys."""
        import copy

        # adaptive_buffering must be bool
        with self.assertRaises(ValueError):
            bad = copy.deepcopy(self.config._settings)
            bad["audio"]["adaptive_buffering"] = "not_a_bool"
            ConfigManager._validate(bad)

        # input_backlog_max_frames: in [2, 32]
        with self.assertRaises(ValueError):
            bad = copy.deepcopy(self.config._settings)
            bad["audio"]["input_backlog_max_frames"] = 1
            ConfigManager._validate(bad)

        with self.assertRaises(ValueError):
            bad = copy.deepcopy(self.config._settings)
            bad["audio"]["input_backlog_max_frames"] = 33
            ConfigManager._validate(bad)

        # output_prefill_min_frames >= 1
        with self.assertRaises(ValueError):
            bad = copy.deepcopy(self.config._settings)
            bad["audio"]["output_prefill_min_frames"] = 0
            ConfigManager._validate(bad)

        # output_prefill_max_frames: >= min and <= 32
        with self.assertRaises(ValueError):
            bad = copy.deepcopy(self.config._settings)
            bad["audio"]["output_prefill_min_frames"] = 5
            bad["audio"]["output_prefill_max_frames"] = 4
            ConfigManager._validate(bad)

        with self.assertRaises(ValueError):
            bad = copy.deepcopy(self.config._settings)
            bad["audio"]["output_prefill_max_frames"] = 33
            ConfigManager._validate(bad)

        # output_trim_headroom_frames: in [1, 16]
        with self.assertRaises(ValueError):
            bad = copy.deepcopy(self.config._settings)
            bad["audio"]["output_trim_headroom_frames"] = 0
            ConfigManager._validate(bad)

        with self.assertRaises(ValueError):
            bad = copy.deepcopy(self.config._settings)
            bad["audio"]["output_trim_headroom_frames"] = 17
            ConfigManager._validate(bad)

        # adapt_down_after_s: in [5, 600]
        with self.assertRaises(ValueError):
            bad = copy.deepcopy(self.config._settings)
            bad["audio"]["adapt_down_after_s"] = 4
            ConfigManager._validate(bad)

        with self.assertRaises(ValueError):
            bad = copy.deepcopy(self.config._settings)
            bad["audio"]["adapt_down_after_s"] = 601
            ConfigManager._validate(bad)

    def test_loopback_accumulator_overflow_resilience(self) -> None:
        """Verify loopback accumulator overflow cannot raise exceptions or drop mic audio."""
        from core.engine import _LoopbackReference

        self.engine.stop()
        self.engine.input_queue.clear()
        self.engine.output_queue.clear()

        ref = _LoopbackReference(
            stream=None,
            target_rate=48000,
            frame_samples=480,
            converter="sinc_fastest",
            capacity=8,
        )

        # Pre-fill ref._accum with non-frame-multiple samples near capacity
        fill_len = ref._accum_capacity - 100
        ref._accum.push(np.full((fill_len,), 0.5, dtype=np.float32))

        # Enqueue multiple full chunks via ref.on_audio(...)
        chunk = np.full((480, 1), 0.7, dtype=np.float32)
        for _ in range(5):
            ref.on_audio(chunk, 480, None, 0)

        self.engine._loopback_ref = ref

        # Call ref.fetch_frame() directly to verify no overflow exception
        fetched = ref.fetch_frame()
        self.assertIsNotNone(fetched)

        # Run a microphone frame through engine._process_frame_stream
        mic_chunk = np.full((480, 1), 0.3, dtype=np.float32)
        self.engine._process_frame_stream(mic_chunk, 480, mono=True)

        # Assert no ValueError was raised and output queue received non-zero audio
        self.assertGreaterEqual(self.engine.output_queue.size, 1)
        out_buf, count = self.engine.output_queue.get_nowait()
        self.assertEqual(count, 480)
        self.assertGreater(np.max(np.abs(out_buf[:count])), 0.0)

        # Simulate unexpected exception during ref.fetch_frame()
        def faulty_fetch():
            raise RuntimeError("unexpected loopback driver crash")

        ref.fetch_frame = faulty_fetch
        ref_fallback = self.engine._fetch_reference_frame()
        self.assertIs(ref_fallback, self.engine._zero_ref_frame)

        # Microphone processing continues uninterrupted despite reference failure
        self.engine._process_frame_stream(mic_chunk, 480, mono=True)
        self.assertGreaterEqual(self.engine.output_queue.size, 1)



if __name__ == "__main__":
    unittest.main()
