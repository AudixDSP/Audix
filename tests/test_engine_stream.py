import time
import threading
import unittest
from unittest.mock import MagicMock, patch

from core.device_mgr import AudioDeviceManager
from core.engine import AudioEngine


from utils.config import ConfigManager


class TestEngineStreamManagement(unittest.TestCase):
    def setUp(self):
        self.config = ConfigManager.load()
        self.config.factory_reset()
        self.device_mgr = AudioDeviceManager.get_instance(self.config)
        self.stream_config = {
            "input_rate": 48000.0,
            "output_rate": 48000.0,
            "input_block": 480,
            "output_block": 480,
            "in_channels": 1,
            "out_channels": 2,
        }
        self.engine = AudioEngine(self.stream_config, self.config, device_manager=self.device_mgr)

    def tearDown(self):
        self.engine.stop()
        self.config.factory_reset()
        self.config.close()

    def test_replace_input_stream_closes_old_and_resets(self):
        mock_old = MagicMock()
        mock_new = MagicMock()

        self.engine.replace_input_stream(mock_old)
        self.assertEqual(self.engine.input_stream, mock_old)
        mock_old.close.assert_not_called()

        self.engine.replace_input_stream(mock_new)
        self.assertEqual(self.engine.input_stream, mock_new)
        mock_old.stop.assert_called_once()
        mock_old.close.assert_called_once()
        mock_new.close.assert_not_called()

    def test_stop_closes_active_input_stream(self):
        mock_stream = MagicMock()
        self.engine.replace_input_stream(mock_stream)
        self.engine.stop()
        mock_stream.stop.assert_called()
        mock_stream.close.assert_called()
        self.assertIsNone(self.engine.input_stream)

    def test_stop_unsubscribes_from_config_listeners(self):
        initial_listeners = len(self.config._listeners)
        engine2 = AudioEngine(self.stream_config, self.config)
        # AudioEngine (+1) subscribes (no owned fallback BackgroundAudioController created)
        self.assertEqual(len(self.config._listeners), initial_listeners + 1)
        engine2.stop()
        self.assertEqual(len(self.config._listeners), initial_listeners)

    def test_factory_reset_resets_engine_state(self):
        self.engine._reset_requested.clear()
        self.config.factory_reset()
        self.assertTrue(self.engine._reset_requested.is_set())

    def test_output_callback_backlog_trim(self):
        outdata = np.zeros((self.engine.output_block, self.engine.output_channels), dtype=np.float32)
        self.engine.output_callback(outdata, self.engine.output_block, None, 0)
        initial_dropped = self.engine.dropped_frames

        for _ in range(30):
            slot = self.engine.output_queue.reserve_write()
            self.engine.output_queue.commit_write(self.engine.output_block)
        self.assertEqual(self.engine.output_queue.size, 30)

        self.engine.output_callback(outdata, self.engine.output_block, None, 0)
        self.assertLessEqual(self.engine.output_queue.size, 2)
        self.assertGreaterEqual(self.engine.dropped_frames - initial_dropped, 25)

    def test_output_callback_no_drop_below_high_watermark(self):
        outdata = np.zeros((self.engine.output_block, self.engine.output_channels), dtype=np.float32)
        self.engine.output_callback(outdata, self.engine.output_block, None, 0)
        self.engine.output_queue.clear()
        initial_dropped = self.engine.dropped_frames

        for _ in range(3):
            slot = self.engine.output_queue.reserve_write()
            self.engine.output_queue.commit_write(self.engine.output_block)
        self.assertEqual(self.engine.output_queue.size, 3)

        self.engine.output_callback(outdata, self.engine.output_block, None, 0)
        self.assertEqual(self.engine.output_queue.size, 2)
        self.assertEqual(self.engine.dropped_frames, initial_dropped)


from core.buffer import BoundedFrameQueue
import numpy as np


class TestBoundedFrameQueue(unittest.TestCase):
    """Verify lock-free SPSC ring buffer for audio frames."""

    def test_buffer_write_and_read(self) -> None:
        queue = BoundedFrameQueue(capacity=4, frame_shape=(480, 1), dtype=np.float32)

        # Write slot
        slot = queue.reserve_write()
        self.assertEqual(slot.shape, (480, 1))
        slot.fill(0.75)
        committed = queue.commit_write(480)
        self.assertTrue(committed)

        # Read slot
        read_slot, valid_rows = queue.get_nowait()
        self.assertEqual(valid_rows, 480)
        np.testing.assert_allclose(read_slot, 0.75)

    def test_buffer_capacity_exhaustion(self) -> None:
        queue = BoundedFrameQueue(capacity=2, frame_shape=(480, 1), dtype=np.float32)

        # Fill to capacity
        for val in [1.0, 2.0]:
            slot = queue.reserve_write()
            slot.fill(val)
            queue.commit_write(480)

        # Next reserve should return empty slot (queue full)
        full_slot = queue.reserve_write()
        self.assertEqual(full_slot.shape[0], 0)


class TestAudioEngineMultiBus(unittest.TestCase):
    """Verify AudioEngine multi-bus pipeline instantiation, routing, and lifecycle."""

    def setUp(self):
        self.config = ConfigManager.load()
        self.config.factory_reset()
        self.device_mgr = AudioDeviceManager.get_instance(self.config)
        self.stream_config = {
            "input_rate": 48000.0,
            "output_rate": 48000.0,
            "input_block": 480,
            "output_block": 480,
            "in_channels": 1,
            "out_channels": 2,
        }
        self.engine = AudioEngine(self.stream_config, self.config, device_manager=self.device_mgr)

    def tearDown(self):
        self.engine.stop()
        self.config.factory_reset()
        self.config.close()

    def _wait_until(self, predicate, timeout: float = 2.0) -> bool:
        deadline = time.perf_counter() + timeout
        while time.perf_counter() < deadline:
            if predicate():
                return True
            time.sleep(0.01)
        return bool(predicate())

    def test_engine_has_channels_pipelines_with_bus_prefix(self):
        """(a) the engine has exactly channels pipelines, all with prefix buses.<id>.dsp."""
        self.assertEqual(len(self.engine._pipelines), self.engine.channels)
        for pipeline in self.engine._pipelines:
            self.assertEqual(pipeline.dsp_prefix, f"buses.{self.engine.bus_id}.dsp")

        multi_config = {
            "input_rate": 48000.0,
            "output_rate": 48000.0,
            "input_block": 480,
            "output_block": 480,
            "in_channels": 2,
            "out_channels": 2,
        }
        engine_multi = AudioEngine(multi_config, self.config, bus_id="bus_1")
        try:
            self.assertEqual(engine_multi.channels, 2)
            self.assertEqual(len(engine_multi._pipelines), 2)
            for pipeline in engine_multi._pipelines:
                self.assertEqual(pipeline.dsp_prefix, "buses.bus_1.dsp")
        finally:
            engine_multi.stop()

    def test_pipeline_chain_isolation_between_engines(self):
        """(b) two engines on bus_1 and bus_2: writing buses.bus_2.dsp.chain changes only engine 2, writing legacy dsp.chain changes neither."""
        bus_2_id = self.config.add_bus("Aux Bus")
        engine_2 = AudioEngine(self.stream_config, self.config, bus_id=bus_2_id)
        try:
            bus_1_initial = [getattr(f, "filter_key", getattr(f, "filter_id", None)) for f in self.engine._pipelines[0].active_chain]
            bus_2_initial = [getattr(f, "filter_key", getattr(f, "filter_id", None)) for f in engine_2._pipelines[0].active_chain]

            # Writing buses.bus_2.dsp.chain changes only engine 2
            self.config.set(f"buses.{bus_2_id}.dsp.chain", ["compressor", "limiter"])
            input_block = np.zeros((480, engine_2.input_channels), dtype=np.float32)
            for _ in range(3):
                engine_2.input_callback(input_block, 480, None, 0)
                time.sleep(0.01)
            def get_bus_2_chain():
                return [getattr(f, "filter_key", getattr(f, "filter_id", None)) for f in engine_2._pipelines[0].active_chain]
            self.assertTrue(self._wait_until(lambda: get_bus_2_chain() == ["compressor", "limiter"]))
            bus_2_chain = get_bus_2_chain()
            self.assertEqual(bus_2_chain, ["compressor", "limiter"])

            bus_1_chain = [getattr(f, "filter_key", getattr(f, "filter_id", None)) for f in self.engine._pipelines[0].active_chain]
            self.assertEqual(bus_1_chain, bus_1_initial)

            # Writing legacy dsp.chain changes neither engine
            self.config.set("dsp.chain", ["highpass"])
            bus_1_after_legacy = [getattr(f, "filter_key", getattr(f, "filter_id", None)) for f in self.engine._pipelines[0].active_chain]
            bus_2_after_legacy = [getattr(f, "filter_key", getattr(f, "filter_id", None)) for f in engine_2._pipelines[0].active_chain]
            self.assertEqual(bus_1_after_legacy, bus_1_initial)
            self.assertEqual(bus_2_after_legacy, ["compressor", "limiter"])
        finally:
            engine_2.stop()

    def test_per_bus_input_gain_is_independent(self):
        """(c) per-bus input_gain is independent."""
        bus_2_id = self.config.add_bus("Aux Bus")
        engine_2 = AudioEngine(self.stream_config, self.config, bus_id=bus_2_id)
        try:
            self.assertEqual(self.engine.input_gain, 1.0)
            self.assertEqual(engine_2.input_gain, 1.0)

            # Change engine_2 via config
            self.config.set(f"buses.{bus_2_id}.engine.input_gain", 1.8)
            self.assertEqual(engine_2.input_gain, 1.8)
            self.assertEqual(self.engine.input_gain, 1.0)

            # Change engine 1 via property
            self.engine.input_gain = 1.4
            self.assertEqual(self.engine.input_gain, 1.4)
            self.assertEqual(engine_2.input_gain, 1.8)
        finally:
            engine_2.stop()

    def test_add_and_delete_bus_never_kills_worker(self):
        """(d) config.add_bus() / delete_bus() while the worker runs never kills the worker thread."""
        self.assertTrue(self.engine.worker.is_alive())

        bus_2_id = self.config.add_bus("Temp Bus")
        time.sleep(0.05)
        self.assertTrue(self.engine.worker.is_alive())

        engine_2 = AudioEngine(self.stream_config, self.config, bus_id=bus_2_id)
        try:
            self.assertTrue(engine_2.worker.is_alive())

            # Deleting bus_2 while both workers run must not kill either worker thread
            self.config.delete_bus(bus_2_id)
            time.sleep(0.05)
            self.assertTrue(self.engine.worker.is_alive())
            self.assertTrue(engine_2.worker.is_alive())
        finally:
            engine_2.stop()

    def test_factory_reset_keeps_worker_alive(self):
        """(e) factory_reset keeps the worker alive."""
        self.assertTrue(self.engine.worker.is_alive())
        self.config.factory_reset()
        time.sleep(0.05)
        self.assertTrue(self.engine.worker.is_alive())


class TestLoopbackReferenceLifecycle(unittest.TestCase):
    """Verify lazy speaker loopback stream lifecycle and Tier-2 thread safety."""

    def setUp(self):
        self.config = ConfigManager.load()
        self.config.factory_reset()
        self.device_mgr = AudioDeviceManager.get_instance(self.config)
        self.stream_config = {
            "input_rate": 48000.0,
            "output_rate": 48000.0,
            "input_block": 480,
            "output_block": 480,
            "in_channels": 1,
            "out_channels": 2,
        }

    def _create_engine(self, bus_id: str | None = None) -> AudioEngine:
        return AudioEngine(
            self.stream_config,
            self.config,
            bus_id=bus_id,
            device_manager=self.device_mgr,
        )

    def tearDown(self):
        self.config.factory_reset()
        self.config.close()

    def _make_mock_stream(self):
        mock_stream = MagicMock()
        mock_stream.samplerate = 48000
        mock_stream.channels = 1
        mock_stream.blocksize = 480
        return mock_stream

    def _wait_until(self, predicate, timeout: float = 2.0) -> bool:
        deadline = time.perf_counter() + timeout
        while time.perf_counter() < deadline:
            if predicate():
                return True
            time.sleep(0.01)
        return bool(predicate())

    @patch.object(AudioDeviceManager, "create_loopback_stream")
    def test_default_config_never_calls_create_loopback_stream(self, mock_create):
        """1. A fresh engine with the default config (no AEC) never calls create_loopback_stream."""
        mock_create.return_value = self._make_mock_stream()
        engine = self._create_engine()
        try:
            mock_create.assert_not_called()
            self.assertIsNone(engine.loopback_stream)
        finally:
            engine.stop()

    @patch.object(AudioDeviceManager, "create_loopback_stream")
    def test_aec_enable_disable_lifecycle(self, mock_create):
        """2. Setting chain to include webrtc_aec and enabled=True opens loopback; disabling or removing closes it."""
        mock_stream = self._make_mock_stream()
        mock_create.return_value = mock_stream

        engine = self._create_engine(bus_id="bus_1")
        try:
            mock_create.assert_not_called()
            self.assertIsNone(engine.loopback_stream)

            # Enable AEC in chain and config
            self.config.set("buses.bus_1.dsp.chain", ["webrtc_aec"])
            self.config.set("buses.bus_1.dsp.webrtc_aec.enabled", True)

            self.assertTrue(self._wait_until(lambda: engine.loopback_stream is not None))
            mock_create.assert_called_once()
            mock_stream.start.assert_called_once()
            self.assertEqual(engine.loopback_stream, mock_stream)
            self.assertTrue(engine._pipelines[0].needs_far_end_reference)

            # Disabling it calls stream.stop() and stream.close()
            self.config.set("buses.bus_1.dsp.webrtc_aec.enabled", False)
            self.assertTrue(self._wait_until(lambda: engine.loopback_stream is None))
            mock_stream.stop.assert_called_once()
            mock_stream.close.assert_called_once()
            self.assertIsNone(engine.loopback_stream)
            self.assertFalse(engine._pipelines[0].needs_far_end_reference)

            # Re-enabling opens stream again
            mock_stream.reset_mock()
            self.config.set("buses.bus_1.dsp.webrtc_aec.enabled", True)
            self.assertTrue(self._wait_until(lambda: engine.loopback_stream is not None))
            self.assertEqual(mock_create.call_count, 2)
            mock_stream.start.assert_called_once()
            self.assertEqual(engine.loopback_stream, mock_stream)

            # Removing from chain calls stream.stop() and stream.close()
            mock_stream.reset_mock()
            self.config.set("buses.bus_1.dsp.chain", ["highpass"])
            self.assertTrue(self._wait_until(lambda: engine.loopback_stream is None))
            mock_stream.stop.assert_called_once()
            mock_stream.close.assert_called_once()
            self.assertIsNone(engine.loopback_stream)
        finally:
            engine.stop()

    @patch.object(AudioDeviceManager, "create_loopback_stream")
    def test_multibus_aec_isolation(self, mock_create):
        """3. Two engines on different buses: enabling AEC on bus_1 does not start a stream on bus_2."""
        mock_stream = self._make_mock_stream()
        mock_create.return_value = mock_stream

        bus_2_id = self.config.add_bus("Aux Bus")
        engine_1 = self._create_engine(bus_id="bus_1")
        engine_2 = self._create_engine(bus_id=bus_2_id)
        try:
            mock_create.assert_not_called()
            self.assertIsNone(engine_1.loopback_stream)
            self.assertIsNone(engine_2.loopback_stream)

            # Enable AEC on bus_1 only
            self.config.set("buses.bus_1.dsp.chain", ["webrtc_aec"])
            self.config.set("buses.bus_1.dsp.webrtc_aec.enabled", True)

            self.assertTrue(self._wait_until(lambda: engine_1.loopback_stream is not None))
            mock_create.assert_called_once()
            self.assertEqual(engine_1.loopback_stream, mock_stream)
            self.assertIsNone(engine_2.loopback_stream)
        finally:
            engine_2.stop()
            engine_1.stop()

    def test_input_callback_produces_output_with_aec_off(self):
        """4. Feed frames through engine.input_callback with AEC off and ensure output is produced (no regression)."""
        engine = self._create_engine(bus_id="bus_1")
        try:
            input_block = np.ones((480, engine.input_channels), dtype=np.float32) * 0.5
            engine.input_callback(input_block, 480, None, 0)
            slot, valid = engine.output_queue.get(timeout=2.0)
            self.assertEqual(valid, 480)
            self.assertGreater(float(np.max(np.abs(slot[:valid]))), 0.0)
        finally:
            engine.stop()

    @patch.object(AudioDeviceManager, "create_loopback_stream")
    def test_loopback_reference_buffer_and_reset(self, mock_create):
        """Verify _LoopbackReference on_audio, fetch_frame, and reset invariants."""
        mock_stream = self._make_mock_stream()
        mock_create.return_value = mock_stream

        self.config.set("buses.bus_1.dsp.chain", ["webrtc_aec"])
        self.config.set("buses.bus_1.dsp.webrtc_aec.enabled", True)
        engine = self._create_engine(bus_id="bus_1")
        try:
            self.assertTrue(self._wait_until(lambda: engine._loopback_ref is not None))
            ref = engine._loopback_ref
            self.assertIsNotNone(ref)
            # Empty queue returns None
            self.assertIsNone(ref.fetch_frame())

            # Push audio through on_audio
            ref_input = np.ones((480, 1), dtype=np.float32) * 0.3
            ref.on_audio(ref_input, 480, None, 0)
            fetched = ref.fetch_frame()
            self.assertIsNotNone(fetched)
            np.testing.assert_allclose(fetched, 0.3, atol=1e-4)

            # Multiple chunks in queue should not overflow accumulator
            for _ in range(6):
                ref.on_audio(ref_input, 480, None, 0)
            fetched_burst = ref.fetch_frame()
            self.assertIsNotNone(fetched_burst)
            self.assertEqual(fetched_burst.shape, (480,))

            # Push another chunk and verify reset clears state
            ref.on_audio(ref_input, 480, None, 0)
            ref.reset()
            self.assertEqual(ref.queue.size, 0)
            self.assertEqual(ref._accum_length, 0)
            self.assertEqual(ref._accum_head, 0)
            self.assertIsNone(ref.fetch_frame())
        finally:
            engine.stop()

    @patch.object(AudioDeviceManager, "create_loopback_stream")
    def test_failing_creator_latches_and_does_not_block_ui(self, mock_create):
        """1. Failing creator (raises, counts calls, sleeps 0.3 s): enable AEC.
        Assert config.set returns in < 100 ms, wait for 1 call, then perform 10 unrelated
        changes and assert call count is still 1.
        """
        call_count = 0

        def failing_create(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            time.sleep(0.3)
            raise RuntimeError("WASAPI loopback not supported")

        mock_create.side_effect = failing_create

        engine = self._create_engine(bus_id="bus_1")
        try:
            self.config.set("buses.bus_1.dsp.chain", ["webrtc_aec"])
            t0 = time.perf_counter()
            self.config.set("buses.bus_1.dsp.webrtc_aec.enabled", True)
            elapsed = time.perf_counter() - t0
            self.assertLess(elapsed, 0.1)

            self.assertTrue(self._wait_until(lambda: call_count == 1))
            self.assertTrue(self._wait_until(lambda: engine._loopback_failed))

            for i in range(10):
                self.config.set("buses.bus_1.dsp.compressor.threshold_db", -20.0 - i)

            self.assertEqual(call_count, 1)
        finally:
            engine.stop()

    @patch.object(AudioDeviceManager, "create_loopback_stream")
    def test_failure_retry_on_disable_enable(self, mock_create):
        """2. After that failure, disable AEC, then enable it again: exactly one more attempt."""
        call_count = 0

        def failing_create(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            time.sleep(0.05)
            raise RuntimeError("WASAPI loopback not supported")

        mock_create.side_effect = failing_create

        engine = self._create_engine(bus_id="bus_1")
        try:
            self.config.set("buses.bus_1.dsp.chain", ["webrtc_aec"])
            self.config.set("buses.bus_1.dsp.webrtc_aec.enabled", True)

            self.assertTrue(self._wait_until(lambda: call_count == 1))
            self.assertTrue(self._wait_until(lambda: engine._loopback_failed))

            self.config.set("buses.bus_1.dsp.webrtc_aec.enabled", False)
            self.assertFalse(engine._loopback_failed)

            self.config.set("buses.bus_1.dsp.webrtc_aec.enabled", True)
            self.assertTrue(self._wait_until(lambda: call_count == 2))
            self.assertTrue(self._wait_until(lambda: engine._loopback_failed))
            self.assertEqual(call_count, 2)
        finally:
            engine.stop()

    @patch.object(AudioDeviceManager, "create_loopback_stream")
    def test_device_index_change_retries_after_failure(self, mock_create):
        """3. Changing device.loopback_device_index after a failure triggers exactly one more attempt."""
        call_count = 0

        def failing_create(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            time.sleep(0.05)
            raise RuntimeError("WASAPI loopback not supported")

        mock_create.side_effect = failing_create

        engine = self._create_engine(bus_id="bus_1")
        try:
            self.config.set("buses.bus_1.dsp.chain", ["webrtc_aec"])
            self.config.set("buses.bus_1.dsp.webrtc_aec.enabled", True)

            self.assertTrue(self._wait_until(lambda: call_count == 1))
            self.assertTrue(self._wait_until(lambda: engine._loopback_failed))

            self.config.set("device.loopback_device_index", 2)
            self.assertTrue(self._wait_until(lambda: call_count == 2))
            self.assertTrue(self._wait_until(lambda: engine._loopback_failed))
            self.assertEqual(call_count, 2)
        finally:
            engine.stop()

    @patch.object(AudioDeviceManager, "create_loopback_stream")
    def test_successful_creator_opens_and_closes(self, mock_create):
        """4. Successful creator: engine.loopback_stream becomes non-None; disabling AEC closes it."""
        mock_stream = self._make_mock_stream()
        mock_create.return_value = mock_stream

        engine = self._create_engine(bus_id="bus_1")
        try:
            self.config.set("buses.bus_1.dsp.chain", ["webrtc_aec"])
            self.config.set("buses.bus_1.dsp.webrtc_aec.enabled", True)

            self.assertTrue(self._wait_until(lambda: engine.loopback_stream is not None))
            self.assertEqual(engine.loopback_stream, mock_stream)

            self.config.set("buses.bus_1.dsp.webrtc_aec.enabled", False)
            self.assertTrue(self._wait_until(lambda: engine.loopback_stream is None))
            mock_stream.stop.assert_called_once()
            mock_stream.close.assert_called_once()
        finally:
            engine.stop()

    @patch.object(AudioDeviceManager, "create_loopback_stream")
    def test_stop_while_open_in_progress_discards_stream(self, mock_create):
        """5. engine.stop() while an open is still in progress: the late stream is stopped/closed and loopback_stream stays None."""
        mock_stream = self._make_mock_stream()
        started_event = threading.Event()
        release_event = threading.Event()

        def slow_create(*args, **kwargs):
            started_event.set()
            release_event.wait(timeout=2.0)
            return mock_stream

        mock_create.side_effect = slow_create

        engine = self._create_engine(bus_id="bus_1")
        self.config.set("buses.bus_1.dsp.chain", ["webrtc_aec"])
        self.config.set("buses.bus_1.dsp.webrtc_aec.enabled", True)

        self.assertTrue(started_event.wait(timeout=2.0))
        engine.stop()
        release_event.set()

        self.assertTrue(self._wait_until(lambda: not engine._loopback_opening))
        self.assertIsNone(engine.loopback_stream)
        mock_stream.stop.assert_called()
        mock_stream.close.assert_called()

    @patch.object(AudioDeviceManager, "create_loopback_stream")
    def test_aec_configured_reference_device_drives_loopback_stream(self, mock_create):
        """AEC reference device setting directly drives create_loopback_stream target device."""
        mock_stream = self._make_mock_stream()
        mock_create.return_value = mock_stream

        self.config.set("buses.bus_1.dsp.webrtc_aec.reference_device", "Speakers (Realtek Audio)")
        self.config.set("buses.bus_1.dsp.chain", ["webrtc_aec"])
        self.config.set("buses.bus_1.dsp.webrtc_aec.enabled", True)

        engine = self._create_engine(bus_id="bus_1")
        try:
            self.assertTrue(self._wait_until(lambda: engine.loopback_stream is not None))
            mock_create.assert_called_once()
            _, kwargs = mock_create.call_args
            self.assertEqual(kwargs.get("device_index"), "Speakers (Realtek Audio)")
        finally:
            engine.stop()

    @patch.object(AudioDeviceManager, "create_loopback_stream")
    def test_aec_reference_device_change_restarts_loopback_stream(self, mock_create):
        """Changing webrtc_aec.reference_device dynamically restarts loopback stream with the new device."""
        stream_1 = self._make_mock_stream()
        stream_2 = self._make_mock_stream()
        mock_create.side_effect = [stream_1, stream_2]

        self.config.set("buses.bus_1.dsp.webrtc_aec.reference_device", "Speakers (Realtek Audio)")
        self.config.set("buses.bus_1.dsp.chain", ["webrtc_aec"])
        self.config.set("buses.bus_1.dsp.webrtc_aec.enabled", True)

        engine = self._create_engine(bus_id="bus_1")
        try:
            self.assertTrue(self._wait_until(lambda: engine.loopback_stream is stream_1))
            self.assertEqual(mock_create.call_count, 1)

            # Change reference device
            self.config.set("buses.bus_1.dsp.webrtc_aec.reference_device", "Headphones (Realtek Audio)")
            self.assertTrue(self._wait_until(lambda: engine.loopback_stream is stream_2))
            self.assertEqual(mock_create.call_count, 2)
            stream_1.stop.assert_called_once()
            stream_1.close.assert_called_once()

            # Verify the second call received the new device
            _, kwargs2 = mock_create.call_args_list[1]
            self.assertEqual(kwargs2.get("device_index"), "Headphones (Realtek Audio)")
        finally:
            engine.stop()


class TestEngineChainTransitionAtomicity(unittest.TestCase):
    """Verify frame-boundary commit, retiring crossfade, and inter-channel atomicity."""

    def setUp(self):
        self.config = ConfigManager.load()
        self.config.factory_reset()
        self.stream_config = {
            "input_rate": 48000.0,
            "output_rate": 48000.0,
            "input_block": 480,
            "output_block": 480,
            "in_channels": 2,
            "out_channels": 2,
        }
        self.engine = AudioEngine(self.stream_config, self.config, bus_id="bus_1")

    def tearDown(self):
        self.engine.stop()
        self.config.factory_reset()
        self.config.close()

    def _wait_until(self, predicate, timeout: float = 2.0) -> bool:
        deadline = time.perf_counter() + timeout
        while time.perf_counter() < deadline:
            if predicate():
                return True
            time.sleep(0.005)
        return bool(predicate())

    def test_1_remove_active_filter_crossfades_and_commits_after_one_frame(self):
        """1. Remove an active filter via config.set: immediately target_chain lacks it;
        after the audio thread processed one frame active_chain lacks it on every channel pipeline;
        and the frame processed while it was retiring went through the crossfade (no hard cut:
        the output difference between consecutive samples at the transition is bounded by the crossfade slope)."""
        self.config.set("buses.bus_1.dsp.highpass.cutoff_hz", 1000.0)
        self.config.set("buses.bus_1.dsp.highpass.enabled", True)
        self.config.set("buses.bus_1.dsp.chain", ["highpass"])

        for p in self.engine._pipelines:
            p.filters_by_id["highpass"].warm_up()

        dc_input = np.ones((480, 2), dtype=np.float32) * 0.5
        for _ in range(5):
            self.engine.input_callback(dc_input.copy(), 480, None, 0)
            slot, valid = self.engine.output_queue.get(timeout=2.0)

        self.assertLess(float(np.max(np.abs(slot[:valid]))), 0.05)

        # 1. Remove highpass from chain via config.set
        self.config.set("buses.bus_1.dsp.chain", [])

        # Immediately, target_chain on every pipeline lacks it
        for p in self.engine._pipelines:
            self.assertEqual(len(p.target_chain), 0)

        # 2. Feed exactly one frame while it is retiring
        self.engine.input_callback(dc_input.copy(), 480, None, 0)
        retiring_slot, valid_retiring = self.engine.output_queue.get(timeout=2.0)
        self.assertEqual(valid_retiring, 480)
        retiring_out = retiring_slot[:480, :]

        # The retiring frame went through the crossfade
        self.assertLess(float(np.abs(retiring_out[0, 0])), 0.05)
        self.assertGreater(float(retiring_out[-1, 0]), 0.40)
        diffs = np.abs(np.diff(retiring_out[:, 0]))
        max_step = float(np.max(diffs))
        self.assertLess(max_step, 0.02, f"Expected bounded crossfade slope, got step {max_step}")

        # 3. Feed next frame: now active_chain lacks it on every channel pipeline
        self.engine.input_callback(dc_input.copy(), 480, None, 0)
        post_slot, valid_post = self.engine.output_queue.get(timeout=2.0)
        self.assertEqual(valid_post, 480)

        for p in self.engine._pipelines:
            self.assertEqual(len(p.active_chain), 0)

        np.testing.assert_allclose(post_slot[:480, :], dc_input, atol=1e-5)

    def test_2_channel_atomicity_zero_violations_during_rapid_chain_toggling(self):
        """2. Channel atomicity: wrap each channel pipeline's process to record whether both channel
        pipelines have identical chain sequences at call time; feed frames continuously from a helper
        thread while toggling the chain 200 times; assert zero violations."""
        violations = []
        p0 = self.engine._pipelines[0]
        p1 = self.engine._pipelines[1]

        orig_process_0 = p0.process
        orig_process_1 = p1.process

        def check_chains():
            c0 = tuple(getattr(f, "filter_key", getattr(f, "filter_id", id(f))) for f in p0.active_chain)
            c1 = tuple(getattr(f, "filter_key", getattr(f, "filter_id", id(f))) for f in p1.active_chain)
            if c0 != c1:
                violations.append((c0, c1))

        def wrapped_process_0(frame, *args, **kwargs):
            check_chains()
            return orig_process_0(frame, *args, **kwargs)

        def wrapped_process_1(frame, *args, **kwargs):
            check_chains()
            return orig_process_1(frame, *args, **kwargs)

        p0.process = wrapped_process_0
        p1.process = wrapped_process_1

        stop_feeding = threading.Event()

        def feeder():
            block = np.zeros((480, 2), dtype=np.float32)
            while not stop_feeding.is_set():
                self.engine.input_callback(block, 480, None, 0)
                time.sleep(0.001)

        t_feed = threading.Thread(target=feeder, daemon=True)
        t_feed.start()

        chain_options = [
            ["highpass", "noise_gate"],
            ["noise_gate", "compressor"],
            ["highpass"],
            ["compressor", "limiter"],
            [],
        ]

        try:
            for i in range(200):
                self.config.set("buses.bus_1.dsp.chain", chain_options[i % len(chain_options)])
                time.sleep(0.001)
        finally:
            stop_feeding.set()
            t_feed.join(timeout=2.0)

        self.assertEqual(len(violations), 0, f"Detected channel chain skew violations: {violations[:5]}")

    def test_3_rapid_remove_add_remove_ends_in_last_state(self):
        """3. A rapid remove / add / remove sequence ends in the state of the LAST request."""
        self.config.set("buses.bus_1.dsp.chain", ["highpass", "noise_gate", "compressor"])
        input_block = np.zeros((480, 2), dtype=np.float32)
        for _ in range(3):
            self.engine.input_callback(input_block, 480, None, 0)
            time.sleep(0.005)

        self.config.set("buses.bus_1.dsp.chain", ["highpass", "compressor"])
        self.config.set("buses.bus_1.dsp.chain", ["highpass", "noise_gate", "compressor"])
        self.config.set("buses.bus_1.dsp.chain", ["compressor"])

        for p in self.engine._pipelines:
            self.assertEqual([getattr(f, "filter_key", getattr(f, "filter_id", None)) for f in p.target_chain], ["compressor"])

        def all_pipelines_committed():
            return all(
                [getattr(f, "filter_key", getattr(f, "filter_id", None)) for f in p.active_chain] == ["compressor"]
                for p in self.engine._pipelines
            )

        deadline = time.perf_counter() + 2.0
        while time.perf_counter() < deadline:
            self.engine.input_callback(input_block, 480, None, 0)
            if all_pipelines_committed():
                break
            time.sleep(0.01)

        self.assertTrue(all_pipelines_committed())
        for p in self.engine._pipelines:
            self.assertEqual(
                [getattr(f, "filter_key", getattr(f, "filter_id", None)) for f in p.active_chain],
                ["compressor"],
            )

    def test_4_no_extra_threads_or_timers_for_chain_changes(self):
        """4. The engine creates no extra threads or timers for chain changes
        (compare threading.active_count() before and after 50 chain changes)."""
        time.sleep(0.05)
        before_count = threading.active_count()

        for i in range(50):
            target = ["highpass", "compressor"] if i % 2 == 0 else ["noise_gate"]
            self.config.set("buses.bus_1.dsp.chain", target)

        time.sleep(0.05)
        after_count = threading.active_count()
        self.assertEqual(
            after_count,
            before_count,
            f"Thread leak detected: before={before_count}, after={after_count}",
        )


if __name__ == "__main__":
    unittest.main()

