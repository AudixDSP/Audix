import time
import unittest
from unittest.mock import MagicMock

from core.engine import AudioEngine


from utils.config import ConfigManager


class TestEngineStreamManagement(unittest.TestCase):
    def setUp(self):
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
        self.engine = AudioEngine(self.stream_config, self.config)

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
        # AudioEngine (+1) and its owned fallback BackgroundAudioController (+1) subscribe
        self.assertEqual(len(self.config._listeners), initial_listeners + 2)
        engine2.stop()
        self.assertEqual(len(self.config._listeners), initial_listeners)

    def test_factory_reset_resets_engine_state(self):
        self.engine._reset_requested.clear()
        self.config.factory_reset()
        self.assertTrue(self.engine._reset_requested.is_set())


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
        self.stream_config = {
            "input_rate": 48000.0,
            "output_rate": 48000.0,
            "input_block": 480,
            "output_block": 480,
            "in_channels": 1,
            "out_channels": 2,
        }
        self.engine = AudioEngine(self.stream_config, self.config)

    def tearDown(self):
        self.engine.stop()
        self.config.factory_reset()
        self.config.close()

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
            bus_2_chain = [getattr(f, "filter_key", getattr(f, "filter_id", None)) for f in engine_2._pipelines[0].active_chain]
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

            # Change engine 1 via method
            self.engine.adjust_input_gain(0.4)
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


if __name__ == "__main__":
    unittest.main()

