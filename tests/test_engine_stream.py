"""Unit tests for AudioEngine.replace_input_stream and stream lifecycle."""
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
        self.assertEqual(len(self.config._listeners), initial_listeners + 1)
        engine2.stop()
        self.assertEqual(len(self.config._listeners), initial_listeners)

    def test_factory_reset_and_preset_change_reset_engine_state(self):
        self.engine._reset_requested.clear()
        self.config.factory_reset()
        self.assertTrue(self.engine._reset_requested.is_set())

        self.engine._reset_requested.clear()
        self.config.apply_preset("Default")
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

    def test_default_bus_instantiation(self):
        self.assertEqual(self.engine.active_bus_id, "bus_1")
        self.assertIn("bus_1", self.engine.bus_pipelines)
        self.assertIs(self.engine._pipelines, self.engine.bus_pipelines["bus_1"])

    def test_add_bus_and_switch(self):
        new_bus_id = self.config.add_bus("Secondary Bus")
        self.assertIsNotNone(new_bus_id)
        # Accessing or switching to the new bus creates and activates its pipelines
        self.config.set_active_bus(new_bus_id)
        self.assertEqual(self.engine.active_bus_id, new_bus_id)
        self.assertIn(new_bus_id, self.engine.bus_pipelines)
        self.assertIs(self.engine._pipelines, self.engine.bus_pipelines[new_bus_id])

    def test_bus_pipeline_chain_isolation(self):
        bus_2_id = self.config.add_bus("Aux Bus")
        self.assertIn(bus_2_id, self.engine.bus_pipelines)

        # Set bus_1 chain to only highpass
        self.config.set("buses.bus_1.dsp.chain", ["highpass"])
        bus_1_chain = [getattr(f, "filter_key", getattr(f, "filter_id", None)) for f in self.engine.bus_pipelines["bus_1"][0].active_chain]
        self.assertEqual(bus_1_chain, ["highpass"])

        # Set bus_2 chain to compressor and limiter
        self.config.set(f"buses.{bus_2_id}.dsp.chain", ["compressor", "limiter"])
        bus_2_chain = [getattr(f, "filter_key", getattr(f, "filter_id", None)) for f in self.engine.bus_pipelines[bus_2_id][0].active_chain]
        self.assertEqual(bus_2_chain, ["compressor", "limiter"])

        # bus_1 chain should remain strictly untouched
        bus_1_chain_after = [getattr(f, "filter_key", getattr(f, "filter_id", None)) for f in self.engine.bus_pipelines["bus_1"][0].active_chain]
        self.assertEqual(bus_1_chain_after, ["highpass"])

    def test_delete_bus_cleans_pipeline(self):
        bus_2_id = self.config.add_bus("Temp Bus")
        self.assertIn(bus_2_id, self.engine.bus_pipelines)

        self.config.delete_bus(bus_2_id)
        self.assertNotIn(bus_2_id, self.engine.bus_pipelines)
        self.assertEqual(self.engine.active_bus_id, "bus_1")

    def test_concurrent_multi_bus_engines(self):
        bus_2_id = self.config.add_bus("Parallel Bus")
        engine_2 = AudioEngine(self.stream_config, self.config, bus_id=bus_2_id)
        try:
            self.assertEqual(self.engine.bus_id, "bus_1")
            self.assertEqual(engine_2.bus_id, bus_2_id)
            self.assertTrue(self.engine.running.is_set())
            self.assertTrue(engine_2.running.is_set())
        finally:
            engine_2.stop()


if __name__ == "__main__":
    unittest.main()

