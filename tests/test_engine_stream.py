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


if __name__ == "__main__":
    unittest.main()
