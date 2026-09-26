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


if __name__ == "__main__":
    unittest.main()
