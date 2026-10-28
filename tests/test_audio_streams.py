"""Unit tests for utils/audio_streams.py safe stream cleanup helper."""
import unittest
from unittest.mock import MagicMock, patch

from utils.audio_streams import stop_and_close


class TestAudioStreams(unittest.TestCase):
    def test_stop_and_close_none(self):
        # Should not raise exception
        stop_and_close(None, "none stream")

    def test_stop_and_close_sounddevice_success(self):
        stream = MagicMock()
        stop_and_close(stream, "test stream")
        stream.stop.assert_called_once()
        stream.close.assert_called_once()

    def test_stop_and_close_pyaudio_stream(self):
        stream = MagicMock(spec=["stop_stream", "close"])
        stop_and_close(stream, "pyaudio stream")
        stream.stop_stream.assert_called_once()
        stream.close.assert_called_once()

    @patch("utils.audio_streams._logger.warning")
    def test_stop_raises_close_still_called(self, mock_warn):
        stream = MagicMock()
        stream.stop.side_effect = RuntimeError("device unplugged during stop")
        stop_and_close(stream, "unplugged stream")
        stream.stop.assert_called_once()
        stream.close.assert_called_once()
        mock_warn.assert_called_once()
        self.assertIn("Failed to stop", mock_warn.call_args[0][0])

    @patch("utils.audio_streams._logger.warning")
    def test_close_raises_logged(self, mock_warn):
        stream = MagicMock()
        stream.close.side_effect = OSError("portaudio close failure")
        stop_and_close(stream, "failing close stream")
        stream.stop.assert_called_once()
        stream.close.assert_called_once()
        mock_warn.assert_called_once()
        self.assertIn("Failed to close", mock_warn.call_args[0][0])

    @patch("utils.audio_streams._logger.warning")
    def test_both_raise_both_logged(self, mock_warn):
        stream = MagicMock()
        stream.stop.side_effect = RuntimeError("stop failed")
        stream.close.side_effect = OSError("close failed")
        stop_and_close(stream, "both failing stream")
        self.assertEqual(mock_warn.call_count, 2)


if __name__ == "__main__":
    unittest.main()
