"""Unit tests for AudioDeviceManager composable stream creation."""
import unittest
from unittest.mock import MagicMock, patch

from core.device_mgr import AudioDeviceManager


class DummyConfig:
    def get(self, section, key):
        if section == "audio" and key == "stream_dtype":
            return "float32"
        if section == "audio" and key == "stream_latency":
            return "low"
        if section == "device" and key == "host_api_name":
            return "WASAPI"
        return None


class TestAudioDeviceManager(unittest.TestCase):
    def setUp(self):
        self.config = DummyConfig()
        self.mgr = AudioDeviceManager(self.config)
        self.stream_config = {
            "input_rate": 48000.0,
            "output_rate": 48000.0,
            "input_block": 480,
            "output_block": 480,
            "in_channels": 1,
            "out_channels": 2,
        }

    @patch("core.device_mgr.sd.InputStream")
    def test_create_input_stream(self, mock_input_stream):
        mock_input = MagicMock()
        mock_input_stream.return_value = mock_input
        cb = MagicMock()
        fcb = MagicMock()

        stream = self.mgr.create_input_stream(1, self.stream_config, cb, finished_callback=fcb)
        self.assertEqual(stream, mock_input)
        mock_input_stream.assert_called_once_with(
            device=1,
            samplerate=48000.0,
            blocksize=480,
            dtype="float32",
            channels=1,
            callback=cb,
            latency="low",
            finished_callback=fcb,
        )

    @patch("core.device_mgr.sd.OutputStream")
    def test_create_output_stream(self, mock_output_stream):
        mock_output = MagicMock()
        mock_output_stream.return_value = mock_output
        cb = MagicMock()
        fcb = MagicMock()

        stream = self.mgr.create_output_stream(2, self.stream_config, cb, finished_callback=fcb)
        self.assertEqual(stream, mock_output)
        mock_output_stream.assert_called_once_with(
            device=2,
            samplerate=48000.0,
            blocksize=480,
            dtype="float32",
            channels=2,
            callback=cb,
            latency="low",
            finished_callback=fcb,
        )

    @patch("core.device_mgr.sd.OutputStream")
    @patch("core.device_mgr.sd.InputStream")
    def test_create_streams_success(self, mock_input_stream, mock_output_stream):
        mock_input = MagicMock()
        mock_output = MagicMock()
        mock_input_stream.return_value = mock_input
        mock_output_stream.return_value = mock_output
        in_cb = MagicMock()
        out_cb = MagicMock()

        in_s, out_s = self.mgr.create_streams(1, 2, self.stream_config, in_cb, out_cb)
        self.assertEqual(in_s, mock_input)
        self.assertEqual(out_s, mock_output)
        mock_input.close.assert_not_called()

    @patch("core.device_mgr.sd.OutputStream")
    @patch("core.device_mgr.sd.InputStream")
    def test_create_streams_output_failure_closes_input(self, mock_input_stream, mock_output_stream):
        mock_input = MagicMock()
        mock_input_stream.return_value = mock_input
        mock_output_stream.side_effect = RuntimeError("Failed to open output device")
        in_cb = MagicMock()
        out_cb = MagicMock()

        with self.assertRaises(RuntimeError):
            self.mgr.create_streams(1, 2, self.stream_config, in_cb, out_cb)

        mock_input.close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
