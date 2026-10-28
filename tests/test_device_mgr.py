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

    @patch("core.device_mgr.sd.query_hostapis")
    def test_default_input_and_output_device_index_from_host_api(self, mock_hostapis):
        mock_hostapis.return_value = [
            {"name": "MME", "default_input_device": 1, "default_output_device": 2},
            {"name": "Windows WASAPI", "default_input_device": 10, "default_output_device": 20},
        ]
        in_idx = self.mgr.default_input_device_index()
        out_idx = self.mgr.default_output_device_index()
        self.assertEqual(in_idx, 10)
        self.assertEqual(out_idx, 20)

    @patch("core.device_mgr.sd.query_devices")
    @patch("core.device_mgr.sd.query_hostapis")
    def test_default_device_name_fallback(self, mock_hostapis, mock_query_devices):
        mock_hostapis.return_value = [
            {"name": "Windows WASAPI", "default_input_device": -1, "default_output_device": -1},
        ]
        mock_query_devices.side_effect = lambda *args, **kwargs: (
            {"name": "My USB Mic"} if kwargs.get("kind") == "input"
            else [
                {"name": "Unrelated", "hostapi": 0, "max_input_channels": 2},
                {"name": "My USB Mic (WASAPI)", "hostapi": 0, "max_input_channels": 2},
            ]
        )
        in_idx = self.mgr.default_input_device_index()
        self.assertEqual(in_idx, 1)

    def test_singleton_get_instance_and_reset(self):
        AudioDeviceManager.reset_instance()
        inst1 = AudioDeviceManager.get_instance(self.config)
        inst2 = AudioDeviceManager.get_instance(self.config)
        self.assertIs(inst1, inst2)
        AudioDeviceManager.reset_instance()
        inst3 = AudioDeviceManager.get_instance(self.config)
        self.assertIsNot(inst1, inst3)
        AudioDeviceManager.reset_instance()

    def test_default_device_index_invalid_kind_raises(self):
        with self.assertRaises(ValueError):
            self.mgr._default_device_index("invalid_kind")

    @patch("core.device_mgr.sd.query_devices")
    def test_hotplug_detection_triggers_listener_on_change(self, mock_query):
        # Initial snapshot
        mock_query.return_value = [
            {"index": 0, "name": "Built-in Mic", "max_input_channels": 2, "max_output_channels": 0, "hostapi": 0}
        ]
        mgr = AudioDeviceManager(self.config)
        callback_called = []
        mgr.subscribe_device_changes(lambda: callback_called.append(True))

        # Re-query with no changes -> returns False, callback not called
        changed = mgr.refresh_devices()
        self.assertFalse(changed)
        self.assertEqual(len(callback_called), 0)

        # Plug in new device
        mock_query.return_value = [
            {"index": 0, "name": "Built-in Mic", "max_input_channels": 2, "max_output_channels": 0, "hostapi": 0},
            {"index": 1, "name": "USB Headset", "max_input_channels": 2, "max_output_channels": 2, "hostapi": 0},
        ]
        changed = mgr.refresh_devices()
        self.assertTrue(changed)
        self.assertEqual(len(callback_called), 1)

        # Unsubscribe
        mgr.unsubscribe_device_changes(callback_called.append)


if __name__ == "__main__":
    unittest.main()
