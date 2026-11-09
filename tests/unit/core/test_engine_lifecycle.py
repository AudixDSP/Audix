"""Unit tests for EngineLifecycle."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import sounddevice as sd

from core.engine_lifecycle import EngineLifecycle
from utils.config import ConfigManager


class TestEngineLifecycle(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.config_path = Path(self.tmp.name) / "config.json"
        self.config = ConfigManager.load(config_path=self.config_path)
        self.mock_dm = MagicMock()
        self.on_started = MagicMock()
        self.on_failed = MagicMock()
        self.on_stopped = MagicMock()

    def tearDown(self):
        self.tmp.cleanup()

    def test_resolve_devices_delegates_to_device_manager(self):
        """_resolve_devices delegates device resolution cleanly to AudioDeviceManager."""
        lifecycle = EngineLifecycle(
            self.config,
            self.mock_dm,
            on_started=self.on_started,
            on_failed=self.on_failed,
            on_stopped=self.on_stopped,
        )
        try:
            self.mock_dm.resolve_input_device.return_value = 1
            self.mock_dm.resolve_output_device.return_value = 2

            resolved_in, resolved_out = lifecycle._resolve_devices("bus_1", 10, 20)
            self.assertEqual(resolved_in, 1)
            self.assertEqual(resolved_out, 2)
            self.mock_dm.resolve_input_device.assert_called_once()
            self.mock_dm.resolve_output_device.assert_called_once()
        finally:
            lifecycle.close()

    def test_start_portaudio_error_reports_to_on_failed(self):
        """Opening stream failure due to PortAudioError reports exact error and logs ERROR."""
        lifecycle = EngineLifecycle(
            self.config,
            self.mock_dm,
            on_started=self.on_started,
            on_failed=self.on_failed,
            on_stopped=self.on_stopped,
        )
        try:
            self.mock_dm.resolve_input_device.return_value = 1
            self.mock_dm.resolve_output_device.return_value = 2
            self.mock_dm.get_stream_config.return_value = {
                "in_channels": 1,
                "out_channels": 1,
                "input_rate": 48000,
                "output_rate": 48000,
                "input_block": 480,
                "output_block": 480,
            }
            self.mock_dm.create_streams.side_effect = sd.PortAudioError("Device unavailable")

            with self.assertLogs("core.engine_lifecycle", level="ERROR") as cm:
                lifecycle.start("bus_1", 1, 2, wait=True, timeout=2.0)

            self.on_failed.assert_called_once()
            bus_id, err_msg = self.on_failed.call_args[0]
            self.assertEqual(bus_id, "bus_1")
            self.assertIn("Device unavailable", err_msg)
            self.assertTrue(any("Audio stream open / engine start failed" in m for m in cm.output))
        finally:
            lifecycle.close()

    def test_stop_cleans_up_and_calls_on_stopped(self):
        """stop() deterministically stops and notifies on_stopped."""
        lifecycle = EngineLifecycle(
            self.config,
            self.mock_dm,
            on_started=self.on_started,
            on_failed=self.on_failed,
            on_stopped=self.on_stopped,
        )
        try:
            mock_engine = MagicMock()
            mock_in_stream = MagicMock()
            mock_out_stream = MagicMock()
            with lifecycle._lock:
                lifecycle._engines["bus_1"] = mock_engine
                lifecycle._in_streams["bus_1"] = mock_in_stream
                lifecycle._out_streams["bus_1"] = mock_out_stream

            res = lifecycle.stop("bus_1", wait=True, timeout=2.0)
            self.assertTrue(res)
            mock_engine.stop.assert_called_once()
            mock_in_stream.stop.assert_called_once()
            mock_out_stream.stop.assert_called_once()
            self.on_stopped.assert_called_once_with("bus_1")
        finally:
            lifecycle.close()


if __name__ == "__main__":
    unittest.main()
