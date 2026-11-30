"""Unified unit tests for core device management: AudioDeviceManager and InputDeviceMonitor.

Validates:
- Composable input/output stream initialization and WASAPI settings
- Atomic stream teardown on partial initialization failure
- Input device disconnect detection and reconnection state machine
- Automatic fallback device selection and seamless restoration to original mic
"""

from __future__ import annotations

import unittest
from unittest.mock import MagicMock, patch

from core.device_manager import AudioDeviceManager
from core.device_monitor import DeviceState, InputDeviceMonitor


class DummyConfig:
    def get(self, section: str, key: str):
        if section == "audio" and key == "stream_dtype":
            return "float32"
        if section == "audio" and key == "stream_latency":
            return "low"
        if section == "device" and key == "host_api_name":
            return "WASAPI"
        return None


class TestAudioDeviceManager(unittest.TestCase):
    """AudioDeviceManager stream factory and error isolation."""

    def setUp(self) -> None:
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

    @patch("core.device_manager.sd.OutputStream")
    @patch("core.device_manager.sd.InputStream")
    def test_create_streams_success(self, mock_input_stream, mock_output_stream) -> None:
        mock_input = MagicMock()
        mock_output = MagicMock()
        mock_input_stream.return_value = mock_input
        mock_output_stream.return_value = mock_output

        in_s, out_s = self.mgr.create_streams(1, 2, self.stream_config, MagicMock(), MagicMock())
        self.assertEqual(in_s, mock_input)
        self.assertEqual(out_s, mock_output)
        mock_input.close.assert_not_called()

    @patch("core.device_manager.sd.OutputStream")
    @patch("core.device_manager.sd.InputStream")
    def test_output_failure_cleans_up_input(self, mock_input_stream, mock_output_stream) -> None:
        mock_input = MagicMock()
        mock_input_stream.return_value = mock_input
        mock_output_stream.side_effect = RuntimeError("WASAPI output init failed")

        with self.assertRaises(RuntimeError):
            self.mgr.create_streams(1, 2, self.stream_config, MagicMock(), MagicMock())
        mock_input.close.assert_called_once()

    def test_reinit_refused_while_any_stream_open_and_not_pruned(self) -> None:
        """Verify re-init is refused if any stream is registered and open (even if active=False)."""
        mock_stream = MagicMock()
        mock_stream.active = False
        mock_stream.closed = False

        self.mgr.register_stream(mock_stream)
        self.assertTrue(self.mgr.has_active_streams)
        self.assertEqual(self.mgr.open_streams_count, 1)

        # Calling has_active_streams multiple times must never prune the stream
        self.assertTrue(self.mgr.has_active_streams)
        self.assertIn(mock_stream, self.mgr._open_streams)

        # Re-initialization must be refused
        with patch("core.device_manager.sd._terminate") as mock_term:
            reinit_res = self.mgr.reinitialize_portaudio_if_idle()
            self.assertFalse(reinit_res)
            mock_term.assert_not_called()

        # Unregister after close allows re-init
        self.mgr.unregister_stream(mock_stream)
        self.assertFalse(self.mgr.has_active_streams)

    def test_reinit_succeeds_when_idle(self) -> None:
        """Verify reinitialize_portaudio_if_idle succeeds and re-enumerates when no streams are open."""
        with (
            patch("core.device_manager.sd._terminate") as mock_term,
            patch("core.device_manager.sd._initialize") as mock_init,
            patch.object(self.mgr, "refresh_device_catalog"),
        ):
            ok = self.mgr.reinitialize_portaudio_if_idle()
            self.assertTrue(ok)
            mock_term.assert_called_once()
            mock_init.assert_called_once()


class TestInputDeviceMonitorLifecycle(unittest.TestCase):
    """Device disconnect, fallback, and reconnect state machine."""

    def setUp(self) -> None:
        self.device_mgr = MagicMock()
        self.device_mgr.default_host_api_index.return_value = 0
        self.device_mgr.get_clean_device_list.return_value = ([], [])
        self.engine = MagicMock()
        self.engine.input_stream = MagicMock()
        self.engine.input_stream.active = True
        self.engine.input_stream.closed = False
        self.stream_config = {
            "input_rate": 48000.0,
            "output_rate": 48000.0,
            "input_block": 480,
            "output_block": 480,
            "in_channels": 1,
            "out_channels": 2,
        }

    @patch("core.device_monitor.sd.query_devices")
    def test_initial_state_connected(self, mock_query) -> None:
        mock_query.return_value = {"name": "Primary Mic"}
        monitor = InputDeviceMonitor(
            self.device_mgr,
            original_device_id=1,
            stream_config=self.stream_config,
            engine=self.engine,
            poll_interval_ms=50,
        )
        self.assertEqual(monitor.state, DeviceState.CONNECTED)
        self.assertEqual(monitor.active_device_name, "Primary Mic")

    @patch("core.device_monitor.sd.query_devices")
    def test_disconnect_triggers_reconnecting_state(self, mock_query) -> None:
        mock_query.return_value = {"name": "Primary Mic"}
        monitor = InputDeviceMonitor(
            self.device_mgr,
            original_device_id=1,
            stream_config=self.stream_config,
            engine=self.engine,
            poll_interval_ms=50,
        )

        # Simulate device disconnection and failure trigger
        monitor.on_stream_finished()
        monitor._handle_stream_failure()
        self.assertIn(monitor.state, (DeviceState.LOST, DeviceState.RECONNECTING))
