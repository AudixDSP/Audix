"""Unit tests for InputDeviceMonitor reconnection state machine and lifecycle."""
import time
import unittest
from unittest.mock import MagicMock, patch

from core.device_monitor import DeviceState, InputDeviceMonitor


class DummyConfig:
    def get(self, section, key):
        if section == "audio" and key == "stream_dtype":
            return "float32"
        if section == "audio" and key == "stream_latency":
            return "low"
        if section == "device" and key == "host_api_name":
            return "WASAPI"
        return None


class TestInputDeviceMonitor(unittest.TestCase):
    def setUp(self):
        self.device_mgr = MagicMock()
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
    def test_initial_state_connected(self, mock_query):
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
        self.assertEqual(monitor.active_device_id, 1)
        self.assertEqual(monitor.original_device_id, 1)
        self.assertEqual(monitor.original_device_name, "Primary Mic")

    @patch("core.device_monitor.sd.query_devices")
    def test_stream_failure_does_not_switch_to_other_devices(self, mock_query):
        """When input stream fails, monitor must NOT switch to other clean or default devices."""
        mock_query.return_value = {"name": "Primary Mic"}

        self.device_mgr.default_host_api_index.return_value = 0
        # Device 1 is absent, but other devices 2 and 3 are available
        self.device_mgr.get_clean_device_list.return_value = (
            {2: "Other Mic 2", 3: "Other Mic 3"},
            {},
        )

        monitor = InputDeviceMonitor(
            self.device_mgr,
            original_device_id=1,
            stream_config=self.stream_config,
            engine=self.engine,
            poll_interval_ms=20,
        )

        monitor.on_stream_finished()
        monitor.start()
        time.sleep(0.08)
        monitor.stop()

        # Must not switch to device 2 or 3
        self.assertEqual(monitor.state, DeviceState.RECONNECTING)
        self.assertEqual(monitor.active_device_id, 1)
        self.device_mgr.create_input_stream.assert_not_called()

    @patch("core.device_monitor.sd.query_devices")
    def test_stream_failure_reconnects_when_original_device_reappears(self, mock_query):
        """When the original device reappears, the monitor reconnects and restores the stream."""
        mock_query.return_value = {"name": "Primary Mic"}

        self.device_mgr.default_host_api_index.return_value = 0

        # Phase 1: Device 1 is missing
        self.device_mgr.get_clean_device_list.return_value = (
            {2: "Other Mic"},
            {},
        )

        monitor = InputDeviceMonitor(
            self.device_mgr,
            original_device_id=1,
            stream_config=self.stream_config,
            engine=self.engine,
            poll_interval_ms=20,
        )

        monitor.on_stream_finished()
        monitor.start()
        time.sleep(0.06)

        self.assertEqual(monitor.state, DeviceState.RECONNECTING)
        self.device_mgr.create_input_stream.assert_not_called()

        # Phase 2: Device 1 is reconnected!
        self.device_mgr.get_clean_device_list.return_value = (
            {1: "Primary Mic", 2: "Other Mic"},
            {},
        )
        mock_restored_stream = MagicMock()
        mock_restored_stream.active = True
        mock_restored_stream.closed = False
        self.device_mgr.create_input_stream.return_value = mock_restored_stream

        time.sleep(0.08)
        monitor.stop()

        self.assertEqual(monitor.state, DeviceState.CONNECTED)
        self.assertEqual(monitor.active_device_id, 1)
        self.assertEqual(monitor.active_device_name, "Primary Mic")
        self.device_mgr.create_input_stream.assert_called_once_with(
            1,
            self.stream_config,
            self.engine.input_callback,
            finished_callback=monitor.on_stream_finished,
        )
        mock_restored_stream.start.assert_called_once()
        self.engine.replace_input_stream.assert_called_with(mock_restored_stream)

    @patch("core.device_monitor.sd.query_devices")
    def test_reconnect_by_name_when_device_id_changes(self, mock_query):
        """If USB reconnects with a different device ID, match and reconnect by device name."""
        mock_query.return_value = {"name": "Primary Mic"}

        self.device_mgr.default_host_api_index.return_value = 0
        # Reconnected with new ID 5
        self.device_mgr.get_clean_device_list.return_value = (
            {5: "Primary Mic", 2: "Other Mic"},
            {},
        )

        mock_restored_stream = MagicMock()
        mock_restored_stream.active = True
        mock_restored_stream.closed = False
        self.device_mgr.create_input_stream.return_value = mock_restored_stream

        monitor = InputDeviceMonitor(
            self.device_mgr,
            original_device_id=1,
            stream_config=self.stream_config,
            engine=self.engine,
            poll_interval_ms=20,
        )

        monitor.on_stream_finished()
        monitor.start()
        time.sleep(0.08)
        monitor.stop()

        self.assertEqual(monitor.state, DeviceState.CONNECTED)
        self.assertEqual(monitor.active_device_id, 5)
        self.assertEqual(monitor.active_device_name, "Primary Mic")
        self.device_mgr.create_input_stream.assert_called_once()
        self.assertEqual(self.device_mgr.create_input_stream.call_args[0][0], 5)

    @patch("core.device_monitor.sd.query_devices")
    def test_fail_state_when_retries_exhausted(self, mock_query):
        """When retries are exhausted without original device recovery, enter FAILED state."""
        mock_query.return_value = {"name": "Primary Mic"}

        self.device_mgr.default_host_api_index.return_value = None
        self.device_mgr.list_host_apis.return_value = []
        # No matching device available
        self.device_mgr.get_clean_device_list.return_value = ({}, {})

        monitor = InputDeviceMonitor(
            self.device_mgr,
            original_device_id=1,
            stream_config=self.stream_config,
            engine=self.engine,
            poll_interval_ms=20,
            max_retries=2,
        )

        monitor.on_stream_finished()
        monitor.start()
        time.sleep(0.12)
        monitor.stop()

        self.assertEqual(monitor.state, DeviceState.FAILED)

    @patch("core.device_monitor.sd.query_devices")
    def test_stream_creation_failure_does_not_raise_unbound_variable(self, mock_query):
        """When device_manager.create_input_stream raises, handle gracefully without UnboundLocalError."""
        mock_query.return_value = {"name": "Primary Mic"}
        self.device_mgr.default_host_api_index.return_value = 0
        self.device_mgr.get_clean_device_list.return_value = ({1: "Primary Mic"}, {})
        self.device_mgr.create_input_stream.side_effect = RuntimeError("PortAudio device open error")

        monitor = InputDeviceMonitor(
            self.device_mgr,
            original_device_id=1,
            stream_config=self.stream_config,
            engine=self.engine,
            poll_interval_ms=20,
            max_retries=1,
        )

        monitor.on_stream_finished()
        # Trigger single failure handling step directly
        monitor._handle_stream_failure()
        self.assertEqual(monitor.state, DeviceState.FAILED)


if __name__ == "__main__":
    unittest.main()
