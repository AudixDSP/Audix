"""Unit tests for InputDeviceMonitor failover state machine and lifecycle."""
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
        self.assertFalse(monitor.is_using_backup_device)
        self.assertEqual(monitor.active_device_name, "Primary Mic")
        self.assertEqual(monitor.active_device_id, 1)
        self.assertEqual(monitor.original_device_id, 1)
        self.assertEqual(monitor.original_device_name, "Primary Mic")

    @patch("core.device_monitor.sd.default")
    @patch("core.device_monitor.sd.query_devices")
    def test_failover_to_default_backup_device(self, mock_query, mock_default):
        mock_query.return_value = {"name": "Primary Mic"}
        mock_default.device = [2, 0]

        # Host API index 0
        self.device_mgr.default_host_api_index.return_value = 0
        self.device_mgr.list_host_apis.return_value = [
            {"index": 0, "name": "WASAPI", "default_input_device": 2, "default_output_device": 0}
        ]
        # Clean inputs when primary fails: device 2 (default backup), device 3 (other backup)
        self.device_mgr.get_clean_device_list.return_value = (
            {2: "Default USB Mic", 3: "Internal Mic"},
            {},
        )

        mock_backup_stream = MagicMock()
        mock_backup_stream.active = True
        mock_backup_stream.closed = False
        self.device_mgr.create_input_stream.return_value = mock_backup_stream

        monitor = InputDeviceMonitor(
            self.device_mgr,
            original_device_id=1,
            stream_config=self.stream_config,
            engine=self.engine,
            poll_interval_ms=20,
        )

        # Trigger stream failure via finished callback
        monitor.on_stream_finished()
        monitor.start()

        time.sleep(0.1)
        monitor.stop()

        self.assertTrue(monitor.is_using_backup_device)
        self.assertEqual(monitor.active_device_id, 2)
        self.assertEqual(monitor.active_device_name, "Default USB Mic")
        self.assertEqual(monitor.state, DeviceState.CONNECTED)
        self.engine.replace_input_stream.assert_called_with(mock_backup_stream)
        mock_backup_stream.start.assert_called_once()

    @patch("core.device_monitor.sd.default")
    @patch("core.device_monitor.sd.query_devices")
    def test_failover_to_first_clean_device_when_no_default(self, mock_query, mock_default):
        mock_query.return_value = {"name": "Primary Mic"}
        mock_default.device = [-1, -1]

        self.device_mgr.default_host_api_index.return_value = None
        self.device_mgr.list_host_apis.return_value = []
        # Clean inputs: device 4, device 5 (primary device 1 is absent)
        self.device_mgr.get_clean_device_list.return_value = (
            {4: "Clean Mic 4", 5: "Clean Mic 5"},
            {},
        )

        mock_backup_stream = MagicMock()
        mock_backup_stream.active = True
        mock_backup_stream.closed = False
        self.device_mgr.create_input_stream.return_value = mock_backup_stream

        monitor = InputDeviceMonitor(
            self.device_mgr,
            original_device_id=1,
            stream_config=self.stream_config,
            engine=self.engine,
            poll_interval_ms=20,
        )

        monitor.on_stream_finished()
        monitor.start()
        time.sleep(0.1)
        monitor.stop()

        self.assertTrue(monitor.is_using_backup_device)
        self.assertEqual(monitor.active_device_id, 4)
        self.assertEqual(monitor.active_device_name, "Clean Mic 4")
        self.assertEqual(monitor.state, DeviceState.CONNECTED)

    @patch("core.device_monitor.sd.default")
    @patch("core.device_monitor.sd.query_devices")
    def test_failover_retries_next_candidate_if_first_fails(self, mock_query, mock_default):
        mock_query.return_value = {"name": "Primary Mic"}
        mock_default.device = [2, 0]

        self.device_mgr.default_host_api_index.return_value = 0
        self.device_mgr.list_host_apis.return_value = [
            {"index": 0, "name": "WASAPI", "default_input_device": 2, "default_output_device": 0}
        ]
        self.device_mgr.get_clean_device_list.return_value = (
            {2: "Broken Default Mic", 3: "Working Secondary Mic"},
            {},
        )

        mock_working_stream = MagicMock()
        mock_working_stream.active = True
        mock_working_stream.closed = False

        def create_side_effect(device_id, *args, **kwargs):
            if device_id == 2:
                raise RuntimeError("Device 2 busy")
            return mock_working_stream

        self.device_mgr.create_input_stream.side_effect = create_side_effect

        monitor = InputDeviceMonitor(
            self.device_mgr,
            original_device_id=1,
            stream_config=self.stream_config,
            engine=self.engine,
            poll_interval_ms=20,
        )

        monitor.on_stream_finished()
        monitor.start()
        time.sleep(0.1)
        monitor.stop()

        self.assertTrue(monitor.is_using_backup_device)
        self.assertEqual(monitor.active_device_id, 3)
        self.assertEqual(monitor.active_device_name, "Working Secondary Mic")
        self.assertEqual(monitor.state, DeviceState.CONNECTED)

    @patch("core.device_monitor.sd.default")
    @patch("core.device_monitor.sd.query_devices")
    def test_restoration_to_original_device(self, mock_query, mock_default):
        mock_query.return_value = {"name": "Primary Mic"}
        mock_default.device = [2, 0]

        self.device_mgr.default_host_api_index.return_value = 0
        self.device_mgr.list_host_apis.return_value = [
            {"index": 0, "name": "WASAPI", "default_input_device": 2, "default_output_device": 0}
        ]

        # Phase 1: Primary Mic (1) fails, only 2 and 3 available
        self.device_mgr.get_clean_device_list.return_value = (
            {2: "Default USB Mic", 3: "Internal Mic"},
            {},
        )
        mock_backup_stream = MagicMock()
        mock_backup_stream.active = True
        mock_backup_stream.closed = False
        self.device_mgr.create_input_stream.return_value = mock_backup_stream

        monitor = InputDeviceMonitor(
            self.device_mgr,
            original_device_id=1,
            stream_config=self.stream_config,
            engine=self.engine,
            poll_interval_ms=20,
        )

        # Failover to backup
        monitor.on_stream_finished()
        monitor.start()
        time.sleep(0.08)

        self.assertTrue(monitor.is_using_backup_device)
        self.assertEqual(monitor.active_device_id, 2)

        # Phase 2: Primary Mic (1) reappears!
        self.device_mgr.get_clean_device_list.return_value = (
            {1: "Primary Mic", 2: "Default USB Mic", 3: "Internal Mic"},
            {},
        )
        mock_restored_stream = MagicMock()
        mock_restored_stream.active = True
        mock_restored_stream.closed = False
        self.device_mgr.create_input_stream.return_value = mock_restored_stream

        time.sleep(0.1)
        monitor.stop()

        self.assertFalse(monitor.is_using_backup_device)
        self.assertEqual(monitor.active_device_id, 1)
        self.assertEqual(monitor.active_device_name, "Primary Mic")
        self.assertEqual(monitor.state, DeviceState.CONNECTED)
        self.engine.replace_input_stream.assert_called_with(mock_restored_stream)

    @patch("core.device_monitor.sd.default")
    @patch("core.device_monitor.sd.query_devices")
    def test_fail_state_when_retries_exhausted(self, mock_query, mock_default):
        mock_query.return_value = {"name": "Primary Mic"}
        mock_default.device = [1, 0]

        self.device_mgr.default_host_api_index.return_value = None
        self.device_mgr.list_host_apis.return_value = []
        # No clean inputs available at all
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


if __name__ == "__main__":
    unittest.main()
