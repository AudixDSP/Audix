"""Unit tests for ui.system_watch_bridge."""

from __future__ import annotations

import unittest
from unittest.mock import MagicMock

from PyQt6.QtWidgets import QApplication

from core.system_watch import (
    AudioDeviceItem,
    AudioSessionItem,
    ChangeSet,
    Subscription,
)
from ui.system_watch_bridge import SystemWatchBridge

_app = QApplication.instance() or QApplication([])


class TestSystemWatchBridge(unittest.TestCase):
    """Test SystemWatchBridge Qt signal queuing and property filtering."""

    def setUp(self) -> None:
        self.mock_service = MagicMock()
        self.device_sub = Subscription("audio_devices", MagicMock())
        self.session_sub = Subscription("audio_sessions", MagicMock())

        self.recorded_device_cb = None
        self.recorded_session_cb = None

        def _mock_subscribe(key, cb, replay=True):
            if key == "audio_devices":
                self.recorded_device_cb = cb
                return self.device_sub
            if key == "audio_sessions":
                self.recorded_session_cb = cb
                return self.session_sub
            return Subscription(key, MagicMock())

        self.mock_service.subscribe.side_effect = _mock_subscribe

    def test_bridge_initialization_and_subscriptions(self) -> None:
        bridge = SystemWatchBridge(self.mock_service)
        self.assertIsNotNone(self.recorded_device_cb)
        self.assertIsNotNone(self.recorded_session_cb)

        # Test close
        bridge.close()
        self.assertFalse(self.device_sub.active)
        self.assertFalse(self.session_sub.active)

    def test_devices_notification_and_filtering(self) -> None:
        bridge = SystemWatchBridge(self.mock_service)
        received_changesets: list[ChangeSet[AudioDeviceItem]] = []
        bridge.devices_changed.connect(received_changesets.append)

        dev_in = AudioDeviceItem(
            id="in_1",
            name="Microphone 1",
            is_input=True,
            is_output=False,
            is_loopback=False,
            is_default_input=True,
            is_default_output=False,
            channels=2,
            state="active",
            portaudio_index=1,
        )
        dev_out = AudioDeviceItem(
            id="out_1",
            name="Speakers 1",
            is_input=False,
            is_output=True,
            is_loopback=True,
            is_default_input=False,
            is_default_output=True,
            channels=2,
            state="active",
            portaudio_index=2,
        )
        dev_unplugged = AudioDeviceItem(
            id="unplugged_1",
            name="Headset",
            is_input=True,
            is_output=True,
            is_loopback=False,
            channels=2,
            state="unplugged",
            portaudio_index=None,
        )

        devices_map = {"in_1": dev_in, "out_1": dev_out, "unplugged_1": dev_unplugged}
        cs = ChangeSet(added=devices_map, removed={}, updated={}, current=devices_map)

        # Trigger notification callback (as would come from SystemWatchService)
        assert self.recorded_device_cb is not None
        self.recorded_device_cb(cs)

        self.assertEqual(len(received_changesets), 1)
        self.assertEqual(len(bridge.devices), 3)

        # Active input filtering
        inputs = bridge.input_devices
        self.assertEqual(len(inputs), 1)
        self.assertEqual(inputs[0].id, "in_1")
        assert bridge.default_input_device is not None
        self.assertEqual(bridge.default_input_device.id, "in_1")

        # Active output filtering
        outputs = bridge.output_devices
        self.assertEqual(len(outputs), 1)
        self.assertEqual(outputs[0].id, "out_1")
        assert bridge.default_output_device is not None
        self.assertEqual(bridge.default_output_device.id, "out_1")

        # Loopback filtering
        loopbacks = bridge.loopback_devices
        self.assertEqual(len(loopbacks), 1)
        self.assertEqual(loopbacks[0].id, "out_1")

        bridge.close()

    def test_sessions_notification(self) -> None:
        bridge = SystemWatchBridge(self.mock_service)
        received_changesets: list[ChangeSet[AudioSessionItem]] = []
        bridge.sessions_changed.connect(received_changesets.append)

        sess1 = AudioSessionItem(
            process_name="spotify.exe",
            display_name="Spotify",
            root_pid=1234,
            exe_path="C:\\Spotify\\spotify.exe",
        )
        sessions_map = {"spotify.exe": sess1}
        cs = ChangeSet(added=sessions_map, removed={}, updated={}, current=sessions_map)

        assert self.recorded_session_cb is not None
        self.recorded_session_cb(cs)

        self.assertEqual(len(received_changesets), 1)
        self.assertEqual(len(bridge.sessions), 1)
        self.assertIn("spotify.exe", bridge.sessions)
        self.assertEqual(bridge.sessions["spotify.exe"].display_name, "Spotify")

        bridge.close()

    def test_request_refresh_delegation(self) -> None:
        bridge = SystemWatchBridge(self.mock_service)
        bridge.request_refresh("audio_devices")
        self.mock_service.request_refresh.assert_called_once_with("audio_devices")
        bridge.close()
