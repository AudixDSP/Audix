"""Unit tests for core.system_watch: models, service, watchers, and lifecycle."""

from __future__ import annotations

import time
import unittest
from collections.abc import Mapping
from dataclasses import dataclass
from unittest.mock import MagicMock, patch

from core.system_watch import (
    AudioDeviceItem,
    AudioDevicesWatcher,
    AudioSessionItem,
    AudioSessionsWatcher,
    ChangeSet,
    Subscription,
    SystemWatchService,
    Watcher,
    compute_changeset,
)


@dataclass(frozen=True)
class MockItem:
    id: str
    value: str


class MockWatcher(Watcher[MockItem]):
    def __init__(self, key: str = "mock_key", interval: float = 0.05) -> None:
        self._key = key
        self._interval = interval
        self.poll_count = 0
        self.data: dict[str, MockItem] = {}
        self.should_fail = False

    @property
    def key(self) -> str:
        return self._key

    @property
    def base_poll_interval(self) -> float:
        return self._interval

    def snapshot(self) -> Mapping[str, MockItem]:
        self.poll_count += 1
        if self.should_fail:
            raise RuntimeError("Simulated watcher hardware failure")
        return dict(self.data)


class TestSystemWatchDiff(unittest.TestCase):
    """Test generic snapshot diffing and ChangeSet production."""

    def test_empty_snapshots(self) -> None:
        empty: dict[str, MockItem] = {}
        cs = compute_changeset(empty, empty)
        self.assertFalse(cs.has_changes)
        self.assertEqual(len(cs.added), 0)
        self.assertEqual(len(cs.removed), 0)
        self.assertEqual(len(cs.updated), 0)
        self.assertEqual(len(cs.current), 0)

    def test_added_items(self) -> None:
        old = {"a": MockItem("a", "1")}
        new = {"a": MockItem("a", "1"), "b": MockItem("b", "2")}
        cs = compute_changeset(old, new)
        self.assertTrue(cs.has_changes)
        self.assertIn("b", cs.added)
        self.assertEqual(cs.added["b"].value, "2")
        self.assertEqual(len(cs.removed), 0)
        self.assertEqual(len(cs.updated), 0)
        self.assertEqual(len(cs.current), 2)

    def test_removed_items(self) -> None:
        old = {"a": MockItem("a", "1"), "b": MockItem("b", "2")}
        new = {"a": MockItem("a", "1")}
        cs = compute_changeset(old, new)
        self.assertTrue(cs.has_changes)
        self.assertIn("b", cs.removed)
        self.assertEqual(cs.removed["b"].value, "2")
        self.assertEqual(len(cs.added), 0)
        self.assertEqual(len(cs.updated), 0)
        self.assertEqual(len(cs.current), 1)

    def test_updated_items(self) -> None:
        old = {"a": MockItem("a", "1")}
        new = {"a": MockItem("a", "2")}
        cs = compute_changeset(old, new)
        self.assertTrue(cs.has_changes)
        self.assertIn("a", cs.updated)
        old_val, new_val = cs.updated["a"]
        self.assertEqual(old_val.value, "1")
        self.assertEqual(new_val.value, "2")
        self.assertEqual(len(cs.added), 0)
        self.assertEqual(len(cs.removed), 0)

    def test_no_changes(self) -> None:
        old = {"a": MockItem("a", "1")}
        new = {"a": MockItem("a", "1")}
        cs = compute_changeset(old, new)
        self.assertFalse(cs.has_changes)
        self.assertEqual(len(cs.added), 0)
        self.assertEqual(len(cs.removed), 0)
        self.assertEqual(len(cs.updated), 0)


class TestSubscription(unittest.TestCase):
    """Test Subscription handle and context manager behavior."""

    def test_subscription_lifecycle(self) -> None:
        mock_unsub = MagicMock()
        sub = Subscription("test_key", mock_unsub)
        self.assertTrue(sub.active)
        self.assertEqual(sub.key, "test_key")

        sub.unsubscribe()
        self.assertFalse(sub.active)
        mock_unsub.assert_called_once()

        # Idempotent: second call does not re-invoke callback
        sub.unsubscribe()
        mock_unsub.assert_called_once()

    def test_context_manager(self) -> None:
        mock_unsub = MagicMock()
        with Subscription("test_key", mock_unsub) as sub:
            self.assertTrue(sub.active)
        self.assertFalse(sub.active)
        mock_unsub.assert_called_once()


class TestSystemWatchService(unittest.TestCase):
    """Test SystemWatchService scheduling, demand-driven polling, and isolation."""

    def setUp(self) -> None:
        self.service = SystemWatchService()
        self.watcher = MockWatcher(key="test_watch", interval=0.02)
        self.service.register_watcher(self.watcher)

    def tearDown(self) -> None:
        self.service.stop()

    def test_demand_driven_polling(self) -> None:
        """A watcher without subscribers must not be polled."""
        self.service.start()
        time.sleep(0.08)
        self.assertEqual(self.watcher.poll_count, 0)

        # When a subscriber connects, polling begins
        events: list[ChangeSet[MockItem]] = []
        self.watcher.data = {"1": MockItem("1", "alpha")}
        sub = self.service.subscribe("test_watch", events.append, replay=False)
        time.sleep(0.08)
        self.assertGreaterEqual(self.watcher.poll_count, 1)
        self.assertGreaterEqual(len(events), 1)

        # Unsubscribing pauses polling
        count_before = self.watcher.poll_count
        sub.unsubscribe()
        time.sleep(0.08)
        # Should not continue active polling
        self.assertLessEqual(self.watcher.poll_count - count_before, 1)

    def test_replay_on_subscribe(self) -> None:
        """Subscribing with replay=True receives current snapshot immediately."""
        self.service.start()
        self.watcher.data = {"1": MockItem("1", "alpha")}
        events: list[ChangeSet[MockItem]] = []

        # First subscriber triggers snapshot
        sub1 = self.service.subscribe("test_watch", lambda _: None, replay=False)
        time.sleep(0.06)

        # Second subscriber connects with replay=True
        sub2 = self.service.subscribe("test_watch", events.append, replay=True)
        self.assertEqual(len(events), 1)
        self.assertIn("1", events[0].current)
        self.assertEqual(events[0].current["1"].value, "alpha")

        sub1.unsubscribe()
        sub2.unsubscribe()

    def test_request_refresh_coalescing(self) -> None:
        """Rapid request_refresh calls coalesce and trigger immediate execution."""
        self.service.start()
        self.watcher._interval = 5.0  # Slow base interval
        events: list[ChangeSet[MockItem]] = []
        sub = self.service.subscribe("test_watch", events.append, replay=False)

        time.sleep(0.04)
        initial_polls = self.watcher.poll_count

        # Send burst of refresh hints
        self.watcher.data = {"2": MockItem("2", "beta")}
        for _ in range(5):
            self.service.request_refresh("test_watch", debounce_ms=10.0)

        time.sleep(0.08)
        self.assertGreater(self.watcher.poll_count, initial_polls)
        sub.unsubscribe()

    def test_error_isolation_and_backoff(self) -> None:
        """Watcher failure is isolated and does not crash the service scheduler."""
        self.service.start()
        self.watcher.should_fail = True
        events: list[ChangeSet[MockItem]] = []
        sub = self.service.subscribe("test_watch", events.append, replay=False)

        time.sleep(0.06)
        self.assertGreaterEqual(self.watcher.poll_count, 1)
        self.assertEqual(len(events), 0)

        # Watcher recovers
        self.watcher.should_fail = False
        self.watcher.data = {"ok": MockItem("ok", "val")}
        self.service.request_refresh("test_watch", debounce_ms=5.0)
        time.sleep(0.08)
        self.assertGreater(len(events), 0)
        sub.unsubscribe()

    def test_subscriber_exception_isolation(self) -> None:
        """An exception in one subscriber callback does not block other subscribers."""
        self.service.start()
        failing_sub_called = []
        working_sub_events: list[ChangeSet[MockItem]] = []

        def _failing_cb(cs: ChangeSet[MockItem]) -> None:
            failing_sub_called.append(True)
            raise ValueError("Deliberate subscriber failure")

        sub1 = self.service.subscribe("test_watch", _failing_cb, replay=False)
        sub2 = self.service.subscribe("test_watch", working_sub_events.append, replay=False)

        self.watcher.data = {"x": MockItem("x", "y")}
        self.service.request_refresh("test_watch", debounce_ms=5.0)
        time.sleep(0.08)

        self.assertTrue(len(failing_sub_called) >= 1)
        self.assertTrue(len(working_sub_events) >= 1)

        sub1.unsubscribe()
        sub2.unsubscribe()


class TestConcreteWatchers(unittest.TestCase):
    """Test AudioDevicesWatcher and AudioSessionsWatcher basic snapshot contracts."""

    def test_audio_devices_watcher_snapshot(self) -> None:
        watcher = AudioDevicesWatcher()
        self.assertEqual(watcher.key, "audio_devices")
        self.assertGreaterEqual(watcher.base_poll_interval, 0.5)

        snapshot = watcher.snapshot()
        self.assertIsInstance(snapshot, dict)
        for dev_id, item in snapshot.items():
            self.assertIsInstance(dev_id, str)
            self.assertIsInstance(item, AudioDeviceItem)
            self.assertEqual(item.id, dev_id)
            self.assertIsInstance(item.name, str)
            self.assertIsInstance(item.is_input, bool)
            self.assertIsInstance(item.is_output, bool)
            self.assertIsInstance(item.is_loopback, bool)

    def test_audio_sessions_watcher_snapshot(self) -> None:
        watcher = AudioSessionsWatcher()
        self.assertEqual(watcher.key, "audio_sessions")
        self.assertGreaterEqual(watcher.base_poll_interval, 0.5)

        snapshot = watcher.snapshot()
        self.assertIsInstance(snapshot, dict)
        for proc_name, item in snapshot.items():
            self.assertIsInstance(proc_name, str)
            self.assertIsInstance(item, AudioSessionItem)
            self.assertEqual(item.process_name, proc_name)

    def test_audio_devices_watcher_never_reinits_and_skips_non_active(self) -> None:
        """AudioDevicesWatcher must never call re-init and must skip index resolution for non-active endpoints."""
        mock_dm = MagicMock()
        watcher = AudioDevicesWatcher(device_manager=mock_dm)

        dev_active = MagicMock()
        dev_active.id = "{active-1}"
        dev_active.FriendlyName = "Active Speakers"
        dev_active.state.value = 1  # Active

        dev_unplugged = MagicMock()
        dev_unplugged.id = "{unplugged-2}"
        dev_unplugged.FriendlyName = "Unplugged Headphones"
        dev_unplugged.state.value = 8  # Unplugged

        mock_dm.resolve_portaudio_index.return_value = 5

        mock_pycaw = MagicMock()
        mock_pycaw.AudioUtilities.GetAllDevices.return_value = [dev_active, dev_unplugged]
        mock_pycaw.AudioUtilities.GetEndpointDataFlow.return_value = "eRender"

        mock_constants = MagicMock()
        mock_constants.AudioDeviceState.Active.value = 1
        mock_constants.AudioDeviceState.Disabled.value = 2
        mock_constants.AudioDeviceState.Unplugged.value = 8
        mock_constants.AudioDeviceState.NotPresent.value = 4
        mock_constants.EDataFlow.eRender.value = 0
        mock_constants.EDataFlow.eCapture.value = 1
        mock_constants.ERole.eConsole.value = 0

        with (
            patch("sys.platform", "win32"),
            patch("core.system_watch.platform.com.init_mta_com"),
            patch.dict("sys.modules", {"pycaw.pycaw": mock_pycaw, "pycaw.constants": mock_constants}),
        ):
            snap = watcher.snapshot()
            mock_dm.reinitialize_portaudio_if_idle.assert_not_called()

            self.assertIn("{active-1}", snap)
            self.assertEqual(snap["{active-1}"].state, "active")
            self.assertEqual(snap["{active-1}"].portaudio_index, 5)

            self.assertIn("{unplugged-2}", snap)
            self.assertEqual(snap["{unplugged-2}"].state, "unplugged")
            self.assertIsNone(snap["{unplugged-2}"].portaudio_index)
            calls = [call.args[0] for call in mock_dm.resolve_portaudio_index.call_args_list]
            self.assertIn("Active Speakers", calls)
            self.assertNotIn("Unplugged Headphones", calls)

    def test_mta_com_helper_idempotent(self) -> None:
        """Verify init_mta_com is idempotent and safely callable repeatedly."""
        from core.system_watch.platform.com import init_mta_com

        res1 = init_mta_com()
        res2 = init_mta_com()
        self.assertEqual(res1, res2)
