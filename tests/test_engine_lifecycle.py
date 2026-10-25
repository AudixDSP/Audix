"""Unit tests for core/engine_lifecycle.py.

Validates serialized asynchronous engine startup, device stream opening,
coalescing of commands, failure cleanup paths, and thread safety.
Runs without Qt or real PortAudio dependencies.
"""
from __future__ import annotations

import threading
import time
import unittest
from unittest.mock import MagicMock

from core.engine_lifecycle import EngineLifecycle


class FakeStream:
    """Mock audio stream tracking call order and states."""

    def __init__(self, name: str, events: list[str]) -> None:
        self.name = name
        self.events = events
        self.closed = False
        self.active = False

    def start(self) -> None:
        self.events.append(f"{self.name}.start")
        self.active = True

    def stop(self) -> None:
        self.events.append(f"{self.name}.stop")
        self.active = False

    def close(self) -> None:
        self.events.append(f"{self.name}.close")
        self.closed = True


class FakeEngine:
    """Mock AudioEngine conforming to EngineLifecycle requirements."""

    def __init__(self, bus_id: str, events: list[str]) -> None:
        self.bus_id = bus_id
        self.events = events
        self.input_stream = None
        self.prepare_called = False
        self.stopped = False

    def prepare(self) -> None:
        self.prepare_called = True
        self.events.append(f"engine_{self.bus_id}.prepare")

    def replace_input_stream(self, stream: Any) -> None:
        self.input_stream = stream
        self.events.append(f"engine_{self.bus_id}.replace_input_stream")

    def input_callback(self, *args, **kwargs) -> None:
        pass

    def output_callback(self, *args, **kwargs) -> None:
        pass

    def stop(self) -> None:
        self.stopped = True
        self.events.append(f"engine_{self.bus_id}.stop")


class FakeDeviceManager:
    """Mock AudioDeviceManager returning fake streams."""

    def __init__(self, events: list[str], should_fail_streams: bool = False) -> None:
        self.events = events
        self.should_fail_streams = should_fail_streams

    def get_stream_config(self, in_dev: int, out_dev: int, frame_ms: int) -> dict:
        return {
            "input_device": in_dev,
            "output_device": out_dev,
            "in_channels": 2,
            "out_channels": 2,
            "input_rate": 48000.0,
            "output_rate": 48000.0,
            "input_block": 480,
            "output_block": 480,
        }

    def default_host_api_index(self) -> int | None:
        return 0

    def get_clean_device_list(self, host_api_idx: int | None) -> tuple[dict, dict]:
        return {1: "Mock Mic"}, {2: "Mock Speaker"}

    def create_streams(
        self,
        in_dev: int,
        out_dev: int,
        config: dict,
        in_cb: Any,
        out_cb: Any,
        input_finished_callback: Any = None,
        output_finished_callback: Any = None,
    ) -> tuple[FakeStream, FakeStream]:
        if self.should_fail_streams:
            raise RuntimeError("Failed to open audio streams on hardware")
        in_s = FakeStream("in_stream", self.events)
        out_s = FakeStream("out_stream", self.events)
        return in_s, out_s


class TestEngineLifecycle(unittest.TestCase):
    """Suite testing EngineLifecycle contracts, concurrency, and error handling."""

    def setUp(self) -> None:
        self.events: list[str] = []
        self.started_buses: list[str] = []
        self.failed_buses: list[tuple[str, str]] = []
        self.stopped_buses: list[str] = []

        self.mock_config = MagicMock()
        self.mock_config.get.side_effect = lambda *args, **kwargs: 10 if "frame_ms" in args else 1000

        self.dm = FakeDeviceManager(self.events)

    def _make_lifecycle(
        self,
        dm: Any = None,
        engine_factory: Any = None,
        on_started: Any = None,
        on_failed: Any = None,
        on_stopped: Any = None,
    ) -> EngineLifecycle:
        return EngineLifecycle(
            config=self.mock_config,
            device_manager=dm or self.dm,
            engine_factory=engine_factory or (lambda bus_id, *args, **kwargs: FakeEngine(bus_id, self.events)),
            on_started=on_started or (lambda bid: self.started_buses.append(bid)),
            on_failed=on_failed or (lambda bid, err: self.failed_buses.append((bid, err))),
            on_stopped=on_stopped or (lambda bid: self.stopped_buses.append(bid)),
        )

    def test_commands_run_serialized_on_lifecycle_thread(self) -> None:
        """Commands run serialized on the 'engine-lifecycle' thread, never on the caller thread."""
        thread_names: list[str] = []

        def custom_factory(bus_id: str, *args, **kwargs) -> FakeEngine:
            thread_names.append(threading.current_thread().name)
            return FakeEngine(bus_id, self.events)

        lc = self._make_lifecycle(engine_factory=custom_factory)
        try:
            lc.start("bus_1", 1, 2)
            time.sleep(0.1)
            lc.stop("bus_1", wait=True, timeout=2.0)

            self.assertIn("bus_1", self.started_buses)
            self.assertIn("bus_1", self.stopped_buses)
            self.assertEqual(len(thread_names), 1)
            self.assertEqual(thread_names[0], "engine-lifecycle")
            self.assertNotEqual(thread_names[0], threading.current_thread().name)
        finally:
            lc.close()

    def test_coalescing_supersedes_pending_commands(self) -> None:
        """start(A) x3 enqueued while the first is blocked results in at most 2 executions (running one + latest); final state correct."""
        first_entered = threading.Event()
        unblock_first = threading.Event()
        start_counts = {"bus_A": 0}

        def blocking_factory(bus_id: str, *args, **kwargs) -> FakeEngine:
            start_counts[bus_id] += 1
            if start_counts[bus_id] == 1:
                first_entered.set()
                unblock_first.wait(timeout=3.0)
            return FakeEngine(bus_id, self.events)

        lc = self._make_lifecycle(engine_factory=blocking_factory)
        try:
            # Enqueue first start which will block inside blocking_factory
            lc.start("bus_A", 1, 2)
            self.assertTrue(first_entered.wait(timeout=2.0))

            # Enqueue multiple starts for bus_A while first is blocked
            lc.start("bus_A", 1, 3)
            lc.start("bus_A", 1, 4)
            lc.start("bus_A", 1, 5)

            # Unblock first execution
            unblock_first.set()
            time.sleep(0.2)

            # Wait for queue to be drained
            lc.stop("bus_A", wait=True, timeout=2.0)

            # Total start executions should be 2: the first one (already running) + the coalesced latest one
            self.assertEqual(start_counts["bus_A"], 2)
            self.assertFalse(lc.is_bus_running("bus_A"))
        finally:
            lc.close()

    def test_failure_path_cleans_resources_and_emits_on_failed(self) -> None:
        """A stream-creation error triggers on_failed once, closes/stops every resource created, leaves no registry entries."""
        failing_dm = FakeDeviceManager(self.events, should_fail_streams=True)
        created_engines: list[FakeEngine] = []

        def custom_factory(bus_id: str, *args, **kwargs) -> FakeEngine:
            e = FakeEngine(bus_id, self.events)
            created_engines.append(e)
            return e

        lc = self._make_lifecycle(dm=failing_dm, engine_factory=custom_factory)
        try:
            lc.start("bus_1", 1, 2)
            time.sleep(0.1)

            self.assertEqual(len(self.failed_buses), 1)
            bus_id, err = self.failed_buses[0]
            self.assertEqual(bus_id, "bus_1")
            self.assertIn("Failed to open audio streams", err)

            self.assertIsNone(lc.get_engine("bus_1"))
            self.assertIsNone(lc.get_monitor("bus_1"))
            self.assertIsNone(lc.get_in_stream("bus_1"))
            self.assertIsNone(lc.get_out_stream("bus_1"))
            self.assertEqual(lc.running_bus_ids(), [])

            # Check that engine was stopped on cleanup
            self.assertEqual(len(created_engines), 1)
            self.assertTrue(created_engines[0].stopped)
        finally:
            lc.close()

    def test_stop_while_start_is_running(self) -> None:
        """stop while a start is running: start completes, then stop executes; final state stopped; no leaked streams."""
        start_blocking = threading.Event()
        start_proceed = threading.Event()

        def slow_factory(bus_id: str, *args, **kwargs) -> FakeEngine:
            start_blocking.set()
            start_proceed.wait(timeout=3.0)
            return FakeEngine(bus_id, self.events)

        lc = self._make_lifecycle(engine_factory=slow_factory)
        try:
            lc.start("bus_1", 1, 2)
            self.assertTrue(start_blocking.wait(timeout=2.0))

            # While start is running, call synchronous stop
            stop_done = threading.Event()

            def run_stop():
                res = lc.stop("bus_1", wait=True, timeout=2.0)
                if res:
                    stop_done.set()

            stop_t = threading.Thread(target=run_stop)
            stop_t.start()

            # Now let start finish
            start_proceed.set()
            self.assertTrue(stop_done.wait(timeout=2.0))
            stop_t.join(timeout=1.0)

            self.assertFalse(lc.is_bus_running("bus_1"))
            self.assertIsNone(lc.get_engine("bus_1"))
            self.assertIn("in_stream.close", self.events)
            self.assertIn("out_stream.close", self.events)
        finally:
            lc.close()

    def test_stop_all_wait_and_callback_exception_safety(self) -> None:
        """stop_all(wait=True) returns True when done; callback exception does not kill worker or deadlock."""
        def raising_callback(bid: str) -> None:
            raise RuntimeError("Boom in callback!")

        lc = self._make_lifecycle(on_stopped=raising_callback)
        try:
            lc.start("bus_1", 1, 2)
            lc.start("bus_2", 1, 2)
            time.sleep(0.1)

            self.assertEqual(sorted(lc.running_bus_ids()), ["bus_1", "bus_2"])

            # Call stop_all with wait=True
            res = lc.stop_all(wait=True, timeout=3.0)
            self.assertTrue(res)
            self.assertEqual(lc.running_bus_ids(), [])

            # Worker must still be alive and responsive to future commands
            lc.start("bus_3", 1, 2)
            time.sleep(0.1)
            self.assertEqual(lc.running_bus_ids(), ["bus_3"])
        finally:
            lc.close()

    def test_out_stream_start_before_in_stream_start(self) -> None:
        """out_stream.start() is called before in_stream.start()."""
        lc = self._make_lifecycle()
        try:
            lc.start("bus_1", 1, 2)
            time.sleep(0.1)

            out_idx = self.events.index("out_stream.start")
            in_idx = self.events.index("in_stream.start")
            self.assertLess(out_idx, in_idx, "Expected out_stream.start before in_stream.start")
        finally:
            lc.close()

    def test_registries_consistent_across_rapid_multi_bus_sequences(self) -> None:
        """Registries are consistent after rapid start/stop sequences across 3 buses."""
        lc = self._make_lifecycle()
        try:
            for _ in range(5):
                lc.start("bus_1", 1, 2)
                lc.start("bus_2", 1, 2)
                lc.start("bus_3", 1, 2)
                lc.stop("bus_2")
                lc.start("bus_2", 1, 2)
                lc.stop("bus_1")

            time.sleep(0.2)
            # Finish up with synchronous stop_all
            lc.stop_all(wait=True, timeout=3.0)

            self.assertEqual(lc.running_bus_ids(), [])
            self.assertIsNone(lc.get_engine("bus_1"))
            self.assertIsNone(lc.get_engine("bus_2"))
            self.assertIsNone(lc.get_engine("bus_3"))
        finally:
            lc.close()

    def test_custom_engine_factory_honored(self) -> None:
        """A custom engine_factory is honored and receives correct parameters."""
        received_args = {}

        def custom_factory(bus_id, sc, cfg, background_audio=None, vst3_manager=None, sidetone_monitor=None):
            received_args["bus_id"] = bus_id
            received_args["sc"] = sc
            received_args["vst3_manager"] = vst3_manager
            return FakeEngine(bus_id, self.events)

        sentinel_vst3 = object()
        lc = self._make_lifecycle(engine_factory=custom_factory)
        try:
            lc.start("bus_custom", 3, 4, vst3_manager=sentinel_vst3)
            time.sleep(0.1)

            self.assertEqual(received_args.get("bus_id"), "bus_custom")
            self.assertEqual(received_args.get("vst3_manager"), sentinel_vst3)
            self.assertIsNotNone(lc.get_engine("bus_custom"))
        finally:
            lc.close()


if __name__ == "__main__":
    unittest.main()
