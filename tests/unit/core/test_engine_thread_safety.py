"""Unit tests for AudioEngine thread-safety, cross-object encapsulation, and exception handling."""

import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np

from core.auxiliary.controller import BackgroundAudioController
from core.engine import AudioEngine
from core.loopback import LoopbackController
from utils.config import ConfigManager


class TestEngineEncapsulationAndThreadSafety(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.config_path = Path(self.tmp.name) / "config.json"
        self.config = ConfigManager.load(config_path=self.config_path)
        self.stream_config = {
            "input_device": 1,
            "output_device": 2,
            "in_channels": 1,
            "out_channels": 1,
            "input_rate": 48000,
            "output_rate": 48000,
            "input_block": 480,
            "output_block": 480,
        }
        self.mock_dm = MagicMock()

    def tearDown(self):
        self.tmp.cleanup()

    def test_get_status_snapshot_encapsulation(self):
        """get_status_snapshot must call is_bus_targeted on background_audio without private attribute access."""

        # Wrap background_audio to strictly forbid private attribute access
        class StrictBackgroundAudio:
            routing_matrix = None

            def __init__(self):
                self.is_bus_targeted_called = False

            def is_bus_targeted(self, bus_id: str) -> bool:
                self.is_bus_targeted_called = True
                return bus_id == "bus_1"

            def attach_monitor(self, *args, **kwargs):
                pass

            def register_bus(self, bus_id: str):
                pass

            def unregister_bus(self, bus_id: str):
                pass

            def __getattr__(self, name):
                if name.startswith("_"):
                    raise AttributeError(f"Forbidden private access: {name}")
                return super().__getattribute__(name)

        strict_bg = StrictBackgroundAudio()
        engine = AudioEngine(
            self.stream_config,
            self.config,
            device_manager=self.mock_dm,
            background_audio=strict_bg,  # type: ignore[arg-type]
            bus_id="bus_1",
        )
        try:
            snapshot = engine.get_status_snapshot()
            self.assertTrue(strict_bg.is_bus_targeted_called)
            self.assertTrue(snapshot["background_audio_targeted"])
            self.assertEqual(snapshot["bus_id"], "bus_1")
            self.assertTrue(snapshot["running"])
            self.assertEqual(snapshot["dropped_frames"], 0)
        finally:
            engine.stop()

    def test_background_audio_is_bus_targeted_thread_safe(self):
        """BackgroundAudioController.is_bus_targeted must be thread-safe under concurrent mutations."""
        bg = BackgroundAudioController(config=None, start_producer=False)
        for bid in ("bus_1", "bus_2", "bus_3"):
            bg.register_bus(bid)
        bg.routing_matrix.set_cell("media_player", "bus_1", enabled=True)
        bg.routing_matrix.set_cell("media_player", "bus_2", enabled=True)
        self.assertTrue(bg.is_bus_targeted("bus_1"))
        self.assertTrue(bg.is_bus_targeted("bus_2"))
        self.assertFalse(bg.is_bus_targeted("bus_3"))

        stop_event = threading.Event()
        errors = []

        def mutator():
            combos = [
                (True, False, False),
                (False, True, False),
                (True, False, True),
                (False, True, True),
            ]
            i = 0
            while not stop_event.is_set():
                b1, b2, b3 = combos[i % len(combos)]
                bg.routing_matrix.set_cell("media_player", "bus_1", enabled=b1)
                bg.routing_matrix.set_cell("media_player", "bus_2", enabled=b2)
                bg.routing_matrix.set_cell("media_player", "bus_3", enabled=b3)
                i += 1

        def reader():
            while not stop_event.is_set():
                try:
                    res = bg.is_bus_targeted("bus_1")
                    self.assertIsInstance(res, bool)
                except Exception as exc:
                    errors.append(exc)

        threads = [
            threading.Thread(target=mutator, daemon=True),
            threading.Thread(target=reader, daemon=True),
            threading.Thread(target=reader, daemon=True),
        ]
        for t in threads:
            t.start()
        time.sleep(0.05)
        stop_event.set()
        for t in threads:
            t.join(timeout=1.0)

        bg.close()
        self.assertEqual(errors, [])

    def test_loopback_ref_retirement_waits_for_tier2(self):
        """LoopbackController.sync(False) must submit teardown to PrepareExecutor if Tier-2 is reading."""
        engine = AudioEngine(
            self.stream_config,
            self.config,
            device_manager=self.mock_dm,
            bus_id="bus_1",
        )
        try:
            mock_ref = MagicMock()
            lb = engine.loopback_controller
            lb._ref = mock_ref
            lb._ref_in_use = True  # Simulate active Tier-2 fetch/reset

            with patch("core.loopback.PrepareExecutor.shared") as mock_shared:
                mock_executor = MagicMock()
                mock_shared.return_value = mock_executor
                lb.sync(False)

                # Verify reference was immediately unlinked from controller
                self.assertIsNone(lb.reference)
                # Verify retirement was delegated to PrepareExecutor
                mock_executor.submit_retire.assert_called_once()
                # Ensure ref.close() was NOT called synchronously while in use
                mock_ref.close.assert_not_called()
        finally:
            engine.stop()

    def test_loopback_controller_restart_while_opening_race(self):
        """Changing target device while an open worker is in flight must discard the stale stream and open the latest device."""
        stream_a = MagicMock(samplerate=48000, channels=1, blocksize=480)
        stream_b = MagicMock(samplerate=48000, channels=1, blocksize=480)
        first_started = threading.Event()
        release_first = threading.Event()
        requested_devices: list[object] = []

        def create_stream(device_index=None, callback=None):
            requested_devices.append(device_index)
            if device_index == "Device A":
                first_started.set()
                release_first.wait(timeout=2.0)
                return stream_a
            return stream_b

        dm = MagicMock()
        dm.create_loopback_stream.side_effect = create_stream

        lb = LoopbackController(
            bus_id="bus_1",
            config=self.config,
            device_manager=dm,
            target_rate=48000,
            frame_samples=480,
        )
        try:
            lb.sync(True, target_device="Device A")
            self.assertTrue(first_started.wait(timeout=2.0))

            # Request a new device while the first open is still in flight
            lb.sync(True, target_device="Device B")
            release_first.set()

            deadline = time.perf_counter() + 2.0
            while lb.stream is not stream_b and time.perf_counter() < deadline:
                time.sleep(0.01)

            self.assertIs(lb.stream, stream_b)
            self.assertEqual(lb.active_device, "Device B")
            self.assertEqual(requested_devices, ["Device A", "Device B"])
            stream_a.stop.assert_called()
            stream_a.close.assert_called()
            stream_b.start.assert_called_once()
        finally:
            lb.stop()

    def test_stop_exception_handling_logs_and_continues(self):
        """engine.stop() must log errors with self._logger.error(..., exc_info=True) and continue teardown."""
        engine = AudioEngine(
            self.stream_config,
            self.config,
            device_manager=self.mock_dm,
            bus_id="bus_1",
        )
        with patch.object(engine._config, "unsubscribe", side_effect=RuntimeError("Unsubscribe failure")), self.assertLogs("core.engine", level="ERROR") as cm:
            engine.stop()
        self.assertTrue(any("Error unsubscribing" in msg for msg in cm.output))
        self.assertFalse(engine.running.is_set())

    def test_input_callback_exception_logging(self):
        """Unexpected exception in Tier-1 input_callback must be caught lock-free without logging."""
        engine = AudioEngine(
            self.stream_config,
            self.config,
            device_manager=self.mock_dm,
            bus_id="bus_1",
        )
        try:
            engine.input_queue.reserve_write = MagicMock(side_effect=RuntimeError("Queue corruption"))  # type: ignore[method-assign]
            indata = np.zeros((480, 1), dtype=np.float32)
            before = engine._callback_errors
            engine.input_callback(indata, 480, None, 0)
            self.assertEqual(engine._callback_errors, before + 1)
        finally:
            engine.stop()

    def test_output_callback_exception_logging_and_silence(self):
        """Unexpected exception in Tier-1 output_callback must be caught lock-free and fill silence."""
        engine = AudioEngine(
            self.stream_config,
            self.config,
            device_manager=self.mock_dm,
            bus_id="bus_1",
        )
        try:
            engine.output_queue.empty = MagicMock(return_value=False)  # type: ignore[method-assign]
            engine.output_queue.reserve_read = MagicMock(side_effect=RuntimeError("Output failure"))  # type: ignore[method-assign]
            engine._out_primed = True
            engine._pending_output = None
            outdata = np.ones((480, 1), dtype=np.float32)
            before = engine._callback_errors
            engine.output_callback(outdata, 480, None, 0)
            self.assertEqual(engine._callback_errors, before + 1)
            # Must fill silence on error
            self.assertTrue(np.all(outdata == 0.0))
        finally:
            engine.stop()

    def test_small_output_block_decoupled_with_zero_drops(self):
        """AudioEngine must chunk 480-sample frames into smaller output_block (e.g. 128) without dropping."""
        small_cfg = dict(self.stream_config)
        small_cfg["input_block"] = 128
        small_cfg["output_block"] = 128
        engine = AudioEngine(
            small_cfg,
            self.config,
            device_manager=self.mock_dm,
            bus_id="bus_1",
        )
        try:
            chunk = np.full((128, 1), 0.1, dtype=np.float32)
            for _ in range(8):
                engine._process_frame_stream(chunk, 128, mono=True)
            self.assertEqual(engine._dropped_frames, 0)
            self.assertGreater(engine.output_queue.size, 0)
            slot, length = engine.output_queue.reserve_read()
            self.assertEqual(length, 128)
            engine.output_queue.commit_read()
        finally:
            engine.stop()

    def test_update_audio_setting_does_not_mutate_out_target(self):
        """update_audio_setting publishes immutable _OutputSettings without mutating _out_target."""
        engine = AudioEngine(
            self.stream_config,
            self.config,
            device_manager=self.mock_dm,
            bus_id="bus_1",
        )
        try:
            engine._out_target = 3
            engine.update_audio_setting("audio.output_prefill_min_frames", 5)
            # UI thread must not mutate _out_target directly
            self.assertEqual(engine._out_target, 3)
            # Next output_callback applies the new snapshot on Tier-1
            outdata = np.zeros((480, 1), dtype=np.float32)
            engine.output_callback(outdata, 480, None, 0)
            self.assertEqual(engine._out_target, 5)
        finally:
            engine.stop()


if __name__ == "__main__":
    unittest.main()
