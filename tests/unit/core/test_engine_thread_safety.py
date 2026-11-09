"""Unit tests for AudioEngine thread-safety, cross-object encapsulation, and exception handling."""

from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from core.engine import AudioEngine
from core.background_audio import BackgroundAudioController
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
            background_audio=strict_bg,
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
        bg = BackgroundAudioController(config=None)
        bg.set_target_buses(["bus_1", "bus_2"])
        self.assertTrue(bg.is_bus_targeted("bus_1"))
        self.assertTrue(bg.is_bus_targeted("bus_2"))
        self.assertFalse(bg.is_bus_targeted("bus_3"))

        stop_event = threading.Event()
        errors = []

        def mutator():
            buses = [["bus_1"], ["bus_2"], ["bus_1", "bus_3"], ["bus_2", "bus_3"]]
            i = 0
            while not stop_event.is_set():
                bg.set_target_buses(buses[i % len(buses)])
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

        self.assertEqual(errors, [])

    def test_loopback_ref_retirement_waits_for_tier2(self):
        """_stop_loopback_stream must submit teardown to PrepareExecutor if Tier-2 is reading."""
        engine = AudioEngine(
            self.stream_config,
            self.config,
            device_manager=self.mock_dm,
            bus_id="bus_1",
        )
        try:
            mock_ref = MagicMock()
            engine._loopback_ref = mock_ref
            engine._ref_in_use = True  # Simulate active Tier-2 fetch/reset

            with patch("dsp.base_filter.PrepareExecutor.shared") as mock_shared:
                mock_executor = MagicMock()
                mock_shared.return_value = mock_executor
                engine._stop_loopback_stream()

                # Verify reference was immediately unlinked from engine
                self.assertIsNone(engine._loopback_ref)
                # Verify retirement was delegated to PrepareExecutor
                mock_executor.submit_retire.assert_called_once()
                # Ensure ref.close() was NOT called synchronously while in use
                mock_ref.close.assert_not_called()
        finally:
            engine.stop()

    def test_stop_exception_handling_logs_and_continues(self):
        """engine.stop() must log errors with self._logger.error(..., exc_info=True) and continue teardown."""
        engine = AudioEngine(
            self.stream_config,
            self.config,
            device_manager=self.mock_dm,
            bus_id="bus_1",
        )
        with patch.object(engine._config, "unsubscribe", side_effect=RuntimeError("Unsubscribe failure")):
            with self.assertLogs("core.engine", level="ERROR") as cm:
                engine.stop()
        self.assertTrue(any("Error unsubscribing" in msg for msg in cm.output))
        self.assertFalse(engine.running.is_set())

    def test_input_callback_exception_logging(self):
        """Unexpected exception in input_callback must be caught and logged with exc_info."""
        engine = AudioEngine(
            self.stream_config,
            self.config,
            device_manager=self.mock_dm,
            bus_id="bus_1",
        )
        try:
            engine.input_queue.reserve_write = MagicMock(side_effect=RuntimeError("Queue corruption"))
            indata = np.zeros((480, 1), dtype=np.float32)
            with self.assertLogs("core.engine", level="ERROR") as cm:
                engine.input_callback(indata, 480, None, 0)
            self.assertTrue(any("Unexpected error in input_callback" in msg for msg in cm.output))
        finally:
            engine.stop()

    def test_output_callback_exception_logging_and_silence(self):
        """Unexpected exception in output_callback must be logged and fill buffer with silence."""
        engine = AudioEngine(
            self.stream_config,
            self.config,
            device_manager=self.mock_dm,
            bus_id="bus_1",
        )
        try:
            engine.output_queue.empty = MagicMock(return_value=False)
            engine.output_queue.reserve_read = MagicMock(side_effect=RuntimeError("Output failure"))
            engine._out_primed = True
            engine._pending_output = None
            outdata = np.ones((480, 1), dtype=np.float32)
            with self.assertLogs("core.engine", level="ERROR") as cm:
                engine.output_callback(outdata, 480, None, 0)
            self.assertTrue(any("Unexpected error in output_callback" in msg for msg in cm.output))
            # Must fill silence on error
            self.assertTrue(np.all(outdata == 0.0))
        finally:
            engine.stop()


if __name__ == "__main__":
    unittest.main()
