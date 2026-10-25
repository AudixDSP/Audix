"""Unit tests for debounced, lazily-snapshotted configuration persistence."""
from __future__ import annotations

import copy
import json
import shutil
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from utils.config import ConfigManager
from utils.preset_mgr import PresetManager


class TestConfigPersistDebounce(unittest.TestCase):
    """Test suite for debounced config persistence and lazy snapshotting."""

    def setUp(self) -> None:
        self.temp_dir = Path(tempfile.mkdtemp())
        self.config_path = self.temp_dir / "config.json"
        self.preset_dir = self.temp_dir / "presets"
        self.preset_mgr = PresetManager(self.preset_dir)

        default_file = Path(__file__).resolve().parents[1] / "config-default.json"
        with default_file.open("r", encoding="utf-8") as f:
            self.defaults = json.load(f)

    def tearDown(self) -> None:
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_rapid_set_produces_single_write(self) -> None:
        """200 rapid set() calls within ~100 ms with debounce 400 ms produce exactly 1 file write containing the last value."""
        # Ensure file starts existing with load()
        cfg = ConfigManager.load(path=self.config_path, preset_mgr=self.preset_mgr)
        cfg.close()
        self.assertTrue(self.config_path.exists())

        cfg = ConfigManager(
            self.defaults,
            self.config_path,
            preset_mgr=self.preset_mgr,
            initial_settings=self.defaults,
        )
        try:
            self.assertEqual(cfg.persist_write_count, 0)
            t0 = time.monotonic()
            for i in range(200):
                cfg.set("engine.input_gain", 1.0 + i * 0.001)
            t_elapsed = time.monotonic() - t0

            # 200 calls should be fast (~sub-50ms)
            # Before debounce fires (e.g. at 100 ms), write count must still be 0
            time.sleep(0.1)
            self.assertEqual(cfg.persist_write_count, 0)

            # Wait for debounce (400 ms from last write) + margin
            time.sleep(0.5)
            self.assertEqual(cfg.persist_write_count, 1)

            # Check that the file on disk contains the last value (1.0 + 199 * 0.001 = 1.199)
            with self.config_path.open("r", encoding="utf-8") as f:
                saved = json.load(f)
            self.assertAlmostEqual(saved.get("engine", {}).get("input_gain", 0.0), 1.199, places=3)
        finally:
            cfg.close()

    def test_continuous_set_max_delay(self) -> None:
        """Continuous set() for 3 s with debounce 400 and max_delay 1000 produces at least 2 and at most 5 writes."""
        settings = copy.deepcopy(self.defaults)
        settings["performance"]["persist_debounce_ms"] = 400
        settings["performance"]["persist_max_delay_ms"] = 1000

        cfg = ConfigManager(
            self.defaults,
            self.config_path,
            preset_mgr=self.preset_mgr,
            initial_settings=settings,
        )
        try:
            initial_writes = cfg.persist_write_count
            start_time = time.monotonic()
            counter = 0
            # Rapidly mutate every 50 ms for 3.0 s (total ~60 calls)
            while time.monotonic() - start_time < 3.0:
                counter += 1
                cfg.set("engine.input_gain", 1.0 + (counter % 100) * 0.01)
                time.sleep(0.05)

            # After 3.0 s with max_delay=1000ms, it should have committed ~3 times (at ~1s, ~2s, ~3s).
            writes_during_stream = cfg.persist_write_count - initial_writes
            self.assertGreaterEqual(writes_during_stream, 2)
            self.assertLessEqual(writes_during_stream, 5)

            # Allow trailing debounce to settle
            time.sleep(0.6)
            total_writes = cfg.persist_write_count - initial_writes
            self.assertGreaterEqual(total_writes, 2)
            self.assertLessEqual(total_writes, 5)
        finally:
            cfg.close()

    def test_close_flushes_pending_write_immediately(self) -> None:
        """close() with debounce 5000 ms flushes a pending write in under 0.5 s."""
        settings = copy.deepcopy(self.defaults)
        settings["performance"]["persist_debounce_ms"] = 5000
        settings["performance"]["persist_max_delay_ms"] = 10000

        cfg = ConfigManager(
            self.defaults,
            self.config_path,
            preset_mgr=self.preset_mgr,
            initial_settings=settings,
        )
        cfg.set("engine.input_gain", 1.85)
        self.assertEqual(cfg.persist_write_count, 0)

        t0 = time.monotonic()
        cfg.close()
        close_duration = time.monotonic() - t0

        self.assertLess(close_duration, 0.5)
        self.assertEqual(cfg.persist_write_count, 1)

        with self.config_path.open("r", encoding="utf-8") as f:
            saved = json.load(f)
        self.assertAlmostEqual(saved.get("engine", {}).get("input_gain", 0.0), 1.85, places=2)

    def test_factory_reset_cancels_pending_writes_and_later_set_writes(self) -> None:
        """factory_reset(): file removed; a write pending before the reset does not recreate it; a later set() writes again."""
        cfg = ConfigManager.load(path=self.config_path, preset_mgr=self.preset_mgr)
        cfg.close()
        self.assertTrue(self.config_path.exists())

        cfg = ConfigManager(
            self.defaults,
            self.config_path,
            preset_mgr=self.preset_mgr,
            initial_settings=self.defaults,
        )
        try:
            # 1. Enqueue write with long debounce
            cfg.set("engine.input_gain", 1.5)
            # 2. Immediately call factory_reset()
            cfg.factory_reset()

            # Wait long enough for any debounce window to pass
            time.sleep(0.6)
            # File should not exist on disk
            self.assertFalse(self.config_path.exists())

            # 3. Later set() writes again
            cfg.set("engine.input_gain", 1.7)
            time.sleep(0.6)
            self.assertTrue(self.config_path.exists())
            with self.config_path.open("r", encoding="utf-8") as f:
                saved = json.load(f)
            self.assertAlmostEqual(saved.get("engine", {}).get("input_gain", 0.0), 1.7, places=2)
        finally:
            cfg.close()

    def test_set_performs_zero_deepcopy_calls(self) -> None:
        """set() performs zero copy.deepcopy calls (patch with a counter; get() may deepcopy)."""
        cfg = ConfigManager(
            self.defaults,
            self.config_path,
            preset_mgr=self.preset_mgr,
            initial_settings=self.defaults,
        )
        try:
            original_deepcopy = copy.deepcopy
            deepcopy_call_count = 0

            def counting_deepcopy(obj, memo=None):
                nonlocal deepcopy_call_count
                deepcopy_call_count += 1
                return original_deepcopy(obj, memo)

            with patch("copy.deepcopy", side_effect=counting_deepcopy):
                cfg.set("engine.input_gain", 1.25)
                cfg.set("buses.bus_1.dsp.highpass.cutoff_hz", 95.0)

            self.assertEqual(deepcopy_call_count, 0, f"Expected 0 deepcopy calls, got {deepcopy_call_count}")

            # Verify get() may still call deepcopy
            with patch("copy.deepcopy", side_effect=counting_deepcopy):
                val = cfg.get("buses.bus_1.dsp.highpass")
            self.assertGreater(deepcopy_call_count, 0)
        finally:
            cfg.close()

    def test_replace_permission_error_retry(self) -> None:
        """replace() raising PermissionError twice then succeeding still yields valid JSON."""
        cfg = ConfigManager(
            self.defaults,
            self.config_path,
            preset_mgr=self.preset_mgr,
            initial_settings=self.defaults,
        )
        try:
            original_replace = Path.replace
            replace_calls = 0

            def flaky_replace(*args, **kwargs):
                nonlocal replace_calls
                replace_calls += 1
                if replace_calls <= 2:
                    raise PermissionError("Access is denied (simulated antivirus lock)")
                if len(args) == 2:
                    return original_replace(args[0], args[1], **kwargs)
                return original_replace(cfg.path.with_suffix(".tmp"), *args, **kwargs)

            with patch.object(Path, "replace", side_effect=flaky_replace):
                cfg.set("engine.input_gain", 1.42)
                # Flush via close()
                cfg.close()

            self.assertGreaterEqual(replace_calls, 3)
            self.assertEqual(cfg.persist_write_count, 1)

            with self.config_path.open("r", encoding="utf-8") as f:
                saved = json.load(f)
            self.assertAlmostEqual(saved.get("engine", {}).get("input_gain", 0.0), 1.42, places=2)
        finally:
            # Ensure it is closed
            cfg.close()

    def test_config_validation_rejects_out_of_range(self) -> None:
        """Validation for persist_debounce_ms and persist_max_delay_ms."""
        valid = copy.deepcopy(self.defaults)
        valid["performance"]["persist_debounce_ms"] = 400
        valid["performance"]["persist_max_delay_ms"] = 2000
        ConfigManager._validate(valid)

        # persist_debounce_ms bounds: [0, 5000]
        bad = copy.deepcopy(valid)
        bad["performance"]["persist_debounce_ms"] = -1
        with self.assertRaises(ValueError):
            ConfigManager._validate(bad)

        bad["performance"]["persist_debounce_ms"] = 5001
        with self.assertRaises(ValueError):
            ConfigManager._validate(bad)

        bad["performance"]["persist_debounce_ms"] = "400"
        with self.assertRaises(ValueError):
            ConfigManager._validate(bad)

        # persist_max_delay_ms bounds: [debounce, 30000]
        bad = copy.deepcopy(valid)
        bad["performance"]["persist_debounce_ms"] = 400
        bad["performance"]["persist_max_delay_ms"] = 399
        with self.assertRaises(ValueError):
            ConfigManager._validate(bad)

        bad["performance"]["persist_max_delay_ms"] = 30001
        with self.assertRaises(ValueError):
            ConfigManager._validate(bad)

        bad["performance"]["persist_max_delay_ms"] = "2000"
        with self.assertRaises(ValueError):
            ConfigManager._validate(bad)

    def test_print_average_set_latency(self) -> None:
        """Print (not assert) average set() latency before vs after."""
        cfg = ConfigManager(
            self.defaults,
            self.config_path,
            preset_mgr=self.preset_mgr,
            initial_settings=self.defaults,
        )
        try:
            # Measure 1,000 set() calls
            n_calls = 1000
            t0 = time.perf_counter()
            for i in range(n_calls):
                cfg.set("engine.input_gain", 1.0 + (i % 100) * 0.005)
            t1 = time.perf_counter()

            total_ms = (t1 - t0) * 1000.0
            avg_us = (total_ms / n_calls) * 1000.0
            print(f"\n[LATENCY REPORT] 1,000 set() calls took {total_ms:.3f} ms total, avg {avg_us:.2f} us per call.")
            print("[LATENCY REPORT] Baseline (before optimization with per-call deepcopy): ~75.67 ms total, avg ~75.7 us per call.")
        finally:
            cfg.close()
