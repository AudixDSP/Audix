"""Unified unit tests for ConfigManager: multi-bus schema, debounced persistence, and validation.

Validates:
- Multi-bus schema: bus creation, deletion, template inheritance, and cross-bus mutation isolation
- Unconfigured bus KeyError guarantees
- Debounced asynchronous file persistence (rapid mutations coalesce into single write)
- Schema validation: bounds, types, and disallowed keys
"""

from __future__ import annotations

import json
import shutil
import tempfile
import time
import unittest
from pathlib import Path

from utils.config import ConfigManager
from utils.config_schema import validate_settings
from utils.paths import bundled_root
from utils.preset_manager import PresetManager


class TestConfigMultiBusAndSchema(unittest.TestCase):
    """Multi-bus lifecycle and isolation tests."""

    def setUp(self) -> None:
        self.temp_dir = Path(tempfile.mkdtemp())
        self.config_path = self.temp_dir / "config.json"
        self.preset_dir = self.temp_dir / "presets"
        self.preset_mgr = PresetManager(self.preset_dir)

        default_file = bundled_root() / "config-default.json"
        with default_file.open("r", encoding="utf-8") as f:
            self.defaults = json.load(f)

        self.config = ConfigManager(self.defaults, self.config_path, preset_mgr=self.preset_mgr)

    def tearDown(self) -> None:
        self.config.close()
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_unconfigured_bus_raises_key_error(self) -> None:
        self.assertNotIn("bus_9", self.config.get_buses())
        with self.assertRaises(KeyError):
            self.config.get("buses.bus_9.dsp.highpass.cutoff_hz")

    def test_editing_bus_2_never_changes_bus_1(self) -> None:
        bus_2_id = self.config.add_bus(name="Second Bus")
        self.assertEqual(bus_2_id, "bus_2")

        # Mutate bus_2 only
        self.config.set("buses.bus_2.dsp.highpass.cutoff_hz", 150.0)
        self.config.set("buses.bus_2.engine.input_gain", 2.5)

        # bus_1 must retain default values
        self.assertEqual(self.config.get("buses.bus_1.dsp.highpass.cutoff_hz"), 80.0)
        self.assertEqual(self.config.get("buses.bus_1.engine.input_gain"), 1.0)
        self.assertEqual(self.config.get("buses.bus_2.dsp.highpass.cutoff_hz"), 150.0)
        self.assertEqual(self.config.get("buses.bus_2.engine.input_gain"), 2.5)

    def test_add_and_remove_bus_lifecycle(self) -> None:
        new_bus = self.config.add_bus(name="Gaming")
        self.assertIn(new_bus, self.config.get_buses())
        self.assertEqual(self.config.get(f"buses.{new_bus}.name"), "Gaming")

        fallback = self.config.delete_bus(new_bus)
        self.assertEqual(fallback, "bus_1")
        self.assertNotIn(new_bus, self.config.get_buses())

    def test_validation_rejects_invalid_config_on_load(self) -> None:
        bad_cfg = self.temp_dir / "bad_config.json"
        bad_cfg.write_text(json.dumps({"audio": {"target_rate": 44100}}), encoding="utf-8")
        with self.assertRaises(ValueError):
            ConfigManager.load(config_path=bad_cfg)

    def test_set_rejects_invalid_values_per_validation_rules(self) -> None:
        invalid_cases = [
            ("audio.target_rate", 44100),
            ("audio.frame_ms", 20),
            ("performance.prepare_workers", 99),
            ("performance.prepare_workers", True),
            ("performance.process_priority", "realtime"),
            ("performance.mmcss_task", "   "),
            ("performance.persist_max_delay_ms", 10),
            ("background_audio.media_player.volume", 5.0),
            ("background_audio.app_audio.enabled", "yes"),
            ("routing_matrix.default_cell.enabled", "true"),
            ("routing_matrix.default_cell.volume", 3.5),
            ("routing_matrix.default_cell.ducking", 1),
            ("routing_matrix.default_mic_self_cell.enabled", "no"),
            ("routing_matrix.default_mic_self_cell.volume", -0.5),
            ("routing_matrix.volume_min", -1.0),
            ("routing_matrix.volume_max", 5.0),
            ("routing_matrix.volume_step", 0.0),
            ("calibration.silence_duration_s", 0.5),
            ("calibration.silence_duration_s", 16.0),
            ("calibration.silence_duration_s", True),
            ("calibration.speech_duration_s", 1.5),
            ("calibration.speech_duration_s", 25.0),
            ("calibration.speech_duration_s", "6.0"),
        ]
        for path, bad_val in invalid_cases:
            before = self.config.get(path)
            with self.subTest(path=path, bad_val=bad_val):
                with self.assertRaises(ValueError):
                    self.config.set(path, bad_val)
                self.assertEqual(self.config.get(path), before)


class TestConfigPersistenceDebounce(unittest.TestCase):
    """Debounced asynchronous disk persistence."""

    def setUp(self) -> None:
        self.temp_dir = Path(tempfile.mkdtemp())
        self.config_path = self.temp_dir / "config.json"
        self.preset_dir = self.temp_dir / "presets"
        self.preset_mgr = PresetManager(self.preset_dir)

        default_file = bundled_root() / "config-default.json"
        with default_file.open("r", encoding="utf-8") as f:
            self.defaults = json.load(f)

    def tearDown(self) -> None:
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_rapid_set_coalesces_into_single_write(self) -> None:
        cfg = ConfigManager.load(config_path=self.config_path, preset_mgr=self.preset_mgr)
        cfg.close()

        cfg = ConfigManager(
            self.defaults,
            self.config_path,
            preset_mgr=self.preset_mgr,
            initial_settings=self.defaults,
        )
        try:
            # 50 rapid set calls
            for i in range(50):
                cfg.set("buses.bus_1.engine.input_gain", float(i) * 0.1)

            # Wait for debounce flush
            time.sleep(0.6)
            self.assertEqual(cfg.get("buses.bus_1.engine.input_gain"), 4.9)
            # Write count should be low (debounced)
            self.assertLessEqual(cfg.persist_write_count, 2)
        finally:
            cfg.close()

    def test_factory_reset_not_dropped_by_concurrent_set(self) -> None:
        import threading
        from unittest.mock import patch

        import utils.config as config_mod

        self.defaults["performance"]["persist_debounce_ms"] = 20
        cfg = ConfigManager(
            self.defaults,
            self.config_path,
            preset_mgr=self.preset_mgr,
            initial_settings=self.defaults,
        )
        in_first_write = threading.Event()
        release_first_write = threading.Event()
        real_atomic_replace = config_mod.atomic_replace
        write_calls = 0

        def blocking_atomic_replace(src: Path, dst: Path) -> None:
            nonlocal write_calls
            write_calls += 1
            if write_calls == 1:
                in_first_write.set()
                release_first_write.wait(timeout=2.0)
            real_atomic_replace(src, dst)

        unlink_calls: list[Path] = []
        real_unlink = Path.unlink

        def spy_unlink(path_self: Path, missing_ok: bool = False) -> None:
            if path_self == self.config_path:
                unlink_calls.append(path_self)
            real_unlink(path_self, missing_ok=missing_ok)

        try:
            with patch.object(config_mod, "atomic_replace", side_effect=blocking_atomic_replace), patch.object(
                Path, "unlink", autospec=True, side_effect=spy_unlink
            ):
                # Trigger an initial write and pause the persist worker inside atomic_replace
                cfg.set("buses.bus_1.dsp.highpass.cutoff_hz", 190.0)
                self.assertTrue(in_first_write.wait(timeout=2.0))

                # Enqueue factory_reset() followed immediately by set() while worker is busy
                cfg.factory_reset()
                cfg.set("ui.start_minimized_to_tray", True)
                self.assertTrue(cfg._reset_pending)

                # Unblock worker and flush
                release_first_write.set()
                cfg.close()

            # Reset must have executed (unlink called) and pre-reset override must not survive
            self.assertGreaterEqual(len(unlink_calls), 1)
            self.assertTrue(self.config_path.exists())
            saved = json.loads(self.config_path.read_text(encoding="utf-8"))
            self.assertEqual(saved.get("ui", {}).get("start_minimized_to_tray"), True)
            self.assertEqual(saved.get("buses", {}).get("bus_1", {}), {})
        finally:
            release_first_write.set()
            cfg.close()


class TestAuxiliaryAudioConfig(unittest.TestCase):
    """Schema and validation tests for auxiliary audio configuration."""

    def setUp(self) -> None:
        self.temp_dir = Path(tempfile.mkdtemp())
        self.config_path = self.temp_dir / "config.json"
        self.preset_dir = self.temp_dir / "presets"
        self.preset_mgr = PresetManager(self.preset_dir)

        default_file = bundled_root() / "config-default.json"
        with default_file.open("r", encoding="utf-8") as f:
            self.defaults = json.load(f)

        self.config = ConfigManager(self.defaults, self.config_path, preset_mgr=self.preset_mgr)

    def tearDown(self) -> None:
        self.config.close()
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_auxiliary_audio_defaults(self) -> None:
        """Verify default values for media_player and app_audio config sections."""
        self.assertTrue(self.config.get("background_audio.media_player.enabled"))
        self.assertEqual(self.config.get("background_audio.media_player.volume"), 1.0)
        self.assertTrue(self.config.get("background_audio.app_audio.enabled"))
        self.assertEqual(self.config.get("background_audio.app_audio.volume"), 1.0)

    def test_auxiliary_audio_validation(self) -> None:
        """Verify type and range validation on auxiliary audio keys."""
        import copy

        # Media player volume bounds (0.0 to 2.0)
        bad_settings = copy.deepcopy(self.defaults)
        bad_settings["background_audio"]["media_player"]["volume"] = -0.1
        with self.assertRaises(ValueError):
            validate_settings(bad_settings)

        bad_settings = copy.deepcopy(self.defaults)
        bad_settings["background_audio"]["media_player"]["volume"] = 2.5
        with self.assertRaises(ValueError):
            validate_settings(bad_settings)

        # App audio volume bounds
        bad_settings = copy.deepcopy(self.defaults)
        bad_settings["background_audio"]["app_audio"]["volume"] = 3.0
        with self.assertRaises(ValueError):
            validate_settings(bad_settings)

        # Boolean type checks
        bad_settings = copy.deepcopy(self.defaults)
        bad_settings["background_audio"]["media_player"]["enabled"] = "not_a_bool"
        with self.assertRaises(ValueError):
            validate_settings(bad_settings)

        bad_settings = copy.deepcopy(self.defaults)
        bad_settings["background_audio"]["app_audio"]["enabled"] = 123
        with self.assertRaises(ValueError):
            validate_settings(bad_settings)

        # Valid assignments
        self.config.set("background_audio.media_player.enabled", False)
        self.assertFalse(self.config.get("background_audio.media_player.enabled"))

        self.config.set("background_audio.app_audio.enabled", True)
        self.assertTrue(self.config.get("background_audio.app_audio.enabled"))


class TestCalibrationConfig(unittest.TestCase):
    """Schema defaults and validation bounds for calibration configuration."""

    def setUp(self) -> None:
        self.temp_dir = Path(tempfile.mkdtemp())
        self.config_path = self.temp_dir / "config.json"
        self.preset_dir = self.temp_dir / "presets"
        self.preset_mgr = PresetManager(self.preset_dir)

        default_file = bundled_root() / "config-default.json"
        with default_file.open("r", encoding="utf-8") as f:
            self.defaults = json.load(f)

        self.config = ConfigManager(self.defaults, self.config_path, preset_mgr=self.preset_mgr)

    def tearDown(self) -> None:
        self.config.close()
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_calibration_defaults(self) -> None:
        """Verify standard calibration duration defaults in config-default.json."""
        self.assertEqual(self.config.get("calibration.silence_duration_s"), 4.0)
        self.assertEqual(self.config.get("calibration.speech_duration_s"), 6.0)
        self.assertNotIn("room_duration_s", self.config.get("calibration"))

    def test_calibration_validation_bounds_and_types(self) -> None:
        """Verify calibration duration schema bounds (inclusive) and type enforcement."""
        import copy

        invalid_matrix = [
            ("silence_duration_s", 0.9),
            ("silence_duration_s", 15.1),
            ("silence_duration_s", True),
            ("silence_duration_s", "4.0"),
            ("speech_duration_s", 1.9),
            ("speech_duration_s", 20.1),
            ("speech_duration_s", False),
            ("speech_duration_s", "6.0"),
        ]
        for key, bad_val in invalid_matrix:
            with self.subTest(key=key, bad_val=bad_val):
                bad_settings = copy.deepcopy(self.defaults)
                bad_settings["calibration"][key] = bad_val
                with self.assertRaises(ValueError):
                    validate_settings(bad_settings)

        # Inclusive boundary and int/float assignments must succeed
        valid_cases = [
            ("calibration.silence_duration_s", 1.0),
            ("calibration.silence_duration_s", 15),
            ("calibration.speech_duration_s", 2.0),
            ("calibration.speech_duration_s", 20),
        ]
        for path_str, good_val in valid_cases:
            with self.subTest(path=path_str, good_val=good_val):
                self.config.set(path_str, good_val)
                self.assertEqual(self.config.get(path_str), good_val)


class TestVoiceprintConfig(unittest.TestCase):
    """Schema defaults and bus propagation tests for voiceprint configuration."""

    def setUp(self) -> None:
        self.temp_dir = Path(tempfile.mkdtemp())
        self.config_path = self.temp_dir / "config.json"
        self.preset_dir = self.temp_dir / "presets"
        self.preset_mgr = PresetManager(self.preset_dir)

        default_file = bundled_root() / "config-default.json"
        with default_file.open("r", encoding="utf-8") as f:
            self.defaults = json.load(f)

        self.config = ConfigManager(self.defaults, self.config_path, preset_mgr=self.preset_mgr)

    def tearDown(self) -> None:
        self.config.close()
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_voiceprint_defaults_in_bus_1(self) -> None:
        """Verify buses.bus_1.dsp.voice_isolation_tse defaults exist."""
        expected_tse = {
            "enabled": False,
            "profile_name": "",
            "model_name": "",
            "model_path": "",
            "enrollment_duration_s": 3.0,
        }
        self.assertEqual(self.config.get("buses.bus_1.dsp.voice_isolation_tse"), expected_tse)

    def test_voiceprint_defaults_propagate_to_new_bus(self) -> None:
        """Verify newly added buses inherit isolated voice isolation defaults."""
        bus_2_id = self.config.add_bus(name="Secondary Bus")
        expected_tse = self.config.get("buses.bus_1.dsp.voice_isolation_tse")
        self.assertEqual(self.config.get(f"buses.{bus_2_id}.dsp.voice_isolation_tse"), expected_tse)

        # Mutating bus_2 voice isolation must not affect bus_1
        self.config.set(f"buses.{bus_2_id}.dsp.voice_isolation_tse.enabled", True)
        self.assertFalse(self.config.get("buses.bus_1.dsp.voice_isolation_tse.enabled"))
        self.assertTrue(self.config.get(f"buses.{bus_2_id}.dsp.voice_isolation_tse.enabled"))


class TestSettingsSchemaValidation(unittest.TestCase):
    """Schema validation rules for application settings exposed in config-default.json."""

    def setUp(self) -> None:
        default_file = bundled_root() / "config-default.json"
        with default_file.open("r", encoding="utf-8") as f:
            self.defaults = json.load(f)

    def test_valid_settings_boundaries(self) -> None:
        import copy

        valid_cases = [
            (("device", "failover_poll_ms"), 200),
            (("device", "failover_poll_ms"), 5000),
            (("audio", "resampler_converter"), "sinc_best"),
            (("audio", "resampler_converter"), "linear"),
            (("audio", "stream_latency"), "high"),
            (("audio", "worker_poll_timeout_ms"), 10),
            (("audio", "worker_poll_timeout_ms"), 500),
            (("persistence", "shutdown_timeout_ms"), 500),
            (("persistence", "shutdown_timeout_ms"), 5000),
            (("ui", "theme"), "auto"),
            (("ui", "theme"), "dark"),
            (("ui", "theme"), "light"),
        ]
        for (section, key), val in valid_cases:
            with self.subTest(section=section, key=key, val=val):
                settings = copy.deepcopy(self.defaults)
                settings[section][key] = val
                validate_settings(settings)

    def test_invalid_settings_rejected(self) -> None:
        import copy

        invalid_cases = [
            (("device", "failover_poll_ms"), 199),
            (("device", "failover_poll_ms"), 5001),
            (("device", "failover_poll_ms"), True),
            (("audio", "resampler_converter"), "invalid_algo"),
            (("audio", "stream_latency"), "ultra"),
            (("audio", "worker_poll_timeout_ms"), 9),
            (("audio", "worker_poll_timeout_ms"), 501),
            (("persistence", "shutdown_timeout_ms"), 499),
            (("persistence", "shutdown_timeout_ms"), 5001),
            (("ui", "theme"), "midnight"),
        ]
        for (section, key), val in invalid_cases:
            with self.subTest(section=section, key=key, val=val):
                settings = copy.deepcopy(self.defaults)
                settings[section][key] = val
                with self.assertRaises(ValueError):
                    validate_settings(settings)
