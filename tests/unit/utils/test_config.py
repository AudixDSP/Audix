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
from utils.paths import bundled_root
from utils.preset_mgr import PresetManager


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
            ConfigManager.load(path=bad_cfg)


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
        cfg = ConfigManager.load(path=self.config_path, preset_mgr=self.preset_mgr)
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
        self.assertFalse(self.config.get("background_audio.app_audio.enabled"))
        self.assertEqual(self.config.get("background_audio.app_audio.volume"), 1.0)
        self.assertEqual(self.config.get("background_audio.app_audio.process_name"), "")

    def test_auxiliary_audio_validation(self) -> None:
        """Verify type and range validation on auxiliary audio keys."""
        import copy

        # Media player volume bounds (0.0 to 2.0)
        bad_settings = copy.deepcopy(self.defaults)
        bad_settings["background_audio"]["media_player"]["volume"] = -0.1
        with self.assertRaises(ValueError):
            ConfigManager._validate(bad_settings)

        bad_settings = copy.deepcopy(self.defaults)
        bad_settings["background_audio"]["media_player"]["volume"] = 2.5
        with self.assertRaises(ValueError):
            ConfigManager._validate(bad_settings)

        # App audio volume bounds
        bad_settings = copy.deepcopy(self.defaults)
        bad_settings["background_audio"]["app_audio"]["volume"] = 3.0
        with self.assertRaises(ValueError):
            ConfigManager._validate(bad_settings)

        # Boolean type checks
        bad_settings = copy.deepcopy(self.defaults)
        bad_settings["background_audio"]["media_player"]["enabled"] = "not_a_bool"
        with self.assertRaises(ValueError):
            ConfigManager._validate(bad_settings)

        bad_settings = copy.deepcopy(self.defaults)
        bad_settings["background_audio"]["app_audio"]["enabled"] = 123
        with self.assertRaises(ValueError):
            ConfigManager._validate(bad_settings)

        # String type check on process_name
        bad_settings = copy.deepcopy(self.defaults)
        bad_settings["background_audio"]["app_audio"]["process_name"] = 12345
        with self.assertRaises(ValueError):
            ConfigManager._validate(bad_settings)

        # Valid assignments
        self.config.set("background_audio.media_player.enabled", False)
        self.assertFalse(self.config.get("background_audio.media_player.enabled"))

        self.config.set("background_audio.app_audio.enabled", True)
        self.assertTrue(self.config.get("background_audio.app_audio.enabled"))

        self.config.set("background_audio.app_audio.process_name", "spotify.exe")
        self.assertEqual(self.config.get("background_audio.app_audio.process_name"), "spotify.exe")

