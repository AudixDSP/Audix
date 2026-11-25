"""Unit tests for the dynamic user preset (profile) manager and config integration."""

from __future__ import annotations

import json
import shutil
import tempfile
import unittest
from pathlib import Path

from utils.config import ConfigManager
from utils.paths import bundled_root
from utils.preset_mgr import PresetManager, sanitize_preset_name


class TestPresetManager(unittest.TestCase):
    """Test suite for PresetManager file operations and lifecycles."""

    def setUp(self) -> None:
        self.temp_dir = Path(tempfile.mkdtemp())
        self.preset_dir = self.temp_dir / "presets"
        self.mgr = PresetManager(self.preset_dir)

    def tearDown(self) -> None:
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_rename_preset_case_only_preserves_file(self) -> None:
        self.mgr.create_preset("podcast", {"dsp": {}, "engine": {}})
        renamed = self.mgr.rename_preset("podcast", "Podcast")
        self.assertEqual(renamed, "Podcast")
        self.assertTrue(self.mgr.has_preset("Podcast"))
        loaded = self.mgr.load_preset("Podcast")
        self.assertEqual(loaded["name"], "Podcast")

    def test_create_preset_rejects_duplicate(self) -> None:
        self.mgr.create_preset("UniqueProfile", {"dsp": {}, "engine": {}})
        with self.assertRaises(FileExistsError):
            self.mgr.create_preset("UniqueProfile", {"dsp": {}, "engine": {}})

    def test_sanitize_preset_name_rejects_windows_reserved(self) -> None:
        self.assertEqual(sanitize_preset_name("CON"), "Untitled Preset")
        self.assertEqual(sanitize_preset_name("nul"), "Untitled Preset")
        self.assertEqual(sanitize_preset_name("Profile..."), "Profile")

    def test_sanitize_preset_name(self) -> None:
        self.assertEqual(sanitize_preset_name("Gaming 2026!"), "Gaming 2026!")
        self.assertEqual(sanitize_preset_name('Test / \\ : * ? " < > | Profile'), "Test Profile")
        self.assertEqual(sanitize_preset_name("   "), "Untitled Preset")

    def test_default_presets_seeded(self) -> None:
        presets = self.mgr.list_presets()
        self.assertIn("Default", presets)
        self.assertIn("Gaming", presets)
        self.assertIn("Work Meetings", presets)
        self.assertNotIn("Music", presets)
        self.assertEqual(self.mgr.load_preset("Default")["dsp"]["chain"], [])
        self.assertIn("Broadcasting", presets)
        # Default should always be first
        self.assertEqual(presets[0], "Default")

    def test_load_and_save_preset(self) -> None:
        data = self.mgr.load_preset("Gaming")
        self.assertEqual(data["name"], "Gaming")
        self.assertFalse(data["dsp"]["rnnoise"]["enabled"])
        self.assertEqual(data["dsp"]["chain"], ["highpass", "transient_removal", "noise_gate", "rnnoise", "compressor", "limiter"])

        # Modify and save
        data["dsp"]["highpass"]["cutoff_hz"] = 120.0
        self.mgr.save_preset("Gaming", data)

        reloaded = self.mgr.load_preset("Gaming")
        self.assertEqual(reloaded["dsp"]["highpass"]["cutoff_hz"], 120.0)

    def test_create_and_delete_preset(self) -> None:
        custom_data = {
            "dsp": {"highpass": {"enabled": True, "cutoff_hz": 150.0}},
            "engine": {"force_mono": True, "input_gain": 2.0},
        }
        created_name = self.mgr.create_preset("Podcast Custom", custom_data)
        self.assertEqual(created_name, "Podcast Custom")
        self.assertTrue(self.mgr.has_preset("Podcast Custom"))
        self.assertIn("Podcast Custom", self.mgr.list_presets())

        # Delete it
        deleted = self.mgr.delete_preset("Podcast Custom")
        self.assertTrue(deleted)
        self.assertFalse(self.mgr.has_preset("Podcast Custom"))

    def test_cannot_delete_last_preset(self) -> None:
        # Delete all presets except one
        for p in self.mgr.list_presets()[1:]:
            self.mgr.delete_preset(p)

        remaining = self.mgr.list_presets()
        self.assertEqual(len(remaining), 1)

        with self.assertRaises(ValueError):
            self.mgr.delete_preset(remaining[0])

    def test_rename_preset_raises_on_collision(self) -> None:
        self.mgr.create_preset("Alpha", {"dsp": {}, "engine": {}})
        self.mgr.create_preset("Beta", {"dsp": {}, "engine": {}})

        with self.assertRaises(FileExistsError):
            self.mgr.rename_preset("Alpha", "Beta")

        self.assertTrue(self.mgr.has_preset("Alpha"))
        self.assertTrue(self.mgr.has_preset("Beta"))

    def test_rename_preset_case_only_rolls_back_on_failure(self) -> None:
        from unittest.mock import patch

        self.mgr.create_preset(
            "podcast",
            {"dsp": {"highpass": {"cutoff_hz": 115.0}}, "engine": {}},
        )
        staging = self.preset_dir / ".Podcast.rename.tmp"

        with patch.object(self.mgr, "save_preset", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                self.mgr.rename_preset("podcast", "Podcast")

        self.assertTrue(self.mgr.has_preset("podcast"))
        self.assertFalse(staging.exists())
        loaded = self.mgr.load_preset("podcast")
        self.assertEqual(loaded["dsp"]["highpass"]["cutoff_hz"], 115.0)

    def test_save_preset_extracts_bus_engine_not_global_engine(self) -> None:
        multi_bus_settings = {
            "active_bus": "bus_2",
            "engine": {"input_gain": 9.9, "force_mono": False},
            "buses": {
                "bus_1": {
                    "dsp": {"highpass": {"cutoff_hz": 80.0}},
                    "engine": {"input_gain": 1.0, "force_mono": False},
                },
                "bus_2": {
                    "dsp": {"highpass": {"cutoff_hz": 140.0}},
                    "engine": {
                        "raw_input_gain": 1.2,
                        "input_gain": 1.75,
                        "output_gain": 0.85,
                        "force_mono": True,
                    },
                },
            },
        }
        self.mgr.save_preset("BusEnginePreset", multi_bus_settings)
        loaded = self.mgr.load_preset("BusEnginePreset")

        self.assertEqual(loaded["dsp"]["highpass"]["cutoff_hz"], 140.0)
        self.assertEqual(loaded["engine"]["raw_input_gain"], 1.2)
        self.assertEqual(loaded["engine"]["input_gain"], 1.75)
        self.assertEqual(loaded["engine"]["output_gain"], 0.85)
        self.assertTrue(loaded["engine"]["force_mono"])


class TestConfigManagerPresetIntegration(unittest.TestCase):
    """Test suite for ConfigManager dynamic preset integration and COW notifications."""

    def setUp(self) -> None:
        self.temp_dir = Path(tempfile.mkdtemp())
        self.config_path = self.temp_dir / "config.json"
        self.preset_dir = self.temp_dir / "presets"
        self.preset_mgr = PresetManager(self.preset_dir)

        # Base defaults
        default_file = bundled_root() / "config-default.json"
        with default_file.open("r", encoding="utf-8") as f:
            defaults = json.load(f)

        self.config = ConfigManager(defaults, self.config_path, preset_mgr=self.preset_mgr)

    def tearDown(self) -> None:
        self.config.close()
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_apply_preset(self) -> None:
        notified = []
        self.config.subscribe(lambda path, val: notified.append((path, val)))

        self.config.apply_preset("Gaming")
        self.assertEqual(self.config.get_active_preset(), "Gaming")
        self.assertFalse(self.config.get("buses.bus_1.dsp.rnnoise.enabled"))
        self.assertEqual(self.config.get("buses.bus_1.dsp.chain"), ["highpass", "transient_removal", "noise_gate", "rnnoise", "compressor", "limiter"])
        bus_1_dsp = self.config.get("buses.bus_1.dsp")
        self.assertIn("deepfilter", bus_1_dsp)
        self.assertFalse(self.config.get("buses.bus_1.dsp.deepfilter.enabled"))
        self.assertIn("instances", bus_1_dsp)

        # Assert no '' notification on apply
        full_resets = [n for n in notified if n[0] == ""]
        self.assertEqual(len(full_resets), 0)
        self.assertIn(("buses.bus_1.active_preset", "Gaming"), notified)
        self.assertIn("buses.bus_1.dsp", [n[0] for n in notified])
        self.assertIn("buses.bus_1.engine", [n[0] for n in notified])

    def test_save_current_as_preset(self) -> None:
        self.config.set("buses.bus_1.dsp.highpass.cutoff_hz", 200.0)
        self.config.save_current_as_preset("Custom Profile")

        self.assertIn("Custom Profile", self.config.list_presets())
        loaded = self.preset_mgr.load_preset("Custom Profile")
        self.assertEqual(loaded["dsp"]["highpass"]["cutoff_hz"], 200.0)

    def test_delete_active_preset_falls_back(self) -> None:
        self.config.create_preset("Temporary Profile")
        self.assertEqual(self.config.get_active_preset(), "Temporary Profile")

        fallback = self.config.delete_preset("Temporary Profile")
        self.assertNotEqual(fallback, "Temporary Profile")
        self.assertEqual(self.config.get_active_preset(), fallback)
        self.assertNotIn("Temporary Profile", self.config.list_presets())

    def test_rename_preset(self) -> None:
        self.config.create_preset("Old Profile")
        self.assertEqual(self.config.get_active_preset(), "Old Profile")

        renamed = self.config.rename_preset("Old Profile", "New Profile")
        self.assertEqual(renamed, "New Profile")
        self.assertEqual(self.config.get_active_preset(), "New Profile")
        self.assertIn("New Profile", self.config.list_presets())
        self.assertNotIn("Old Profile", self.config.list_presets())

    def test_apply_preset_bus_isolation(self) -> None:
        """Applying a preset to bus_2 leaves bus_1 dsp, engine, and active_preset unchanged."""
        bus_2_id = self.config.add_bus(name="Bus 2")
        bus_1_dsp_before = self.config.get("buses.bus_1.dsp")
        bus_1_engine_before = self.config.get("buses.bus_1.engine")
        bus_1_preset_before = self.config.get_active_preset("bus_1")

        self.config.apply_preset("Gaming", bus_id=bus_2_id)

        self.assertEqual(self.config.get_active_preset(bus_2_id), "Gaming")
        self.assertEqual(self.config.get("buses.bus_1.dsp"), bus_1_dsp_before)
        self.assertEqual(self.config.get("buses.bus_1.engine"), bus_1_engine_before)
        self.assertEqual(self.config.get_active_preset("bus_1"), bus_1_preset_before)

    def test_delete_preset_used_by_two_buses_falls_both_back(self) -> None:
        """Deleting a preset used by two buses falls both back to the fallback preset."""
        bus_2_id = self.config.add_bus(name="Bus 2")
        custom_name = self.config.create_preset("Shared Preset", bus_id="bus_1")
        self.config.apply_preset(custom_name, bus_id="bus_1")
        self.config.apply_preset(custom_name, bus_id=bus_2_id)
        self.assertEqual(self.config.get_active_preset("bus_1"), custom_name)
        self.assertEqual(self.config.get_active_preset(bus_2_id), custom_name)

        fallback = self.config.delete_preset(custom_name)
        self.assertNotEqual(fallback, custom_name)

        self.assertEqual(self.config.get_active_preset("bus_1"), fallback)
        self.assertEqual(self.config.get_active_preset(bus_2_id), fallback)
        self.assertNotIn(custom_name, self.config.list_presets())

    def test_apply_old_preset_with_sidetone_does_not_touch_sidetone(self) -> None:
        """An old preset file containing sidetone applies without touching sidetone.*."""
        old_preset_data = {
            "name": "Legacy Preset",
            "description": "Old preset containing sidetone and invalid engine keys",
            "dsp": {
                "rnnoise": {"enabled": True},
            },
            "engine": {
                "input_gain": 1.8,
                "raw_input_gain": 0.9,
                "unexpected_engine_key": 42,
            },
            "sidetone": {
                "enabled": True,
                "volume": 0.95,
                "saved_device_name": "Old Monitor",
            },
        }
        legacy_path = self.preset_dir / "Legacy Preset.json"
        with legacy_path.open("w", encoding="utf-8") as f:
            json.dump(old_preset_data, f)

        self.config.set("sidetone.enabled", False)
        self.config.set("sidetone.volume", 0.3)
        self.config.set("sidetone.saved_device_name", "Initial Monitor")

        self.config.apply_preset("Legacy Preset", bus_id="bus_1")

        self.assertTrue(self.config.get("buses.bus_1.dsp.rnnoise.enabled"))
        self.assertEqual(self.config.get("buses.bus_1.engine.input_gain"), 1.8)
        self.assertEqual(self.config.get("buses.bus_1.engine.raw_input_gain"), 0.9)
        with self.assertRaises(KeyError):
            self.config.get("buses.bus_1.engine.unexpected_engine_key")

        self.assertFalse(self.config.get("sidetone.enabled"))
        self.assertEqual(self.config.get("sidetone.volume"), 0.3)
        self.assertEqual(self.config.get("sidetone.saved_device_name"), "Initial Monitor")

    def test_user_overrides_persist_across_load(self) -> None:
        """Verify that user tweaks saved in config.json are not clobbered by presets on load."""
        # 1. User selects Gaming preset and customizes a DSP cutoff
        self.config.apply_preset("Gaming")
        self.config.set("buses.bus_1.dsp.highpass.cutoff_hz", 175.0)
        self.config.set("buses.bus_1.device.saved_input_name", "HyperX Mic")

        # 2. Flush and close
        self.config.close()

        # 3. Reload config from disk via ConfigManager.load()
        reloaded = ConfigManager.load(path=self.config_path, preset_mgr=self.preset_mgr)
        try:
            self.assertEqual(reloaded.get_active_preset(), "Gaming")
            # Must retain user override (175.0), not the stock Gaming preset template
            self.assertEqual(reloaded.get("buses.bus_1.dsp.highpass.cutoff_hz"), 175.0)
            self.assertEqual(reloaded.get("buses.bus_1.device.saved_input_name"), "HyperX Mic")
        finally:
            reloaded.close()

    def test_delta_overrides_saved_to_disk(self) -> None:
        """Verify that only modified keys (delta) are written to config.json."""
        # Only change one specific setting
        self.config.set("ui.start_minimized_to_tray", True)
        self.config.close()

        with self.config_path.open("r", encoding="utf-8") as f:
            saved_json = json.load(f)

        # Baseline default has start_minimized_to_tray: false
        # The saved json should ONLY have the delta: {"ui": {"start_minimized_to_tray": True}}
        self.assertIn("ui", saved_json)
        self.assertEqual(saved_json["ui"], {"start_minimized_to_tray": True})
        # Keys that were not modified should not be present in saved_json
        self.assertNotIn("audio", saved_json)
        self.assertNotIn("background_audio", saved_json)
        self.assertNotIn("dsp", saved_json)


if __name__ == "__main__":
    unittest.main()
