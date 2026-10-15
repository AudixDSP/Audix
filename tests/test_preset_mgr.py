"""Unit tests for the dynamic user preset (profile) manager and config integration."""
import json
import shutil
import tempfile
import unittest
from pathlib import Path

from utils.config import ConfigManager
from utils.preset_mgr import DEFAULT_PRESETS, PresetManager, sanitize_preset_name


class TestPresetManager(unittest.TestCase):
    """Test suite for PresetManager file operations and lifecycles."""

    def setUp(self) -> None:
        self.temp_dir = Path(tempfile.mkdtemp())
        self.preset_dir = self.temp_dir / "presets"
        self.mgr = PresetManager(self.preset_dir)

    def tearDown(self) -> None:
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_sanitize_preset_name(self) -> None:
        self.assertEqual(sanitize_preset_name("Gaming 2026!"), "Gaming 2026!")
        self.assertEqual(sanitize_preset_name('Test / \\ : * ? " < > | Profile'), "Test Profile")
        self.assertEqual(sanitize_preset_name("   "), "Untitled Preset")

    def test_default_presets_seeded(self) -> None:
        presets = self.mgr.list_presets()
        self.assertIn("Default", presets)
        self.assertIn("Gaming", presets)
        self.assertIn("Work Meetings", presets)
        self.assertIn("Music", presets)
        self.assertIn("Broadcasting", presets)
        # Default should always be first
        self.assertEqual(presets[0], "Default")

    def test_load_and_save_preset(self) -> None:
        data = self.mgr.load_preset("Gaming")
        self.assertEqual(data["name"], "Gaming")
        self.assertTrue(data["dsp"]["rnnoise_enabled"])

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


class TestConfigManagerPresetIntegration(unittest.TestCase):
    """Test suite for ConfigManager dynamic preset integration and COW notifications."""

    def setUp(self) -> None:
        self.temp_dir = Path(tempfile.mkdtemp())
        self.config_path = self.temp_dir / "config.json"
        self.preset_dir = self.temp_dir / "presets"
        self.preset_mgr = PresetManager(self.preset_dir)

        # Base defaults
        default_file = Path(__file__).resolve().parents[1] / "config-default.json"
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
        self.assertTrue(self.config.get("dsp", "rnnoise_enabled"))
        self.assertIn("deepfilter_enabled", self.config.get("dsp"))
        self.assertIn("deepfilter", self.config.get("dsp"))
        self.assertIn("ir_convolution", self.config.get("dsp"))
        self.assertIn("vst3", self.config.get("dsp"))

        # Verify broadcast notification with full reset key ""
        full_resets = [n for n in notified if n[0] == ""]
        self.assertGreaterEqual(len(full_resets), 1)
        self.assertEqual(full_resets[-1][1]["active_preset"], "Gaming")

    def test_save_current_as_preset(self) -> None:
        self.config.set("dsp.highpass.cutoff_hz", 200.0)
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

    def test_user_overrides_persist_across_load(self) -> None:
        """Verify that user tweaks saved in config.json are not clobbered by presets on load."""
        # 1. User selects Gaming preset and customizes a DSP cutoff
        self.config.apply_preset("Gaming")
        self.config.set("dsp.highpass.cutoff_hz", 175.0)
        self.config.set("device.saved_input_name", "HyperX Mic")

        # 2. Flush and close
        self.config.close()

        # 3. Reload config from disk via ConfigManager.load()
        reloaded = ConfigManager.load(path=self.config_path, preset_mgr=self.preset_mgr)
        try:
            self.assertEqual(reloaded.get_active_preset(), "Gaming")
            # Must retain user override (175.0), not the stock Gaming preset template
            self.assertEqual(reloaded.get("dsp", "highpass", "cutoff_hz"), 175.0)
            self.assertEqual(reloaded.get("device", "saved_input_name"), "HyperX Mic")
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
