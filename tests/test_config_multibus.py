"""Tests for multi-bus configuration schema, template fallback, isolation, persistence and lifecycle."""
import json
import shutil
import tempfile
import unittest
from pathlib import Path

from utils.config import ConfigManager
from utils.preset_mgr import PresetManager


class TestConfigManagerMultiBusFeatures(unittest.TestCase):
    """Test suite covering multi-bus requirements in Task 1."""

    def setUp(self) -> None:
        self.temp_dir = Path(tempfile.mkdtemp())
        self.config_path = self.temp_dir / "config.json"
        self.preset_dir = self.temp_dir / "presets"
        self.preset_mgr = PresetManager(self.preset_dir)

        default_file = Path(__file__).resolve().parents[1] / "config-default.json"
        with default_file.open("r", encoding="utf-8") as f:
            self.defaults = json.load(f)

        self.config = ConfigManager(self.defaults, self.config_path, preset_mgr=self.preset_mgr)

    def tearDown(self) -> None:
        self.config.close()
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_template_fallback_for_unconfigured_bus(self) -> None:
        """buses.bus_9.dsp.highpass.cutoff_hz falls back to defaults['buses']['bus_1'] without warning."""
        self.assertNotIn("bus_9", self.config.get_buses())
        val = self.config.get("buses.bus_9.dsp.highpass.cutoff_hz")
        expected = self.defaults["buses"]["bus_1"]["dsp"]["highpass"]["cutoff_hz"]
        self.assertEqual(val, expected)
        self.assertEqual(val, 80.0)

        # Non-existent key under template should still return default or None
        self.assertIsNone(self.config.get("buses.bus_9.dsp.nonexistent_filter.param"))
        self.assertEqual(self.config.get("buses.bus_9.dsp.nonexistent_filter.param", default=42), 42)

    def test_editing_bus_2_never_changes_bus_1(self) -> None:
        """Modifying bus_2 settings leaves bus_1 completely unchanged."""
        bus_2_id = self.config.add_bus(name="Second Bus")
        self.assertEqual(bus_2_id, "bus_2")

        # Initial values for both buses
        self.assertEqual(self.config.get("buses.bus_1.dsp.highpass.cutoff_hz"), 80.0)
        self.assertEqual(self.config.get("buses.bus_2.dsp.highpass.cutoff_hz"), 80.0)
        self.assertEqual(self.config.get("buses.bus_1.engine.input_gain"), 1.0)
        self.assertEqual(self.config.get("buses.bus_2.engine.input_gain"), 1.0)

        # Mutate bus_2 DSP, engine, and name
        self.config.set("buses.bus_2.dsp.highpass.cutoff_hz", 150.0)
        self.config.set("buses.bus_2.engine.input_gain", 1.8)
        self.config.rename_bus("bus_2", "Modified Bus 2")

        # bus_2 reflects changes
        self.assertEqual(self.config.get("buses.bus_2.dsp.highpass.cutoff_hz"), 150.0)
        self.assertEqual(self.config.get("buses.bus_2.engine.input_gain"), 1.8)
        self.assertEqual(self.config.get("buses.bus_2.name"), "Modified Bus 2")

        # bus_1 remains completely untouched
        self.assertEqual(self.config.get("buses.bus_1.dsp.highpass.cutoff_hz"), 80.0)
        self.assertEqual(self.config.get("buses.bus_1.engine.input_gain"), 1.0)
        self.assertEqual(self.config.get("buses.bus_1.name"), "Primary Bus")

    def test_deleting_bus_1_then_reloading_keeps_it_deleted(self) -> None:
        """Deleting bus_1 then reloading from disk keeps bus_1 deleted."""
        bus_2_id = self.config.add_bus(name="Remaining Bus")
        self.assertEqual(bus_2_id, "bus_2")

        fallback = self.config.delete_bus("bus_1")
        self.assertEqual(fallback, "bus_2")
        self.assertNotIn("bus_1", self.config.get_buses())
        self.assertIn("bus_2", self.config.get_buses())

        # Persist and close
        self.config.close()

        # Reload from disk
        reloaded = ConfigManager.load(path=self.config_path, preset_mgr=self.preset_mgr)
        try:
            buses = reloaded.get_buses()
            self.assertNotIn("bus_1", buses)
            self.assertIn("bus_2", buses)
            self.assertEqual(reloaded.get_active_bus(), "bus_2")
            self.assertEqual(buses["bus_2"]["name"], "Remaining Bus")
        finally:
            reloaded.close()

    def test_legacy_config_migration_into_bus_1_once_no_write_back(self) -> None:
        """A legacy config.json migrates into bus_1 exactly once and legacy keys are not written back."""
        # Create a raw legacy config on disk
        legacy_data = {
            "dsp": {
                "highpass": {"enabled": True, "cutoff_hz": 125.0},
                "chain": ["highpass", "compressor", "limiter"],
            },
            "device": {
                "saved_input_name": "Legacy Input Mic",
                "saved_output_name": "Legacy Output Speaker",
            },
            "engine": {
                "raw_input_gain": 0.8,
                "input_gain": 1.6,
                "output_gain": 0.9,
                "force_mono": True,
            },
            "active_preset": "Gaming",
        }
        with self.config_path.open("w", encoding="utf-8") as f:
            json.dump(legacy_data, f)

        # Load config via ConfigManager.load()
        loaded_config = ConfigManager.load(path=self.config_path, preset_mgr=self.preset_mgr)
        try:
            # Check migrated state under bus_1
            bus_1 = loaded_config.get_bus("bus_1")
            self.assertIsNotNone(bus_1)
            self.assertEqual(bus_1["dsp"]["highpass"]["cutoff_hz"], 125.0)
            self.assertEqual(bus_1["device"]["saved_input_name"], "Legacy Input Mic")
            self.assertEqual(bus_1["device"]["saved_output_name"], "Legacy Output Speaker")
            self.assertEqual(bus_1["engine"]["raw_input_gain"], 0.8)
            self.assertEqual(bus_1["engine"]["input_gain"], 1.6)
            self.assertEqual(bus_1["engine"]["output_gain"], 0.9)
            self.assertTrue(bus_1["engine"]["force_mono"])
            self.assertEqual(bus_1["active_preset"], "Gaming")

            # Verify legacy keys are NOT present at top level in settings
            self.assertIsNone(loaded_config.get("dsp"))
            self.assertIsNone(loaded_config.get("device.saved_input_name"))
            self.assertIsNone(loaded_config.get("device.saved_output_name"))

            # Trigger a write to ensure disk snapshot is updated
            loaded_config.set("buses.bus_1.name", "Migrated Bus 1")
        finally:
            loaded_config.close()

        # Read back the persisted config.json directly from disk
        with self.config_path.open("r", encoding="utf-8") as f:
            persisted_raw = json.load(f)

        # Legacy top-level keys must not be present in persisted JSON
        self.assertNotIn("dsp", persisted_raw)
        self.assertNotIn("active_preset", persisted_raw)
        if "device" in persisted_raw:
            self.assertNotIn("saved_input_name", persisted_raw["device"])
            self.assertNotIn("saved_output_name", persisted_raw["device"])
        if "engine" in persisted_raw:
            self.assertNotIn("raw_input_gain", persisted_raw["engine"])
            self.assertNotIn("input_gain", persisted_raw["engine"])
            self.assertNotIn("output_gain", persisted_raw["engine"])
            self.assertNotIn("force_mono", persisted_raw["engine"])

        # Persisted JSON must have full buses map containing migrated bus_1
        self.assertIn("buses", persisted_raw)
        self.assertIn("bus_1", persisted_raw["buses"])
        self.assertEqual(persisted_raw["buses"]["bus_1"]["name"], "Migrated Bus 1")

    def test_clone_from_resets_devices(self) -> None:
        """clone_from copies dsp, engine, active_preset, but ALWAYS resets device to None."""
        self.config.set("buses.bus_1.device.saved_input_name", "HyperX Mic")
        self.config.set("buses.bus_1.device.saved_output_name", "Realtek Audio")
        self.config.set("buses.bus_1.dsp.highpass.cutoff_hz", 130.0)
        self.config.set("buses.bus_1.engine.input_gain", 1.7)
        self.config.set("buses.bus_1.active_preset", "Broadcasting")

        new_bus_id = self.config.add_bus(name="Cloned Stream", clone_from="bus_1")
        self.assertEqual(new_bus_id, "bus_2")

        cloned_bus = self.config.get_bus(new_bus_id)
        self.assertIsNotNone(cloned_bus)
        self.assertEqual(cloned_bus["name"], "Cloned Stream")
        self.assertEqual(cloned_bus["dsp"]["highpass"]["cutoff_hz"], 130.0)
        self.assertEqual(cloned_bus["engine"]["input_gain"], 1.7)
        self.assertEqual(cloned_bus["active_preset"], "Broadcasting")

        # Devices must be completely reset
        self.assertEqual(
            cloned_bus["device"],
            {"saved_input_name": None, "saved_output_name": None},
        )
        self.assertIsNone(self.config.get(f"buses.{new_bus_id}.device.saved_input_name"))
        self.assertIsNone(self.config.get(f"buses.{new_bus_id}.device.saved_output_name"))

    def test_lifecycle_never_notifies_empty_path(self) -> None:
        """add_bus / delete_bus / set_active_bus never notify '' (full snapshot)."""
        emitted_paths: list[str] = []
        self.config.subscribe(lambda path, val: emitted_paths.append(path))

        # add_bus
        bus_2_id = self.config.add_bus("Bus 2")
        self.assertIn("bus.added", emitted_paths)
        self.assertNotIn("", emitted_paths)
        self.assertNotIn("buses", emitted_paths)
        self.assertNotIn(f"buses.{bus_2_id}", emitted_paths)

        # set_active_bus
        emitted_paths.clear()
        self.config.set_active_bus("bus_2")
        self.assertEqual(emitted_paths, ["active_bus"])
        self.assertNotIn("", emitted_paths)

        # rename_bus
        emitted_paths.clear()
        self.config.rename_bus("bus_2", "Renamed")
        self.assertEqual(emitted_paths, ["buses.bus_2.name"])
        self.assertNotIn("", emitted_paths)

        # delete_bus
        emitted_paths.clear()
        self.config.delete_bus("bus_2")
        self.assertEqual(emitted_paths, ["bus.deleted", "active_bus"])
        self.assertNotIn("", emitted_paths)
        self.assertNotIn("buses", emitted_paths)

    def test_delete_bus_notifies_background_audio_target_buses_when_modified(self) -> None:
        """delete_bus notifies background_audio.target_buses when deleted bus was in target_buses."""
        config = self.config
        config.add_bus(name="Bus 2")
        config.add_bus(name="Bus 3")
        config.set("background_audio.target_buses", ["bus_1", "bus_2"])

        events: list[tuple[str, Any]] = []
        config.subscribe(lambda path, val: events.append((path, val)))

        config.delete_bus("bus_2")

        self.assertIn(("background_audio.target_buses", ["bus_1"]), events)
        self.assertEqual(config.get("background_audio", "target_buses"), ["bus_1"])

    def test_delete_bus_not_in_target_buses_does_not_notify(self) -> None:
        """delete_bus does not emit background_audio.target_buses when deleted bus was not in target_buses."""
        config = self.config
        config.add_bus(name="Bus 2")
        config.add_bus(name="Bus 3")
        config.set("background_audio.target_buses", ["bus_1", "bus_2"])

        events: list[tuple[str, Any]] = []
        config.subscribe(lambda path, val: events.append((path, val)))

        config.delete_bus("bus_3")

        emitted_paths = [path for path, _ in events]
        self.assertNotIn("background_audio.target_buses", emitted_paths)

    def test_factory_reset_removes_legacy_active_preset(self) -> None:
        """factory_reset leaves no top-level active_preset key and resets bus_1 active_preset to Default."""
        config = self.config
        config.factory_reset()

        self.assertNotIn("active_preset", config._settings)
        self.assertEqual(config.get_active_preset("bus_1"), "Default")


if __name__ == "__main__":
    unittest.main()
