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

    def test_unconfigured_bus_raises_key_error(self) -> None:
        """buses.bus_9.dsp.highpass.cutoff_hz raises KeyError because bus_9 does not exist."""
        self.assertNotIn("bus_9", self.config.get_buses())
        with self.assertRaises(KeyError) as ctx:
            self.config.get("buses.bus_9.dsp.highpass.cutoff_hz")
        self.assertIn("buses.bus_9.dsp.highpass.cutoff_hz", str(ctx.exception))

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
