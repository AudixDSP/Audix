"""Tests for ConfigBridge bus event emissions and Qt signals."""
import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

os.environ["QT_QPA_PLATFORM"] = "offscreen"

from PyQt6.QtCore import QCoreApplication

from ui.config_bridge import ConfigBridge
from utils.config import ConfigManager
from utils.preset_mgr import PresetManager


class TestBridgeEvents(unittest.TestCase):
    """Verify that ConfigBridge emits bus_list_changed strictly on structural bus events."""

    def setUp(self) -> None:
        self.app = QCoreApplication.instance() or QCoreApplication(sys.argv[:1])
        self.temp_dir = Path(tempfile.mkdtemp())
        self.config_path = self.temp_dir / "config.json"
        self.preset_dir = self.temp_dir / "presets"
        self.preset_mgr = PresetManager(self.preset_dir)

        default_file = Path(__file__).resolve().parents[1] / "config-default.json"
        with default_file.open("r", encoding="utf-8") as f:
            self.defaults = json.load(f)

        self.config = ConfigManager(self.defaults, self.config_path, preset_mgr=self.preset_mgr)
        self.bridge = ConfigBridge(self.config)

        self.bus_list_change_count = 0
        self.bridge.bus_list_changed.connect(self._on_bus_list_changed)

    def tearDown(self) -> None:
        self.config.close()
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def _on_bus_list_changed(self) -> None:
        self.bus_list_change_count += 1

    def test_dsp_cutoff_change_does_not_emit_bus_list_changed(self) -> None:
        """Setting buses.bus_1.dsp.highpass.cutoff_hz does not emit bus_list_changed."""
        self.bus_list_change_count = 0
        self.bridge.set("buses.bus_1.dsp.highpass.cutoff_hz", 150.0)
        self.app.processEvents()
        self.assertEqual(self.bus_list_change_count, 0)

    def test_add_bus_emits_once(self) -> None:
        """add_bus emits bus_list_changed exactly once."""
        self.bus_list_change_count = 0
        new_id = self.bridge.add_bus(name="Bus 2")
        self.app.processEvents()
        self.assertEqual(self.bus_list_change_count, 1)
        self.assertEqual(new_id, "bus_2")

    def test_delete_bus_emits_once(self) -> None:
        """delete_bus on a non-active bus emits bus_list_changed exactly once."""
        new_id = self.bridge.add_bus(name="Bus 2")
        self.app.processEvents()
        self.assertEqual(self.bridge.get_active_bus(), "bus_1")

        self.bus_list_change_count = 0
        self.bridge.delete_bus(new_id)
        self.app.processEvents()
        self.assertEqual(self.bus_list_change_count, 1)

    def test_set_active_bus_emits_once(self) -> None:
        """set_active_bus emits bus_list_changed exactly once."""
        new_id = self.bridge.add_bus(name="Bus 2")
        self.app.processEvents()

        self.bus_list_change_count = 0
        self.bridge.set_active_bus(new_id)
        self.app.processEvents()
        self.assertEqual(self.bus_list_change_count, 1)
        self.assertEqual(self.bridge.get_active_bus(), new_id)

    def test_factory_reset_emits_bus_list_changed_once(self) -> None:
        """factory_reset emits bus_list_changed exactly once."""
        new_id = self.bridge.add_bus(name="Bus 2")
        self.bridge.set_active_bus(new_id)
        self.app.processEvents()

        self.bus_list_change_count = 0
        self.config.factory_reset()
        self.app.processEvents()
        self.assertEqual(self.bus_list_change_count, 1)
        self.assertEqual(self.bridge.get_active_bus(), "bus_1")
        self.assertEqual(list(self.bridge.get_buses().keys()), ["bus_1"])

    def test_factory_reset_emits_preset_list_changed_once(self) -> None:
        """factory_reset emits preset_list_changed exactly once."""
        preset_count = 0

        def on_preset() -> None:
            nonlocal preset_count
            preset_count += 1

        self.bridge.preset_list_changed.connect(on_preset)
        self.config.factory_reset()
        self.app.processEvents()
        self.assertEqual(preset_count, 1)

    def test_notify_devices_changed_from_background_thread(self) -> None:
        """Verify cross-thread notify_devices_changed delivers device_list_updated to GUI thread."""
        import threading
        main_thread_ident = threading.get_ident()
        called_thread_ident = None
        device_update_count = 0

        def on_device_update() -> None:
            nonlocal device_update_count, called_thread_ident
            device_update_count += 1
            called_thread_ident = threading.get_ident()

        self.bridge.device_list_updated.connect(on_device_update)

        worker = threading.Thread(target=self.bridge.notify_devices_changed, daemon=True)
        worker.start()
        worker.join(timeout=2.0)

        self.app.processEvents()

        self.assertEqual(device_update_count, 1)
        self.assertEqual(called_thread_ident, main_thread_ident)

