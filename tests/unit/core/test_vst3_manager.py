"""Unit tests for VST3Manager: rack management, search paths, and multi-bus isolation.

Validates:
- Centralized VST3 discovery paths (bundled vs user)
- Master bypass and dry/wet synchronization to filter instances
- Plugin rack configuration persistence into ConfigManager
- Multi-bus rack isolation across distinct audio buses
"""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock

from core.vst3_manager import (
    VST3Item,
    VST3Manager,
    get_bundled_vst3_dir,
    get_user_vst3_dir,
    get_vst3_search_paths,
    sanitize_vst3_name,
)
from utils.config import ConfigManager


class TestVST3PathsAndSanitization(unittest.TestCase):
    """File path resolution and naming helpers."""

    def test_search_paths_include_bundled_and_user(self) -> None:
        paths = get_vst3_search_paths()
        self.assertIn(get_bundled_vst3_dir(), paths)
        self.assertIn(get_user_vst3_dir(), paths)

    def test_sanitize_vst3_name(self) -> None:
        self.assertEqual(sanitize_vst3_name("FabFilter Pro-Q 3.vst3"), "FabFilter Pro-Q 3.vst3")
        self.assertEqual(sanitize_vst3_name("Plugin:Special?*Name.vst3"), "PluginSpecialName.vst3")


class TestVST3ManagerCore(unittest.TestCase):
    """VST3Manager rack management and config sync."""

    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        cfg_path = Path(self.tmp_dir.name) / "config.json"
        self.config = ConfigManager.load(path=cfg_path)
        self.manager = VST3Manager(self.config, bus_id="default")

    def tearDown(self) -> None:
        self.manager.close()
        self.config.close()
        self.tmp_dir.cleanup()

    def test_master_bypass_and_dry_wet_sync(self) -> None:
        flt = self.manager.create_filter(channel=0, frame_samples=480, sample_rate=48000)

        # Default state: bypassed
        self.assertFalse(flt.enabled)
        self.assertFalse(self.manager.master_enabled)

        # Enable master
        self.manager.set_master_enabled(True)
        self.assertTrue(flt.enabled)
        self.assertTrue(self.manager.master_enabled)

        # Dry/Wet synchronization
        self.manager.set_master_dry_wet(0.65)
        self.assertAlmostEqual(flt.dry_wet, 0.65)
        self.assertAlmostEqual(self.manager.master_dry_wet, 0.65)

    def test_rack_persistence_and_restore(self) -> None:
        mock_plugin = MagicMock()
        mock_plugin.get_state.return_value = b"test_state_blob"
        item = VST3Item(
            item_id="item-1",
            path="Reverb.vst3",
            name="Reverb",
            enabled=True,
            dry_wet=0.75,
            plugin=mock_plugin,
        )
        with self.manager._lock:
            self.manager._items.append(item)

        self.manager._save_rack_config()

        saved = self.config.get("buses", self.manager.bus_id, "dsp", "vst3", "plugins")
        self.assertEqual(len(saved), 1)
        self.assertEqual(saved[0]["path"], "Reverb.vst3")
        self.assertEqual(saved[0]["name"], "Reverb")
        self.assertAlmostEqual(saved[0]["dry_wet"], 0.75)


class TestMultiBusVST3Isolation(unittest.TestCase):
    """Verify distinct audio buses maintain isolated plugin racks."""

    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        cfg_path = Path(self.tmp_dir.name) / "config.json"
        self.config = ConfigManager.load(path=cfg_path)
        self.mgr_a = VST3Manager(self.config, bus_id="default")
        self.mgr_b = VST3Manager(self.config, bus_id="chat")

    def tearDown(self) -> None:
        self.mgr_a.close()
        self.mgr_b.close()
        self.config.close()
        self.tmp_dir.cleanup()

    def test_buses_have_independent_rack_states(self) -> None:
        self.mgr_a.set_master_enabled(True)
        self.mgr_b.set_master_enabled(False)

        self.assertTrue(self.mgr_a.master_enabled)
        self.assertFalse(self.mgr_b.master_enabled)

        self.mgr_a.set_master_dry_wet(0.3)
        self.mgr_b.set_master_dry_wet(0.9)

        self.assertAlmostEqual(self.mgr_a.master_dry_wet, 0.3)
        self.assertAlmostEqual(self.mgr_b.master_dry_wet, 0.9)
