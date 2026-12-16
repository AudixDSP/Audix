"""Unified unit tests for UI logic, bridges, and Qt thread marshalers.

Validates:
- EngineController lifecycle signals and active bus queries
- ConfigBridge structural bus notifications vs leaf setting changes
- VST3Bridge rack change notifications and execute_on_main thread marshaling
- ParamSlider numeric bounds clamping and feedback loop prevention
- Theme color palette lookup and stylesheet generation
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from typing import cast
from unittest.mock import MagicMock, patch

os.environ["QT_QPA_PLATFORM"] = "offscreen"

from PyQt6.QtCore import QCoreApplication
from PyQt6.QtWidgets import QApplication

from ui.config_bridge import ConfigBridge
from ui.engine_controller import EngineController
from ui.hotkey_manager import is_valid_hotkey, parse_hotkey
from ui.single_instance import SingleInstanceGuard
from ui.theme import DARK_COLORS, LIGHT_COLORS, THEME_DARK, get_theme_color, resolve_theme
from ui.vst3_bridge import VST3Bridge
from ui.widgets.dsp_rack import DSPRack
from ui.widgets.filter_cards.ir_convolution_card import IRConvolutionCard
from ui.widgets.filter_cards.vst3_card import VST3Card
from ui.widgets.param_slider import ParamSlider
from utils.config import ConfigManager
from utils.paths import bundled_root
from utils.preset_manager import PresetManager


class TestEngineController(unittest.TestCase):
    """EngineController Qt signal adapter."""

    def setUp(self) -> None:
        self.app = QCoreApplication.instance() or QCoreApplication(sys.argv[:1])
        self.controller = EngineController(
            config=MagicMock(),
            device_manager=MagicMock(),
        )

    def tearDown(self) -> None:
        self.controller.stop_all(wait=True)

    def test_signals_emit_and_connect(self) -> None:
        started_buses: list[str] = []
        stopped_buses: list[str] = []

        self.controller.started.connect(started_buses.append)
        self.controller.stopped.connect(stopped_buses.append)

        assert self.controller.lifecycle is not None
        assert self.controller.lifecycle._on_started is not None
        assert self.controller.lifecycle._on_stopped is not None
        self.controller.lifecycle._on_started("bus_1")
        self.controller.lifecycle._on_stopped("bus_1")
        self.app.processEvents()

        self.assertEqual(started_buses, ["bus_1"])
        self.assertEqual(stopped_buses, ["bus_1"])


class TestConfigBridgeEvents(unittest.TestCase):
    """ConfigBridge Qt event dispatching."""

    def setUp(self) -> None:
        self.app = QCoreApplication.instance() or QCoreApplication(sys.argv[:1])
        self.temp_dir = Path(tempfile.mkdtemp())
        self.config_path = self.temp_dir / "config.json"
        self.preset_dir = self.temp_dir / "presets"
        self.preset_mgr = PresetManager(self.preset_dir)

        default_file = bundled_root() / "config-default.json"
        with default_file.open("r", encoding="utf-8") as f:
            self.defaults = json.load(f)

        self.config = ConfigManager(self.defaults, self.config_path, preset_mgr=self.preset_mgr)
        self.bridge = ConfigBridge(self.config)

    def tearDown(self) -> None:
        self.config.close()
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_leaf_dsp_change_does_not_emit_bus_list_changed(self) -> None:
        bus_list_changed = False

        def on_change():
            nonlocal bus_list_changed
            bus_list_changed = True

        self.bridge.bus_list_changed.connect(on_change)
        self.bridge.set("buses.bus_1.dsp.highpass.cutoff_hz", 120.0)
        self.app.processEvents()

        self.assertFalse(bus_list_changed)


class TestVST3Bridge(unittest.TestCase):
    """VST3Bridge thread marshaling."""

    def setUp(self) -> None:
        self.app = QCoreApplication.instance() or QCoreApplication(sys.argv[:1])
        self.bridge = VST3Bridge()

    def test_execute_on_main(self) -> None:
        executed = []
        self.bridge.execute_on_main.emit(lambda: executed.append("ok"))
        self.app.processEvents()
        self.assertEqual(executed, ["ok"])


class TestParamSliderAndTheme(unittest.TestCase):
    """ParamSlider numeric boundaries and Theme styling."""

    app: QApplication

    @classmethod
    def setUpClass(cls) -> None:
        cls.app = cast(QApplication, QApplication.instance() or QApplication(sys.argv[:1]))

    def test_slider_clamping_and_feedback_prevention(self) -> None:
        slider = ParamSlider(
            label="Gain",
            min_val=-60.0,
            max_val=12.0,
            initial=0.0,
            step=0.5,
            suffix="dB",
            decimals=1,
        )
        # Clamping
        slider.set_value(50.0)
        self.assertAlmostEqual(slider.value(), 12.0, places=1)
        slider.set_value(-100.0)
        self.assertAlmostEqual(slider.value(), -60.0, places=1)

        # Feedback loop prevention: programmatic set_value must not emit value_changed
        emitted: list[float] = []
        slider.value_changed.connect(emitted.append)
        slider.set_value(5.0)
        self.assertEqual(len(emitted), 0)

    def test_theme_color_lookup_and_symmetry(self) -> None:
        self.assertEqual(DARK_COLORS.keys(), LIGHT_COLORS.keys())
        self.assertEqual(get_theme_color("accent", THEME_DARK), DARK_COLORS["accent"])
        self.assertEqual(resolve_theme(THEME_DARK), THEME_DARK)


class TestHotkeyParsing(unittest.TestCase):
    """Pure hotkey parsing and syntax validation tests."""

    def test_valid_hotkeys(self) -> None:
        self.assertIsNotNone(parse_hotkey("ctrl+shift+alt+m"))
        self.assertIsNotNone(parse_hotkey("win+f9"))
        self.assertTrue(is_valid_hotkey("ctrl+alt+1"))
        self.assertTrue(is_valid_hotkey(""))
        self.assertTrue(is_valid_hotkey("   "))

    def test_invalid_hotkeys(self) -> None:
        self.assertIsNone(parse_hotkey(""))
        self.assertIsNone(parse_hotkey("ctrl+shift"))
        self.assertIsNone(parse_hotkey("ctrl+unknown_key"))
        self.assertFalse(is_valid_hotkey("ctrl+shift"))
        self.assertFalse(is_valid_hotkey("ctrl+notakey"))


class TestSingleInstanceGuard(unittest.TestCase):
    """Pure IPC tests for SingleInstanceGuard local socket activation."""

    def test_second_instance_activates_primary_and_fails_rebind(self) -> None:
        import uuid

        app = QCoreApplication.instance() or QCoreApplication(sys.argv[:1])
        server_name = f"Audix.Test.{uuid.uuid4().hex}"
        primary = SingleInstanceGuard(server_name=server_name)
        secondary = SingleInstanceGuard(server_name=server_name)
        activations: list[bool] = []
        primary.activation_requested.connect(lambda: activations.append(True))

        try:
            self.assertFalse(secondary.try_activate_existing(timeout_ms=150))
            self.assertTrue(primary.start_listening())

            self.assertTrue(secondary.try_activate_existing(timeout_ms=500))
            for _ in range(20):
                app.processEvents()
                if activations:
                    break
            self.assertEqual(len(activations), 1)
        finally:
            secondary.close()
            primary.close()


class TestDSPRackMultiInstance(unittest.TestCase):
    """Test dynamic card creation and manipulation in DSPRack for multi-instance filters."""

    app: QApplication

    @classmethod
    def setUpClass(cls) -> None:
        cls.app = cast(QApplication, QApplication.instance() or QApplication(sys.argv[:1]))

    def setUp(self) -> None:
        self.temp_dir = Path(tempfile.mkdtemp())
        self.config_path = self.temp_dir / "config.json"
        self.preset_dir = self.temp_dir / "presets"
        self.preset_mgr = PresetManager(self.preset_dir)

        default_file = bundled_root() / "config-default.json"
        with default_file.open("r", encoding="utf-8") as f:
            self.defaults = json.load(f)

        self.config = ConfigManager(self.defaults, self.config_path, preset_mgr=self.preset_mgr)
        self.bridge = ConfigBridge(self.config)
        self.rack = DSPRack(bridge=self.bridge)

    def tearDown(self) -> None:
        self.rack.deleteLater()
        self.config.close()
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    @patch("ui.widgets.dsp_rack.announce")
    def test_multi_instance_cards_created_and_managed(self, mock_announce) -> None:
        vst3_id = "vst3:inst-test-1"
        ir_id = "ir_convolution:inst-test-2"

        # Initialize instance configs
        self.bridge.set(
            f"buses.bus_1.dsp.instances.{vst3_id}",
            {
                "type": "vst3",
                "path": "test.vst3",
                "enabled": True,
                "dry_wet": 0.8,
                "parameters": {},
            },
        )
        self.bridge.set(
            f"buses.bus_1.dsp.instances.{ir_id}",
            {
                "type": "ir_convolution",
                "ir_file": "test.wav",
                "enabled": True,
                "mix": 0.5,
                "gain_db": -2.0,
            },
        )
        # Add to chain
        self.bridge.set("buses.bus_1.dsp.chain", ["highpass", vst3_id, ir_id])
        self.app.processEvents()

        self.assertIn(vst3_id, self.rack._cards_by_id)
        self.assertIn(ir_id, self.rack._cards_by_id)
        self.assertIsInstance(self.rack._cards_by_id[vst3_id], VST3Card)
        self.assertIsInstance(self.rack._cards_by_id[ir_id], IRConvolutionCard)

        # Move vst3 down
        self.rack._move_card(vst3_id, 1)
        self.app.processEvents()
        self.assertEqual(
            self.bridge.get("buses.bus_1.dsp.chain"),
            ["highpass", ir_id, vst3_id],
        )

        # Remove IR card
        self.rack._remove_card(ir_id)
        self.app.processEvents()
        self.assertEqual(
            self.bridge.get("buses.bus_1.dsp.chain"),
            ["highpass", vst3_id],
        )
        self.assertNotIn(ir_id, self.rack._cards_by_id)
        instances = self.bridge.get("buses.bus_1.dsp.instances")
        self.assertNotIn(ir_id, instances)


if __name__ == "__main__":
    unittest.main()
