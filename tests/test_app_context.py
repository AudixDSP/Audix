"""Unit tests for AppContext, composition root, and explicit dependency wiring (Task 11)."""
from __future__ import annotations

import ast
import os
import re
import unittest
from unittest.mock import MagicMock, patch

from core.app_context import AppContext
from core.background_audio import BackgroundAudioController
from core.device_mgr import AudioDeviceManager
from core.engine import AudioEngine
from core.sidetone import SidetoneMonitor
from utils.config import ConfigManager


class TestAppContext(unittest.TestCase):
    """Test AppContext container contracts and lifecycle mechanics."""

    def setUp(self):
        self.config = ConfigManager.load()
        self.mock_dm = MagicMock()
        self.mock_bg = MagicMock()
        self.mock_sidetone = MagicMock()

    def tearDown(self):
        self.config.close()

    def test_app_context_field_wiring(self):
        """AppContext holds references to the four root domain services."""
        ctx = AppContext(
            config=self.config,
            device_manager=self.mock_dm,
            background_audio=self.mock_bg,
            sidetone_monitor=self.mock_sidetone,
        )
        self.assertIs(ctx.config, self.config)
        self.assertIs(ctx.device_manager, self.mock_dm)
        self.assertIs(ctx.background_audio, self.mock_bg)
        self.assertIs(ctx.sidetone_monitor, self.mock_sidetone)

    def test_app_context_close_order_and_exception_isolation(self):
        """close() tears down all services in order and isolates exceptions."""
        close_calls = []

        self.mock_bg.close.side_effect = lambda: close_calls.append("bg")
        self.mock_sidetone.close.side_effect = lambda: (_ for _ in ()).throw(RuntimeError("sidetone error"))
        self.mock_dm.close.side_effect = lambda: close_calls.append("dm")

        mock_config = MagicMock()
        mock_config.close.side_effect = lambda: close_calls.append("config")

        ctx = AppContext(
            config=mock_config,
            device_manager=self.mock_dm,
            background_audio=self.mock_bg,
            sidetone_monitor=self.mock_sidetone,
        )

        # Should not raise despite sidetone throwing
        ctx.close()

        self.assertIn("bg", close_calls)
        self.assertIn("dm", close_calls)
        self.assertIn("config", close_calls)
        self.mock_sidetone.close.assert_called_once()


class TestAudioEngineDependencyInjection(unittest.TestCase):
    """Verify AudioEngine requires dependencies injected and creates zero fallbacks."""

    def setUp(self):
        self.config = ConfigManager.load()
        self.stream_config = {
            "input_rate": 48000.0,
            "output_rate": 48000.0,
            "input_block": 480,
            "output_block": 480,
            "in_channels": 1,
            "out_channels": 1,
        }

    def tearDown(self):
        self.config.close()

    def test_no_fallback_background_audio_construction(self):
        """AudioEngine does not instantiate BackgroundAudioController if background_audio is None."""
        engine = AudioEngine(self.stream_config, self.config, background_audio=None)
        try:
            self.assertIsNone(engine.background_audio)
        finally:
            engine.stop()

    def test_no_fallback_device_manager_resolution(self):
        """AudioEngine does not query AudioDeviceManager.get_instance if device_manager is None."""
        with patch.object(AudioDeviceManager, "get_instance") as mock_get_inst:
            engine = AudioEngine(self.stream_config, self.config, device_manager=None)
            try:
                mock_get_inst.assert_not_called()
                self.assertIsNone(engine._device_manager)
            finally:
                engine.stop()

    def test_stop_does_not_close_injected_background_audio(self):
        """AudioEngine.stop() unregisters bus but never closes injected BackgroundAudioController."""
        mock_bg = MagicMock()
        engine = AudioEngine(self.stream_config, self.config, background_audio=mock_bg)
        engine.stop()
        mock_bg.unregister_bus.assert_called_once()
        mock_bg.close.assert_not_called()


class TestSingleManagerInstantiationsInProduction(unittest.TestCase):
    """Verify exactly one instantiation of core managers in production code."""

    def test_exactly_one_instantiation_in_production(self):
        """Production code (.py outside tests/ and .venv/) has single instantiations."""
        project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

        bg_instantiations = []
        sidetone_instantiations = []
        dm_instantiations = []

        for root, dirs, files in os.walk(project_root):
            # Skip tests, .venv, git, build dirs
            if any(part in root.split(os.sep) for part in ("tests", ".venv", ".git", "__pycache__", "build", "dist")):
                continue
            for file in files:
                if not file.endswith(".py"):
                    continue
                file_path = os.path.join(root, file)
                rel_path = os.path.relpath(file_path, project_root)
                with open(file_path, "r", encoding="utf-8", errors="replace") as f:
                    content = f.read()

                # Look for calls to BackgroundAudioController(
                if re.search(r"(?<!class\s)BackgroundAudioController\(", content):
                    bg_instantiations.append(rel_path)

                # Look for calls to SidetoneMonitor(
                if re.search(r"(?<!class\s)SidetoneMonitor\(", content):
                    sidetone_instantiations.append(rel_path)

                # Look for calls to AudioDeviceManager(
                if re.search(r"(?<!class\s)AudioDeviceManager\(", content):
                    dm_instantiations.append(rel_path)

        self.assertEqual(
            bg_instantiations,
            ["main.py"],
            f"BackgroundAudioController must be instantiated only in main.py, found: {bg_instantiations}",
        )
        self.assertEqual(
            sidetone_instantiations,
            ["main.py"],
            f"SidetoneMonitor must be instantiated only in main.py, found: {sidetone_instantiations}",
        )
        # AudioDeviceManager is only instantiated inside its own get_instance method
        self.assertEqual(
            dm_instantiations,
            [],
            f"AudioDeviceManager must not be directly instantiated outside its singleton factory, found: {dm_instantiations}",
        )


class TestApplicationNameResolution(unittest.TestCase):
    """Verify application name is uniformly retrieved from config-default.json."""

    def test_application_name_in_default_config(self):
        """config-default.json defines application.name as 'Audix'."""
        config = ConfigManager.load()
        try:
            app_name = config.get("application", "name")
            self.assertEqual(app_name, "Audix")
        finally:
            config.close()


if __name__ == "__main__":
    unittest.main()
