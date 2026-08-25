"""Unit tests for ui/cli.py command routing, rendering, and help reference."""
import io
import unittest
from unittest.mock import MagicMock, patch

from core.engine import AudioEngine
from ui.cli import COMMANDS, render_menu, run_cli
from utils.config import ConfigManager


class TestCliCommands(unittest.TestCase):
    def setUp(self):
        self.config = ConfigManager.load()
        self.config.factory_reset()
        self.stream_config = {
            "input_rate": 48000.0,
            "output_rate": 48000.0,
            "input_block": 480,
            "output_block": 480,
            "in_channels": 1,
            "out_channels": 1,
        }
        self.engine = AudioEngine(self.stream_config, self.config)

    def tearDown(self):
        self.engine.stop()
        self.config.factory_reset()
        self.config.close()

    def test_commands_table_structure(self):
        expected_cmds = [
            "/mono",
            "/highpass",
            "/transient",
            "/noisegate",
            "/rnnoise",
            "/vad",
            "/deesser",
            "/agc",
            "/compressor",
            "/limiter",
            "/sidetone",
        ]
        actual_cmds = [item[0] for item in COMMANDS]
        self.assertEqual(actual_cmds, expected_cmds)
        for cmd, label, path in COMMANDS:
            self.assertTrue(cmd.startswith("/"))
            self.assertTrue(len(label) > 0)
            self.assertTrue(len(path) > 0)

    def test_render_menu_without_help(self):
        self.config.set("ui.clear_screen", False)
        output = io.StringIO()
        with patch("sys.stdout", output):
            render_menu(self.engine, self.config, help_visible=False)
        rendered = output.getvalue()

        # Labels must appear with ON/OFF but without bracketed shortcuts like [0] or [1]
        self.assertIn("Force Mono Mix (Mixer): OFF", rendered)
        self.assertNotIn("[0]", rendered)
        self.assertNotIn("[1]", rendered)
        self.assertIn("Mic Volume: 1.0x", rendered)
        self.assertIn("Type /help to see available commands.", rendered)
        self.assertNotIn("--- Command Reference ---", rendered)

    def test_render_menu_with_help_and_monitor(self):
        self.config.set("ui.clear_screen", False)
        mock_monitor = MagicMock()
        mock_monitor.active_device_name = "USB Microphone"
        mock_monitor.is_using_backup_device = True

        output = io.StringIO()
        with patch("sys.stdout", output):
            render_menu(self.engine, self.config, help_visible=True, monitor=mock_monitor)
        rendered = output.getvalue()

        self.assertIn("Input Device: USB Microphone (Backup Device)", rendered)
        self.assertIn("--- Command Reference ---", rendered)
        self.assertIn("/mono", rendered)
        self.assertIn("/sidetone", rendered)
        self.assertIn("/reset", rendered)
        self.assertIn("/quit", rendered)
        self.assertIn("/help", rendered)
        self.assertIn("/lm", rendered)
        self.assertIn("/lms", rendered)
        self.assertIn("+", rendered)
        self.assertIn("-", rendered)

    @patch("builtins.input")
    def test_run_cli_dispatch(self, mock_input):
        self.config.set("ui.clear_screen", False)
        # Sequence of user commands: /mono, +, -, /reset, /unknown, /quit
        mock_input.side_effect = ["/mono", "+", "-", "/reset", "/invalid_cmd", "/quit"]

        with patch.object(self.engine, "toggle_feature") as mock_toggle, \
             patch.object(self.engine, "adjust_input_gain") as mock_adjust, \
             patch.object(self.config, "factory_reset") as mock_reset, \
             patch.object(self.engine, "reset_state") as mock_engine_reset:

            run_cli(self.engine, self.config)

            mock_toggle.assert_called_with("engine.force_mono")
            self.assertEqual(mock_adjust.call_count, 2)
            mock_reset.assert_called_once()
            mock_engine_reset.assert_called_once()

    @patch("builtins.input")
    def test_run_cli_help_toggle(self, mock_input):
        self.config.set("ui.clear_screen", False)
        # Sequence: /help (shows help), /help (hides help), /quit
        mock_input.side_effect = ["/help", "/help", "/quit"]

        with patch("ui.cli.render_menu") as mock_render:
            run_cli(self.engine, self.config)
            self.assertEqual(mock_render.call_count, 3)
            # First render: help_visible=False
            self.assertFalse(mock_render.call_args_list[0][1]["help_visible"])
            # Second render: help_visible=True
            self.assertTrue(mock_render.call_args_list[1][1]["help_visible"])
            # Third render: help_visible=False
            self.assertFalse(mock_render.call_args_list[2][1]["help_visible"])


if __name__ == "__main__":
    unittest.main()
