"""Unit tests for SidetoneMonitor and sidetone output routing."""
import time
import unittest
from unittest.mock import MagicMock, patch
import numpy as np

from core.device_mgr import AudioDeviceManager
from core.engine import AudioEngine
from core.sidetone import SidetoneMonitor
from utils.config import ConfigManager


class TestSidetoneDeviceManager(unittest.TestCase):
    def setUp(self):
        self.config = ConfigManager.load()
        self.config.factory_reset()
        self.device_mgr = AudioDeviceManager(self.config)

    def tearDown(self):
        self.config.factory_reset()
        self.config.close()

    @patch("core.device_mgr.sd.default")
    def test_default_output_device_index_fallback(self, mock_default):
        with patch.object(self.device_mgr, "default_host_api_index", return_value=None):
            mock_default.device = [1, 7]
            self.assertEqual(self.device_mgr.default_output_device_index(), 7)

    def test_default_output_device_index_host_api(self):
        with patch.object(self.device_mgr, "default_host_api_index", return_value=0), \
             patch.object(self.device_mgr, "list_host_apis", return_value=[{"index": 0, "default_output_device": 42}]):
            self.assertEqual(self.device_mgr.default_output_device_index(), 42)


class TestSidetoneMonitor(unittest.TestCase):
    def setUp(self):
        self.config = ConfigManager.load()
        self.config.factory_reset()
        self.device_mgr = AudioDeviceManager(self.config)
        self.monitor = SidetoneMonitor(self.device_mgr, self.config)

    def tearDown(self):
        self.monitor.close()
        self.config.factory_reset()
        self.config.close()

    def test_initial_state_disabled(self):
        self.assertFalse(self.monitor.is_enabled)
        self.assertIsNone(self.monitor.active_device_index)
        self.assertIsNone(self.monitor.active_device_name)

    @patch("core.sidetone.sd.OutputStream")
    @patch("core.sidetone.sd.query_devices")
    def test_enable_and_disable_lifecycle(self, mock_query, mock_stream_cls):
        mock_query.return_value = {
            "name": "Headphones Monitor",
            "max_output_channels": 2,
            "default_samplerate": 48000.0,
        }
        mock_stream = MagicMock()
        mock_stream_cls.return_value = mock_stream

        self.monitor.enable(device_index=5)
        # Wait for worker thread condition variable processing
        time.sleep(0.1)

        self.assertTrue(self.monitor.is_enabled)
        self.assertEqual(self.monitor.active_device_index, 5)
        self.assertEqual(self.monitor.active_device_name, "Headphones Monitor")
        mock_stream.start.assert_called_once()

        # Disable
        self.monitor.disable()
        time.sleep(0.1)

        self.assertFalse(self.monitor.is_enabled)
        mock_stream.stop.assert_called()
        mock_stream.close.assert_called()

    @patch("core.sidetone.sd.OutputStream")
    @patch("core.sidetone.sd.query_devices")
    def test_hot_swap_device(self, mock_query, mock_stream_cls):
        def query_side_effect(idx, *args, **kwargs):
            return {
                "name": f"Device {idx}",
                "max_output_channels": 2,
                "default_samplerate": 48000.0,
            }

        mock_query.side_effect = query_side_effect
        mock_stream = MagicMock()
        mock_stream_cls.return_value = mock_stream

        self.monitor.enable(device_index=2)
        time.sleep(0.1)
        self.assertEqual(self.monitor.active_device_index, 2)

        self.monitor.set_device(3)
        time.sleep(0.1)
        self.assertEqual(self.monitor.active_device_index, 3)
        self.assertEqual(self.monitor.active_device_name, "Device 3")

    @patch("core.sidetone.sd.OutputStream")
    @patch("core.sidetone.sd.query_devices")
    def test_error_isolation_on_open_failure(self, mock_query, mock_stream_cls):
        mock_query.side_effect = RuntimeError("Device inaccessible")

        self.monitor.enable(device_index=99)
        time.sleep(0.1)

        # Should fail safely without throwing exception
        self.assertFalse(self.monitor.is_enabled)
        self.assertIsNone(self.monitor._stream)

    @patch("core.sidetone.sd.OutputStream")
    @patch("core.sidetone.sd.query_devices")
    def test_push_frame_and_output_callback(self, mock_query, mock_stream_cls):
        mock_query.return_value = {
            "name": "Headphones Monitor",
            "max_output_channels": 2,
            "default_samplerate": 48000.0,
        }
        mock_stream = MagicMock()
        mock_stream_cls.return_value = mock_stream

        self.monitor.enable(device_index=1)
        time.sleep(0.1)

        # Push a mono frame
        frame = np.ones(480, dtype=np.float32) * 0.4
        self.monitor.push_frame(frame, mono=True)

        # Call output_callback
        outdata = np.zeros((480, 2), dtype=np.float32)
        self.monitor._output_callback(outdata, 480, None, None)

        # Should contain 0.4 replicated to stereo
        np.testing.assert_allclose(outdata, 0.4, rtol=1e-5)


class TestSidetoneEngineIntegration(unittest.TestCase):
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

    def test_sidetone_disabled_by_default_in_engine(self):
        self.assertFalse(self.engine.sidetone_monitor.is_enabled)

    def test_sidetone_config_subscription(self):
        with patch.object(self.engine.sidetone_monitor, "enable") as mock_enable, \
             patch.object(self.engine.sidetone_monitor, "disable") as mock_disable:
            self.config.set("sidetone.enabled", True)
            mock_enable.assert_called_once()

            self.config.set("sidetone.enabled", False)
            mock_disable.assert_called_once()

    def test_sidetone_push_frame_taps_post_gain_and_background(self):
        # Enable monitor mock
        self.engine.sidetone_monitor._enabled = True
        self.engine.sidetone_monitor.push_frame = MagicMock()

        # Set mic input gain to 2.0
        self.engine.input_gain = 2.0
        self.engine.last_input_gain = 2.0

        # Mock pipeline output: 0.1
        self.engine._pipelines[0].process = MagicMock(return_value=(np.ones(480, dtype=np.float32) * 0.1, None))

        # Mock background audio to add 0.5
        def mock_mix(output, mono, *args, **kwargs):
            output += 0.5

        self.engine._background_audio.mix_into = MagicMock(side_effect=mock_mix)

        chunk = np.ones((480, 1), dtype=np.float32)
        self.engine._process_mono(chunk, 480)

        # push_frame should have been called once with the combined audio: 0.1 * 2.0 + 0.5 = 0.7
        self.engine.sidetone_monitor.push_frame.assert_called_once()
        passed_frame = self.engine.sidetone_monitor.push_frame.call_args[0][0]
        np.testing.assert_allclose(passed_frame, 0.7, rtol=1e-5)

    def test_sidetone_not_auto_enabled_at_startup_even_if_config_true(self):
        # Set sidetone.enabled = True in config prior to constructing a new engine
        self.config.set("sidetone.enabled", True)
        engine2 = AudioEngine(self.stream_config, self.config)
        try:
            # Immediately after construction, sidetone monitor must remain disabled
            self.assertFalse(engine2.sidetone_monitor.is_enabled)
        finally:
            engine2.stop()

    def test_start_engine_reenables_sidetone_when_configured(self):
        from ui.main_window import AudixMainWindow
        from PyQt6.QtWidgets import QApplication

        _ = QApplication.instance() or QApplication([])

        self.config.set("sidetone.enabled", True)
        self.config.set("sidetone.device_index", 2)

        mock_dm = MagicMock()
        mock_dm.get_stream_config.return_value = self.stream_config
        mock_dm.create_streams.return_value = (MagicMock(), MagicMock())

        with patch("ui.main_window.AudioEngine") as mock_engine_cls, \
             patch("ui.main_window.InputDeviceMonitor"):
            mock_engine = MagicMock()
            mock_engine_cls.return_value = mock_engine

            with patch.object(AudixMainWindow, "__init__", return_value=None):
                window = AudixMainWindow()
                window._config = self.config
                window._dm = mock_dm
                window._bg_audio = MagicMock()
                window._status = MagicMock()
                window._set_engine_running_ui = MagicMock()
                window._stop_engine = MagicMock()

                AudixMainWindow._start_engine(window, 0, 1)

                mock_engine.sidetone_monitor.enable.assert_called_once_with(2)

    def test_sidetone_volume_config_and_output_callback(self):
        # Configure volume
        self.config.set("sidetone.volume", 0.6)
        self.assertAlmostEqual(self.engine.sidetone_monitor.volume, 0.6)

        # Mock queue with 1.0 samples
        mock_queue = MagicMock()
        mock_queue.empty.return_value = False
        sample_frame = np.ones((480, 2), dtype=np.float32)
        mock_queue.reserve_read.return_value = (sample_frame, 480)
        self.engine.sidetone_monitor._queue = mock_queue

        outdata = np.zeros((480, 2), dtype=np.float32)
        self.engine.sidetone_monitor._output_callback(outdata, 480, None, None)

        # Output should be scaled by volume (1.0 * 0.6 = 0.6)
        np.testing.assert_allclose(outdata, 0.6, rtol=1e-5)


if __name__ == "__main__":
    unittest.main()
