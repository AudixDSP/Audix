import os
import sys
import time
import unittest
from unittest.mock import MagicMock, patch
import numpy as np




from core.device_mgr import AudioDeviceManager
from core.engine import AudioEngine
from core.buffer import BoundedFrameQueue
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
        time.sleep(0.1)

        self.assertTrue(self.monitor.is_enabled)
        self.assertEqual(self.monitor.active_device_index, 5)
        self.assertEqual(self.monitor.active_device_name, "Headphones Monitor")
        mock_stream.start.assert_called_once()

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

        frame = np.ones(480, dtype=np.float32) * 0.4
        self.monitor.push_frame(frame, mono=True)

        outdata = np.zeros((480, 2), dtype=np.float32)
        self.monitor._output_callback(outdata, 480, None, None)

        np.testing.assert_allclose(outdata, 0.4, rtol=1e-5)

    @patch("core.sidetone.sd.OutputStream")
    @patch("core.sidetone.sd.query_devices")
    def test_config_subscription_enable_disable(self, mock_query, mock_stream_cls):
        mock_query.return_value = {
            "name": "Default Output",
            "max_output_channels": 2,
            "default_samplerate": 48000.0,
        }
        mock_stream = MagicMock()
        mock_stream_cls.return_value = mock_stream

        self.config.set("sidetone.enabled", True)
        time.sleep(0.1)
        self.assertTrue(self.monitor.is_enabled)

        self.config.set("sidetone.enabled", False)
        time.sleep(0.1)
        self.assertFalse(self.monitor.is_enabled)

    def test_config_subscription_volume(self):
        self.config.set("sidetone.volume", 0.75)
        self.assertAlmostEqual(self.monitor.volume, 0.75)

    @patch("core.sidetone.sd.OutputStream")
    @patch("core.sidetone.sd.query_devices")
    def test_auto_enable_at_construction_if_config_enabled(self, mock_query, mock_stream_cls):
        mock_query.return_value = {
            "name": "Startup Output",
            "max_output_channels": 2,
            "default_samplerate": 48000.0,
        }
        mock_stream = MagicMock()
        mock_stream_cls.return_value = mock_stream

        self.config.set("sidetone.enabled", True)
        mon2 = SidetoneMonitor(self.device_mgr, self.config)
        try:
            time.sleep(0.1)
            self.assertTrue(mon2.is_enabled)
        finally:
            mon2.close()

    def test_output_callback_backlog_trim(self):
        queue = BoundedFrameQueue(capacity=16, frame_shape=(480, 2))
        self.monitor._queue = queue
        for _ in range(10):
            slot = queue.reserve_write()
            queue.commit_write(480)
        self.assertEqual(queue.size, 10)

        outdata = np.zeros((480, 2), dtype=np.float32)
        self.monitor._output_callback(outdata, 480, None, None)
        self.assertLessEqual(queue.size, 2)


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
        self.device_mgr = AudioDeviceManager(self.config)

    def tearDown(self):
        self.config.factory_reset()
        self.config.close()

    def test_only_source_bus_engine_pushes_frames(self):
        fake_monitor = MagicMock()
        fake_monitor.is_enabled = True
        fake_monitor.push_frame = MagicMock()

        self.config.add_bus("Bus 2")
        engine_1 = AudioEngine(self.stream_config, self.config, sidetone_monitor=fake_monitor, bus_id="bus_1")
        engine_2 = AudioEngine(self.stream_config, self.config, sidetone_monitor=fake_monitor, bus_id="bus_2")

        try:
            self.config.set("sidetone.source_bus", "bus_1")

            chunk = np.ones((480, 1), dtype=np.float32)
            engine_1._process_mono(chunk, 480)
            fake_monitor.push_frame.assert_called_once()

            fake_monitor.push_frame.reset_mock()
            engine_2._process_mono(chunk, 480)
            fake_monitor.push_frame.assert_not_called()
        finally:
            engine_1.stop()
            engine_2.stop()

    def test_changing_source_bus_switches_pusher_without_restarting_engines(self):
        fake_monitor = MagicMock()
        fake_monitor.is_enabled = True
        fake_monitor.push_frame = MagicMock()

        self.config.add_bus("Bus 2")
        engine_1 = AudioEngine(self.stream_config, self.config, sidetone_monitor=fake_monitor, bus_id="bus_1")
        engine_2 = AudioEngine(self.stream_config, self.config, sidetone_monitor=fake_monitor, bus_id="bus_2")

        try:
            self.config.set("sidetone.source_bus", "bus_1")

            chunk = np.ones((480, 1), dtype=np.float32)
            engine_1._process_mono(chunk, 480)
            self.assertEqual(fake_monitor.push_frame.call_count, 1)

            # Switch source_bus to bus_2 without restarting engines
            self.config.set("sidetone.source_bus", "bus_2")
            fake_monitor.push_frame.reset_mock()

            # Now engine_1 should NOT push frames
            engine_1._process_mono(chunk, 480)
            fake_monitor.push_frame.assert_not_called()

            # engine_2 SHOULD push frames
            engine_2._process_mono(chunk, 480)
            fake_monitor.push_frame.assert_called_once()
        finally:
            engine_1.stop()
            engine_2.stop()

    def test_deleting_source_bus_moves_source_bus_to_fallback(self):
        fake_monitor = MagicMock()
        fake_monitor.is_enabled = True
        fake_monitor.push_frame = MagicMock()

        self.config.add_bus("Bus 2")
        engine_1 = AudioEngine(self.stream_config, self.config, sidetone_monitor=fake_monitor, bus_id="bus_1")
        engine_2 = AudioEngine(self.stream_config, self.config, sidetone_monitor=fake_monitor, bus_id="bus_2")

        try:
            self.config.set("sidetone.source_bus", "bus_2")
            self.assertEqual(self.config.get("sidetone", "source_bus"), "bus_2")

            notifications = []
            self.config.subscribe(lambda p, v: notifications.append((p, v)))

            fallback = self.config.delete_bus("bus_2")
            self.assertEqual(fallback, "bus_1")
            self.assertEqual(self.config.get("sidetone", "source_bus"), "bus_1")
            self.assertIn(("sidetone.source_bus", "bus_1"), notifications)

            # engine_1 receives notification and is now the pusher
            fake_monitor.push_frame.reset_mock()
            chunk = np.ones((480, 1), dtype=np.float32)
            engine_1._process_mono(chunk, 480)
            fake_monitor.push_frame.assert_called_once()
        finally:
            engine_1.stop()
            engine_2.stop()

    def test_sidetone_push_frame_taps_post_gain_and_background(self):
        fake_monitor = MagicMock()
        fake_monitor.is_enabled = True
        fake_monitor.push_frame = MagicMock()

        fake_bg = MagicMock()
        engine = AudioEngine(self.stream_config, self.config, background_audio=fake_bg, sidetone_monitor=fake_monitor, bus_id="bus_1")
        try:
            self.config.set("sidetone.source_bus", "bus_1")
            engine.input_gain = 2.0
            engine.last_input_gain = 2.0

            engine._pipelines[0].process = MagicMock(return_value=(np.ones(480, dtype=np.float32) * 0.1, None))

            def mock_mix(output, mono, *args, **kwargs):
                output += 0.5

            fake_bg.mix_into = MagicMock(side_effect=mock_mix)

            chunk = np.ones((480, 1), dtype=np.float32)
            engine._process_mono(chunk, 480)

            fake_monitor.push_frame.assert_called_once()
            passed_frame = fake_monitor.push_frame.call_args[0][0]
            np.testing.assert_allclose(passed_frame, 0.7, rtol=1e-5)
        finally:
            engine.stop()

    def test_sidetone_volume_config_and_output_callback(self):
        monitor = SidetoneMonitor(self.device_mgr, self.config)
        try:
            self.config.set("sidetone.volume", 0.6)
            self.assertAlmostEqual(monitor.volume, 0.6)

            mock_queue = MagicMock()
            mock_queue.size = 1
            mock_queue.empty.return_value = False
            sample_frame = np.ones((480, 2), dtype=np.float32)
            mock_queue.reserve_read.return_value = (sample_frame, 480)
            monitor._queue = mock_queue

            outdata = np.zeros((480, 2), dtype=np.float32)
            monitor._output_callback(outdata, 480, None, None)

            np.testing.assert_allclose(outdata, 0.6, rtol=1e-5)
        finally:
            monitor.close()


if __name__ == "__main__":
    unittest.main()
