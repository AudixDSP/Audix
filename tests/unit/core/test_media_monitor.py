"""Unit tests for MediaMonitor and BackgroundAudioController local monitoring."""

import time
import unittest
from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np

from core.background_audio import BackgroundAudioController, LoadedTrackAudio
from core.buffer import BoundedFrameQueue
from core.media_monitor import MediaMonitor


class TestMediaMonitor(unittest.TestCase):
    """Test suite for MediaMonitor stream management, volume control, and queue routing."""

    def setUp(self) -> None:
        self.mock_config: dict[str, Any] = {
            "audio": {
                "frame_ms": 10,
                "target_rate": 48000,
                "queue_capacity": 64,
                "resampler_converter": "sinc_fastest",
                "stream_dtype": "float32",
                "stream_latency": "low",
            },
            "background_audio": {
                "volume": 1.0,
                "monitor_enabled": False,
                "monitor_volume": 0.8,
                "monitor_device_index": None,
            },
        }
        self.config_mgr = MagicMock()
        self.config_mgr.get.side_effect = lambda section, key, default=None: self.mock_config.get(section, {}).get(key, default)
        self.device_mgr = MagicMock()
        self.device_mgr.default_output_device_index.return_value = 1

        self.monitor = MediaMonitor(
            device_manager=self.device_mgr,
            config=self.config_mgr,
            target_rate=48000,
            channels=2,
        )

    def tearDown(self) -> None:
        self.monitor.close()

    def test_initial_state_and_volume_clamping(self) -> None:
        """Verify initial state and volume clamping bounds."""
        self.assertFalse(self.monitor.is_enabled)
        self.assertAlmostEqual(self.monitor.volume, 0.8, places=3)

        self.monitor.volume = 1.5
        self.assertAlmostEqual(self.monitor.volume, 1.5, places=3)

        # Clamping
        self.monitor.volume = -0.5
        self.assertEqual(self.monitor.volume, 0.0)

        self.monitor.volume = 3.5
        self.assertEqual(self.monitor.volume, 2.0)

    @patch("core.media_monitor.sd")
    def test_enable_and_disable_stream(self, mock_sd) -> None:
        """Verify enable opens stream on worker thread and disable closes it."""
        mock_sd.query_devices.return_value = {
            "name": "Headphones",
            "max_output_channels": 2,
            "default_samplerate": 48000.0,
        }
        mock_stream = MagicMock()
        mock_sd.OutputStream.return_value = mock_stream

        self.monitor.enable(device_index=1)
        # Give worker thread time to process command
        deadline = time.monotonic() + 1.0
        while not self.monitor.is_enabled and time.monotonic() < deadline:
            time.sleep(0.01)

        self.assertTrue(self.monitor.is_enabled)
        self.assertEqual(self.monitor.active_device_index, 1)
        mock_stream.start.assert_called()

        self.monitor.disable()
        deadline = time.monotonic() + 1.0
        while self.monitor.is_enabled and time.monotonic() < deadline:
            time.sleep(0.01)

        self.assertFalse(self.monitor.is_enabled)
        mock_stream.stop.assert_called()

    @patch("core.media_monitor.sd")
    def test_push_frame_and_output_callback(self, mock_sd) -> None:
        """Verify frames pushed are correctly drained and scaled in output callback."""
        mock_sd.query_devices.return_value = {
            "name": "Headphones",
            "max_output_channels": 2,
            "default_samplerate": 48000.0,
        }
        mock_stream = MagicMock()
        mock_sd.OutputStream.return_value = mock_stream

        self.monitor.volume = 0.5
        self.monitor.enable(device_index=1)
        deadline = time.monotonic() + 1.0
        while not self.monitor.is_enabled and time.monotonic() < deadline:
            time.sleep(0.01)

        # Push a stereo frame of 480 samples of ones
        frame = np.ones((480, 2), dtype=np.float32)
        self.monitor.push_frame(frame)

        # Call output callback for 480 frames
        outdata = np.zeros((480, 2), dtype=np.float32)
        self.monitor._output_callback(outdata, 480, None, None)

        # Output should be scaled by volume (0.5)
        np.testing.assert_allclose(outdata, 0.5, rtol=1e-5, atol=1e-5)

    def test_output_callback_backlog_trim(self) -> None:
        queue = BoundedFrameQueue(capacity=16, frame_shape=(480, 2))
        self.monitor._queue = queue
        self.monitor._enabled = True
        for _ in range(10):
            queue.reserve_write()
            queue.commit_write(480)
        self.assertEqual(queue.size, 10)

        outdata = np.zeros((480, 2), dtype=np.float32)
        self.monitor._output_callback(outdata, 480, None, None)
        self.assertLessEqual(queue.size, 2)


class TestBackgroundAudioMonitoring(unittest.TestCase):
    """Test suite for BackgroundAudioController integration with local monitoring."""

    def setUp(self) -> None:
        self.controller = BackgroundAudioController(target_rate=48000, channels=2, start_producer=False)
        num_samples = 48000
        mono = np.ones(num_samples, dtype=np.float32)
        multi = np.ones((num_samples, 2), dtype=np.float32)
        self.controller._active_audio = LoadedTrackAudio(
            index=0,
            path="test_track.mp3",
            multi=multi,
            mono=mono,
            duration_seconds=1.0,
            num_samples=num_samples,
        )
        self.controller._current_index = 0
        self.controller._playlist = [MagicMock()]
        self.controller._playing = True
        self.controller._paused = False
        self.controller._volume = 0.5

    def tearDown(self) -> None:
        self.controller.close()

    def test_monitor_volume_and_toggle_api(self) -> None:
        """Verify monitor properties and volume setters on controller."""
        mock_monitor = MagicMock()
        mock_monitor.volume = 1.0
        mock_monitor.is_enabled = False
        self.controller._monitor = mock_monitor

        self.controller.set_monitor_volume(0.65)
        self.assertAlmostEqual(self.controller.monitor_volume, 0.65, places=2)

        # Status dictionary reflects monitor state
        status = self.controller.get_playback_status()
        self.assertIn("monitor_enabled", status)
        self.assertIn("monitor_volume", status)
        self.assertAlmostEqual(status["monitor_volume"], 0.65, places=2)

    def test_rendering_pushes_to_monitor(self) -> None:
        """Verify rendering in producer pushes stereo media to monitor when enabled."""
        mock_monitor = MagicMock()
        mock_monitor.is_enabled = True
        self.controller._monitor = mock_monitor
        self.controller._last_volume = 0.5

        self.controller._tick_once()

        mock_monitor.push_frame.assert_called_once()
        pushed_frame = mock_monitor.push_frame.call_args[0][0]
        self.assertEqual(pushed_frame.shape, (480, 2))
        np.testing.assert_allclose(pushed_frame, 0.5)

    def test_monitor_consumes_pushed_frames_without_engine(self) -> None:
        """Verify media monitor output callback consumes pushed frames directly."""
        mock_stream = MagicMock()
        with patch("core.media_monitor.sd") as mock_sd:
            mock_sd.query_devices.return_value = {
                "name": "Headphones",
                "max_output_channels": 2,
                "default_samplerate": 48000.0,
            }
            mock_sd.OutputStream.return_value = mock_stream
            self.controller.set_monitor_enabled(True, device_index=1)
            deadline = time.monotonic() + 1.0
            while not self.controller.monitor_enabled and time.monotonic() < deadline:
                time.sleep(0.01)

            # Clear any frames pushed during startup
            if self.controller._monitor and self.controller._monitor._queue:
                self.controller._monitor._queue.clear()

            # Render frame with volume 1.0
            self.controller.set_volume(1.0)
            self.controller._last_volume = 1.0
            self.controller.set_monitor_volume(1.0)
            self.controller._render_next_frame()

            outdata = np.zeros((480, 2), dtype=np.float32)
            if self.controller._monitor is not None:
                self.controller._monitor._output_callback(outdata, 480, None, None)
                np.testing.assert_allclose(outdata, 1.0, rtol=1e-4, atol=1e-4)


if __name__ == "__main__":
    unittest.main()
