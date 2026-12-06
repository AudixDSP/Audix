"""Unit tests for MediaMonitor and BackgroundAudioController local monitoring."""

import tempfile
import time
import unittest
import wave
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np

from core.auxiliary.controller import BackgroundAudioController
from core.auxiliary.media_monitor import MediaMonitor
from core.buffer import BoundedFrameQueue
from core.routing import MONITOR_DEST_ID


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
                "monitor_enabled": False,
                "monitor_volume": 0.8,
                "monitor_device_index": None,
            },
        }
        self.config_mgr = MagicMock()
        self.config_mgr.get.side_effect = lambda section, key, default=None: self.mock_config.get(section, {}).get(key, default)
        self.device_mgr = MagicMock()
        self.device_mgr.default_output_device_index.return_value = 1
        self.device_mgr.query_devices_safe.return_value = {
            "name": "Headphones",
            "max_output_channels": 2,
            "default_samplerate": 48000.0,
        }

        self.monitor = MediaMonitor(
            device_manager=self.device_mgr,
            config=self.config_mgr,
            target_rate=48000,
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

    @patch("core.output_monitor.sd")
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

    @patch("core.output_monitor.sd")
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

    @patch("core.output_monitor.sd")
    def test_resolve_device_falls_back_to_sd_default_when_dm_returns_none(self, mock_sd) -> None:
        """When device_manager.default_output_device_index() returns None, fall back to sd.default.device."""
        self.device_mgr.default_output_device_index.return_value = None
        mock_sd.default.device = (0, 3)
        self.assertEqual(self.monitor._resolve_device_index(None), 3)


class TestBackgroundAudioMonitoring(unittest.TestCase):
    """Test suite for BackgroundAudioController integration with local monitoring."""

    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmpdir.cleanup)
        wav_path = Path(self._tmpdir.name) / "test_track.wav"
        num_samples = 48000
        pcm = np.full((num_samples, 2), 32767, dtype=np.int16)
        with wave.open(str(wav_path), "wb") as wf:
            wf.setnchannels(2)
            wf.setsampwidth(2)
            wf.setframerate(48000)
            wf.writeframes(pcm.tobytes())

        mock_cfg_data: dict[str, Any] = {
            "audio": {
                "frame_ms": 10,
                "target_rate": 48000,
                "queue_capacity": 64,
                "resampler_converter": "sinc_fastest",
                "stream_dtype": "float32",
                "stream_latency": "low",
            },
            "routing_matrix": {
                "default_cell": {"enabled": False, "volume": 1.0, "ducking": True},
                "default_mic_self_cell": {"enabled": True, "volume": 1.0},
                "volume_min": 0.0,
                "volume_max": 2.0,
                "volume_step": 0.01,
            },
            "background_audio": {
                "monitor_enabled": False,
                "monitor_volume": 1.0,
                "monitor_device_index": None,
                "media_player": {"enabled": True, "volume": 1.0},
                "app_audio": {"enabled": False, "volume": 1.0},
                "ducking": {
                    "enabled": False,
                    "threshold_db": -35.0,
                    "attenuation_db": 12.0,
                    "attack_ms": 25.0,
                    "hold_ms": 400.0,
                    "release_ms": 500.0,
                },
            },
        }

        def _get_cfg(*keys: str) -> Any:
            curr: Any = mock_cfg_data
            for k in keys:
                if not isinstance(curr, dict) or k not in curr:
                    raise KeyError(k)
                curr = curr[k]
            return curr

        self.config_mgr = MagicMock()
        self.config_mgr.get.side_effect = _get_cfg
        self.controller = BackgroundAudioController(
            target_rate=48000,
            channels=2,
            config=self.config_mgr,
            start_producer=False,
        )
        self.controller.enqueue_file(wav_path, play_when_ready=True)
        deadline = time.monotonic() + 3.0
        while (not self.controller.file_source.is_playing or self.controller.file_source.active_audio is None) and time.monotonic() < deadline:
            time.sleep(0.01)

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
        """Verify rendering in producer pushes stereo media to monitor when routed and enabled."""
        mock_monitor = MagicMock()
        mock_monitor.is_enabled = True
        self.controller._monitor = mock_monitor
        self.controller.routing_matrix.set_monitor_enabled(True)
        self.controller.routing_matrix.set_cell("media_player", MONITOR_DEST_ID, enabled=True, volume=0.5)

        for _ in range(8):
            self.controller._render_into_ring()

        mock_monitor.push_frame.assert_called()
        pushed_frame = mock_monitor.push_frame.call_args[0][0]
        self.assertEqual(pushed_frame.shape, (480, 2))
        np.testing.assert_allclose(pushed_frame, 0.5, atol=1e-2)

    def test_monitor_consumes_pushed_frames_without_engine(self) -> None:
        """Verify media monitor output callback consumes pushed frames directly."""
        self.assertIsNotNone(self.controller._monitor)
        mock_stream = MagicMock()
        with patch("core.output_monitor.sd") as mock_sd:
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
            self.assertTrue(self.controller.monitor_enabled)

            # Clear any frames pushed during startup
            assert self.controller._monitor is not None
            if self.controller._monitor._queue:
                self.controller._monitor._queue.clear()

            # Route media_player to monitor at volume 1.0 and prime frames
            self.controller.routing_matrix.set_cell("media_player", MONITOR_DEST_ID, enabled=True, volume=1.0)
            self.controller.set_monitor_volume(1.0)
            for _ in range(8):
                self.controller._render_into_ring()

            outdata = np.zeros((480, 2), dtype=np.float32)
            self.controller._monitor._output_callback(outdata, 480, None, None)
            np.testing.assert_allclose(outdata, 1.0, rtol=1e-4, atol=1e-4)


if __name__ == "__main__":
    unittest.main()
