"""Unit tests for Auxiliary Audio Mixer within BackgroundAudioController."""

from __future__ import annotations

import tempfile
import time
import unittest
import wave
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import numpy as np

from core.auxiliary.controller import BackgroundAudioController


class TestAuxiliaryMixer(unittest.TestCase):
    """Test suite for the multi-source mixer in the background audio thread."""

    def setUp(self) -> None:
        self.mock_config_data = {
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
                "volume_min": 0.0,
                "volume_max": 2.0,
                "volume_step": 0.01,
                "target_buses": ["main"],
                "monitor_enabled": False,
                "monitor_volume": 0.8,
                "monitor_device_index": None,
                "media_player": {"enabled": True, "volume": 1.0},
                "app_audio": {"enabled": False, "volume": 1.0, "apps": {}},
                "ducking": {
                    "enabled": False,
                    "threshold_db": -30.0,
                    "attenuation_db": 12.0,
                    "attack_ms": 20.0,
                    "hold_ms": 10.0,
                    "release_ms": 150.0,
                },
            },
            "buses": {
                "main": {"name": "Main Bus"},
            },
        }

        self.mock_config = MagicMock()
        self.mock_config.get.side_effect = self._get_config

    def _get_config(self, *keys, default=None):
        curr: Any = self.mock_config_data
        for k in keys:
            if not isinstance(curr, dict) or k not in curr:
                return default
            curr = curr[k]
        return curr

    def test_mixer_summation_and_volume_ramping(self) -> None:
        """Verify mixer combines enabled sources with per-source volume and ramping."""
        ctrl = BackgroundAudioController(
            target_rate=48000,
            channels=2,
            config=self.mock_config,
            start_producer=False,
            frame_ms=10,
        )

        ctrl._file_source = MagicMock()
        ctrl._file_source.is_playing = True
        ctrl._file_source.is_paused = False
        ctrl._file_source.playlist = [MagicMock()]
        ctrl._file_source.is_enabled = True
        ctrl._file_source.volume = 1.0

        ctrl._app_source = MagicMock()
        ctrl._app_source.is_enabled = True
        ctrl._app_source.volume = 1.0

        # Both sources return steady test signals
        def mock_pull_file(buf):
            buf.fill(0.4)
            return True

        def mock_pull_app(buf):
            buf.fill(0.3)
            return True

        ctrl._file_source.pull_frame.side_effect = mock_pull_file
        ctrl._app_source.pull_frame.side_effect = mock_pull_app

        ctrl.set_media_player_enabled(True)
        ctrl.set_media_player_volume(1.0)
        ctrl.set_app_audio_enabled(True)
        ctrl.set_app_audio_volume(1.0)
        ctrl.set_volume(1.0)

        # Mix a frame
        frame = ctrl._mix_sources(480)
        # Expected: 0.4 + 0.3 = 0.7 across both channels
        np.testing.assert_allclose(frame, 0.7, atol=1e-4)

        # Volume scaling: app audio volume -> 0.5
        ctrl.set_app_audio_volume(0.5)
        ctrl._app_source.volume = 0.5
        # Ramped: after first frame ramp completes, next frame will be 0.4 + (0.3 * 0.5) = 0.55
        ctrl._mix_sources(480)  # ramp step
        frame_ramped = ctrl._mix_sources(480)
        np.testing.assert_allclose(frame_ramped, 0.55, atol=1e-4)

    def test_disabled_source_zero_cost(self) -> None:
        """Verify disabled source pull_frame is NOT invoked by the mixer."""
        ctrl = BackgroundAudioController(
            target_rate=48000,
            channels=2,
            config=self.mock_config,
            start_producer=False,
            frame_ms=10,
        )

        ctrl._file_source = MagicMock()
        ctrl._file_source.is_playing = True
        ctrl._file_source.is_paused = False
        ctrl._file_source.playlist = [MagicMock()]
        ctrl._file_source.is_enabled = True
        ctrl._file_source.volume = 1.0

        ctrl._app_source = MagicMock()
        ctrl._app_source.is_enabled = False

        ctrl._file_source.pull_frame.return_value = True

        ctrl.set_media_player_enabled(True)
        ctrl.set_app_audio_enabled(False)

        ctrl._mix_sources(480)

        ctrl._file_source.pull_frame.assert_called_once()
        ctrl._app_source.pull_frame.assert_not_called()

    def test_nan_and_inf_sanitization(self) -> None:
        """Verify non-finite float samples (NaN, Inf) are sanitized cleanly."""
        ctrl = BackgroundAudioController(
            target_rate=48000,
            channels=2,
            config=self.mock_config,
            start_producer=False,
            frame_ms=10,
        )

        ctrl._file_source = MagicMock()
        ctrl._file_source.is_playing = True
        ctrl._file_source.is_paused = False
        ctrl._file_source.playlist = [MagicMock()]
        ctrl._file_source.is_enabled = True
        ctrl._file_source.volume = 1.0

        ctrl._app_source = MagicMock()
        ctrl._app_source.is_enabled = False

        def corrupt_pull(buf):
            buf.fill(0.1)
            buf[10, 0] = np.nan
            buf[20, 1] = np.inf
            buf[30, 0] = -np.inf
            return True

        ctrl._file_source.pull_frame.side_effect = corrupt_pull
        ctrl.set_media_player_enabled(True)
        ctrl.set_app_audio_enabled(False)

        mixed = ctrl._mix_sources(480)

        # Assert no NaNs or Infs remain in mixed buffer
        self.assertFalse(np.isnan(mixed).any())
        self.assertFalse(np.isinf(mixed).any())
        self.assertEqual(mixed[10, 0], 0.0)

    def test_seek_triggers_epoch_increment_on_broadcast(self) -> None:
        """Verify seek() defers epoch increment to the mixer thread (C-08 single-writer)."""
        ctrl = BackgroundAudioController(
            target_rate=48000,
            channels=2,
            config=self.mock_config,
            start_producer=False,
            frame_ms=10,
        )
        try:
            broadcast = ctrl.broadcast_ring
            init_epoch = broadcast.epoch.generation
            with tempfile.TemporaryDirectory() as tmpdir:
                wav_path = Path(tmpdir) / "seek_test.wav"
                pcm = np.zeros((48000, 2), dtype=np.int16)
                with wave.open(str(wav_path), "wb") as wf:
                    wf.setnchannels(2)
                    wf.setsampwidth(2)
                    wf.setframerate(48000)
                    wf.writeframes(pcm.tobytes())

                ctrl.file_source.enqueue_file(wav_path, play_when_ready=True)
                deadline = time.monotonic() + 3.0
                while (not ctrl.file_source.is_playing or ctrl.file_source.active_audio is None) and time.monotonic() < deadline:
                    time.sleep(0.01)

                # UI-thread seek() must NOT mutate BroadcastRing epoch directly
                ctrl.seek(0.5)
                self.assertEqual(broadcast.epoch.generation, init_epoch)

                # Mixer-thread tick processes the pending seek and advances the epoch by 1
                ctrl._tick_once()
                self.assertEqual(broadcast.epoch.generation, init_epoch + 1)
        finally:
            ctrl.close()


if __name__ == "__main__":
    unittest.main()
