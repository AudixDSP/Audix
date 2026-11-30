"""Unit tests for Auxiliary Audio publisher within BackgroundAudioController."""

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
from core.routing import MONITOR_DEST_ID, SourceDescriptor, SourceKind


class TestAuxiliaryMixer(unittest.TestCase):
    """Test suite for per-source publishing and routing in BackgroundAudioController."""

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
            "routing_matrix": {
                "default_cell": {"enabled": False, "volume": 1.0, "ducking": True},
                "default_mic_self_cell": {"enabled": True, "volume": 1.0},
                "volume_min": 0.0,
                "volume_max": 2.0,
                "volume_step": 0.01,
            },
            "background_audio": {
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

    def test_source_publishing_trim_and_routing_matrix_mix(self) -> None:
        """Verify controller publishes media_player and app channels with Source Trim into AudioRoutingMatrix."""
        ctrl = BackgroundAudioController(
            target_rate=48000,
            channels=2,
            config=self.mock_config,
            start_producer=False,
            frame_ms=10,
        )
        try:
            ctrl._file_source = MagicMock()
            ctrl._file_source.is_playing = True
            ctrl._file_source.is_paused = False
            ctrl._file_source.playlist = [MagicMock()]
            ctrl._file_source.is_enabled = True
            ctrl._file_source.volume = 1.0
            ctrl._file_source.check_epoch_request.return_value = None

            ctrl._app_source = MagicMock()
            ctrl._app_source.is_enabled = True
            ctrl._app_source.volume = 1.0

            def mock_pull_file(buf):
                buf.fill(0.4)
                return True

            def mock_pull_channels(publish_fn, scratch):
                scratch.fill(0.3)
                publish_fn("app:spotify", scratch)
                return True

            ctrl._file_source.pull_frame.side_effect = mock_pull_file
            ctrl._app_source.pull_channel_frames.side_effect = mock_pull_channels

            rm = ctrl.routing_matrix
            rm.register_source(SourceDescriptor("app:spotify", SourceKind.APPLICATION, "Spotify", active=True))
            rm.set_cell("media_player", "main", enabled=True, volume=1.0, ducking=False)
            rm.set_cell("app:spotify", "main", enabled=True, volume=1.0, ducking=False)

            # Prime 8 frames so Catmull-Rom readers reach nominal lag
            for _ in range(8):
                self.assertTrue(ctrl._render_into_ring())

            out = np.zeros((480, 2), dtype=np.float32)
            # Frame 1 ramps smoothly from 0.0 -> target; Frame 2 reaches steady-state
            ctrl.mix_into(out, mono=False, bus_id="main")
            out.fill(0.0)
            ctrl.mix_into(out, mono=False, bus_id="main")
            # Expected: 0.4 + 0.3 = 0.7 across both channels
            np.testing.assert_allclose(out, 0.7, atol=1e-3)

            # Adjust app_audio Source Trim to 0.5 -> 0.4 + 0.3 * 0.5 = 0.55
            ctrl._app_source.volume = 0.5
            for _ in range(10):
                ctrl._render_into_ring()
                out.fill(0.0)
                ctrl.mix_into(out, mono=False, bus_id="main")
            np.testing.assert_allclose(out, 0.55, atol=1e-3)
        finally:
            ctrl.close()

    def test_disabled_source_zero_cost(self) -> None:
        """Verify disabled app source pull_channel_frames is NOT invoked by the publisher."""
        ctrl = BackgroundAudioController(
            target_rate=48000,
            channels=2,
            config=self.mock_config,
            start_producer=False,
            frame_ms=10,
        )
        try:
            ctrl._file_source = MagicMock()
            ctrl._file_source.is_playing = True
            ctrl._file_source.is_paused = False
            ctrl._file_source.playlist = [MagicMock()]
            ctrl._file_source.is_enabled = True
            ctrl._file_source.volume = 1.0
            ctrl._file_source.check_epoch_request.return_value = None
            ctrl._file_source.pull_frame.return_value = True

            ctrl._app_source = MagicMock()
            ctrl._app_source.is_enabled = False

            ctrl._render_into_ring()

            ctrl._file_source.pull_frame.assert_called_once()
            ctrl._app_source.pull_channel_frames.assert_not_called()
        finally:
            ctrl.close()

    def test_nan_and_inf_sanitization(self) -> None:
        """Verify non-finite float samples (NaN, Inf) are sanitized cleanly before publishing."""
        ctrl = BackgroundAudioController(
            target_rate=48000,
            channels=2,
            config=self.mock_config,
            start_producer=False,
            frame_ms=10,
        )
        try:
            ctrl._file_source = MagicMock()
            ctrl._file_source.is_playing = True
            ctrl._file_source.is_paused = False
            ctrl._file_source.playlist = [MagicMock()]
            ctrl._file_source.is_enabled = True
            ctrl._file_source.volume = 1.0
            ctrl._file_source.check_epoch_request.return_value = None

            ctrl._app_source = MagicMock()
            ctrl._app_source.is_enabled = False

            def corrupt_pull(buf):
                buf.fill(0.1)
                buf[10, 0] = np.nan
                buf[20, 1] = np.inf
                buf[30, 0] = -np.inf
                return True

            ctrl._file_source.pull_frame.side_effect = corrupt_pull
            ctrl.routing_matrix.set_cell("media_player", "main", enabled=True, volume=1.0, ducking=False)

            for _ in range(8):
                ctrl._render_into_ring()

            out = np.zeros((480, 2), dtype=np.float32)
            ctrl.mix_into(out, mono=False, bus_id="main")
            self.assertFalse(np.isnan(out).any())
            self.assertFalse(np.isinf(out).any())
        finally:
            ctrl.close()

    def test_seek_triggers_epoch_increment_on_routing_matrix(self) -> None:
        """Verify seek() defers epoch increment to the mixer thread (single-writer)."""
        ctrl = BackgroundAudioController(
            target_rate=48000,
            channels=2,
            config=self.mock_config,
            start_producer=False,
            frame_ms=10,
        )
        try:
            media_ring = ctrl.routing_matrix._ring_entries["media_player"].ring
            init_epoch = media_ring.epoch.generation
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
                self.assertEqual(media_ring.epoch.generation, init_epoch)

                # Mixer-thread tick processes the pending seek and advances the epoch by 1
                ctrl._tick_once()
                self.assertEqual(media_ring.epoch.generation, init_epoch + 1)
        finally:
            ctrl.close()

    def test_monitor_enabled_gates_routing_matrix_and_syncs_apps(self) -> None:
        """Verify BackgroundAudioController.set_monitor_enabled updates routing_matrix and syncs app capture."""
        ctrl = BackgroundAudioController(
            target_rate=48000,
            channels=2,
            config=self.mock_config,
            start_producer=False,
            frame_ms=10,
        )
        try:
            ctrl._app_source.sync_desired_states = MagicMock()
            ctrl.routing_matrix.register_source(
                SourceDescriptor("app:spotify", SourceKind.APPLICATION, "Spotify", active=True)
            )
            ctrl.routing_matrix.set_cell("app:spotify", MONITOR_DEST_ID, enabled=True, volume=1.0)
            self.assertFalse(ctrl.routing_matrix.monitor_enabled)
            self.assertFalse(ctrl.routing_matrix.is_source_routed_anywhere("app:spotify"))

            ctrl._app_source.sync_desired_states.reset_mock()
            ctrl.set_monitor_enabled(True)
            self.assertTrue(ctrl.routing_matrix.monitor_enabled)
            self.assertTrue(ctrl.routing_matrix.is_source_routed_anywhere("app:spotify"))
            ctrl._app_source.sync_desired_states.assert_called()

            ctrl._app_source.sync_desired_states.reset_mock()
            ctrl.set_monitor_enabled(False)
            self.assertFalse(ctrl.routing_matrix.monitor_enabled)
            self.assertFalse(ctrl.routing_matrix.is_source_routed_anywhere("app:spotify"))
            ctrl._app_source.sync_desired_states.assert_called()
        finally:
            ctrl.close()

    def test_bus_deleted_unregisters_mic_and_bus(self) -> None:
        """Verify bus.deleted config event cleans up both mic:<bus_id> and <bus_id>."""
        ctrl = BackgroundAudioController(
            target_rate=48000,
            channels=2,
            config=self.mock_config,
            start_producer=False,
            frame_ms=10,
        )
        try:
            ctrl.register_bus("bus_2")
            ctrl.routing_matrix.register_source(
                SourceDescriptor("mic:bus_2", SourceKind.MICROPHONE, "Bus 2 Mic", bus_id="bus_2")
            )
            self.assertIn("bus_2", ctrl.routing_matrix.list_buses())
            self.assertIsNotNone(ctrl.routing_matrix.get_source("mic:bus_2"))

            ctrl._apply_config_change("bus.deleted", "bus_2")
            self.assertNotIn("bus_2", ctrl.routing_matrix.list_buses())
            self.assertIsNone(ctrl.routing_matrix.get_source("mic:bus_2"))
        finally:
            ctrl.close()


if __name__ == "__main__":
    unittest.main()
