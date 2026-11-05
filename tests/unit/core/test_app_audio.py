"""Unit tests for Live App Audio (WASAPI Process Loopback) source and enumeration."""
from __future__ import annotations

import sys
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from core.app_audio import (
    AppAudioSource,
    enumerate_audio_processes,
    is_app_audio_supported,
    resolve_process_name_to_pid,
)


class TestAppAudio(unittest.TestCase):
    """Test suite for AppAudioSource, process resolution, and backlog policies."""

    def test_feature_detection_non_windows(self) -> None:
        """Verify feature detection rejects non-Windows platforms."""
        with patch("sys.platform", "linux"):
            supported, reason = is_app_audio_supported()
            self.assertFalse(supported)
            self.assertIn("Windows", reason)

    def test_feature_detection_old_windows_build(self) -> None:
        """Verify feature detection rejects Windows 10 builds older than 20438."""
        mock_winver = MagicMock()
        mock_winver.major = 10
        mock_winver.build = 19041  # 2004 base build < 20438
        with patch("sys.platform", "win32"), patch("sys.getwindowsversion", return_value=mock_winver):
            supported, reason = is_app_audio_supported()
            self.assertFalse(supported)
            self.assertIn("20438+", reason)

    def test_feature_detection_missing_proctap(self) -> None:
        """Verify feature detection handles missing proctap cleanly."""
        mock_winver = MagicMock()
        mock_winver.major = 10
        mock_winver.build = 22000
        with (
            patch("sys.platform", "win32"),
            patch("sys.getwindowsversion", return_value=mock_winver),
            patch.dict("sys.modules", {"proctap": None}),
        ):
            supported, reason = is_app_audio_supported()
            self.assertFalse(supported)

    def test_enumerate_audio_processes_deduplication(self) -> None:
        """Verify active audio sessions are deduplicated, filtered, and sorted."""
        with patch("sys.platform", "win32"):
            sess1 = MagicMock()
            sess1.ProcessId = 1001
            sess1.Process.name.return_value = "spotify.exe"

            sess2 = MagicMock()
            sess2.ProcessId = 1002  # duplicate process name, e.g. multi-process browser
            sess2.Process.name.return_value = "spotify.exe"

            sess3 = MagicMock()
            sess3.ProcessId = 2001
            sess3.Process.name.return_value = "discord.exe"

            sess_system = MagicMock()
            sess_system.ProcessId = 0  # System idle
            sess_system.Process = None

            mock_pycaw = MagicMock()
            mock_pycaw.AudioUtilities.GetAllSessions.return_value = [sess1, sess2, sess3, sess_system]

            with (
                patch.dict("sys.modules", {"pycaw.pycaw": mock_pycaw, "psutil": MagicMock()}),
                patch("os.getpid", return_value=9999),
            ):
                procs = enumerate_audio_processes()
                self.assertEqual(len(procs), 2)
                self.assertEqual(procs[0]["name"], "discord.exe")
                self.assertEqual(procs[1]["name"], "spotify.exe")

    def test_resolve_process_name_to_pid(self) -> None:
        """Verify resolving process name to PID via session list and psutil fallback."""
        with patch("core.app_audio.enumerate_audio_processes", return_value=[{"name": "chrome.exe", "pid": 4545}]):
            self.assertEqual(resolve_process_name_to_pid("chrome.exe"), 4545)
            self.assertEqual(resolve_process_name_to_pid("CHROME.EXE"), 4545)
            self.assertIsNone(resolve_process_name_to_pid(""))

        with (
            patch("core.app_audio.enumerate_audio_processes", return_value=[]),
            patch("sys.platform", "win32"),
        ):
            mock_proc = MagicMock()
            mock_proc.info = {"name": "foobar2000.exe", "pid": 7890}
            mock_psutil = MagicMock()
            mock_psutil.process_iter.return_value = [mock_proc]

            with patch.dict("sys.modules", {"psutil": mock_psutil}):
                pid = resolve_process_name_to_pid("foobar2000.exe")
                self.assertEqual(pid, 7890)

    def test_app_audio_source_initial_state(self) -> None:
        """Verify initial default properties and SPSC setup."""
        src = AppAudioSource(target_rate=48000, channels=2, frame_samples=480)
        self.assertEqual(src.name, "app_audio")
        self.assertFalse(src.is_enabled)
        self.assertEqual(src.volume, 1.0)
        self.assertEqual(src.process_name, "")
        self.assertIsNone(src.active_pid)

    def test_app_audio_source_process_gone(self) -> None:
        """Verify source enters 'app_closed' state cleanly when process is not running."""
        with patch("core.app_audio.is_app_audio_supported", return_value=(True, "Supported")):
            src = AppAudioSource(target_rate=48000, channels=2, frame_samples=480)
            with patch("core.app_audio.resolve_process_name_to_pid", return_value=None):
                src.set_process_name("nonexistent_player.exe")
                src.set_enabled(True)
                self.assertEqual(src.status, "app_closed")
                self.assertIn("not running", src.status_message)
                self.assertIsNone(src.active_pid)

    def test_app_audio_source_capture_lifecycle(self) -> None:
        """Verify start, data receipt, and stop lifecycle."""
        with patch("core.app_audio.is_app_audio_supported", return_value=(True, "Supported")):
            src = AppAudioSource(target_rate=48000, channels=2, frame_samples=480)

            mock_capture_inst = MagicMock()
            mock_capture_cls = MagicMock(return_value=mock_capture_inst)

            with (
                patch("core.app_audio.resolve_process_name_to_pid", return_value=1234),
                patch.dict("sys.modules", {"proctap": MagicMock(ProcessAudioCapture=mock_capture_cls)}),
            ):
                src.set_process_name("game.exe")
                src.set_enabled(True)

                self.assertTrue(src.is_enabled)
                self.assertEqual(src.status, "capturing")
                self.assertEqual(src.active_pid, 1234)
                mock_capture_inst.start.assert_called_once()

                # Simulate incoming audio chunk from proctap (960 stereo float32 samples = 20ms)
                test_audio = np.ones((960, 2), dtype=np.float32) * 0.5
                src._on_capture_data(test_audio.tobytes(), 960)

                # Read 480 frames from source
                out = np.zeros((480, 2), dtype=np.float32)
                has_audio = src.pull_frame(out)
                self.assertTrue(has_audio)
                np.testing.assert_allclose(out, 0.5, atol=1e-5)

                # Stop capture
                src.set_enabled(False)
                self.assertFalse(src.is_enabled)
                self.assertEqual(src.status, "idle")

    def test_app_audio_underrun_returns_silence(self) -> None:
        """Verify underrun fills buffer with zeros and increments telemetry."""
        with patch("core.app_audio.is_app_audio_supported", return_value=(True, "Supported")):
            src = AppAudioSource(target_rate=48000, channels=2, frame_samples=480)
            src._enabled = True

            out = np.ones((480, 2), dtype=np.float32) * 99.0
            has_audio = src.pull_frame(out)
            self.assertFalse(has_audio)
            np.testing.assert_allclose(out, 0.0)
            self.assertGreater(src.underruns, 0)

    def test_app_audio_overflow_backlog_drop_to_half(self) -> None:
        """Verify backlog drops oldest packets down to half capacity when overrun occurs."""
        with patch("core.app_audio.is_app_audio_supported", return_value=(True, "Supported")):
            src = AppAudioSource(target_rate=48000, channels=2, frame_samples=480)
            src._enabled = True

            # Push 12 chunks (exceeds _MAX_QUEUE_BACKLOG = 8)
            chunk = np.ones((480, 2), dtype=np.float32).tobytes()
            for _ in range(12):
                src._on_capture_data(chunk, 480)

            out = np.zeros((480, 2), dtype=np.float32)
            src.pull_frame(out)

            self.assertGreater(src.overflow_drops, 0)
            self.assertGreaterEqual(src.overflow_drops, 4)


if __name__ == "__main__":
    unittest.main()
