"""Unit tests for Multi-Application App Audio (WASAPI Process Loopback) source and enumeration."""
from __future__ import annotations

import sys
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from core.app_audio import (
    AppAudioSource,
    AppCaptureChannel,
    AudioProcessInfo,
    app_id_from_process_name,
    enumerate_audio_processes,
    find_root_process,
    is_app_audio_supported,
)


class TestAppAudio(unittest.TestCase):
    """Test suite for multi-application capture, process tree resolution, and channel mixing."""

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

    def test_app_id_from_process_name(self) -> None:
        """Verify deterministic dot-free identifier generation."""
        self.assertEqual(app_id_from_process_name("Spotify.exe"), "spotify_exe")
        self.assertEqual(app_id_from_process_name("Google.Chrome.exe"), "google_chrome_exe")
        self.assertNotIn(".", app_id_from_process_name("Discord.exe"))

    def test_find_root_process_tree(self) -> None:
        """Verify resolving child process to topmost root process sharing executable name."""
        with patch("sys.platform", "win32"):
            # Setup hierarchy: explorer(50) -> chrome_root(100) -> chrome_gpu(200) -> chrome_audio(300)
            mock_proc_audio = MagicMock()
            mock_proc_audio.pid = 300
            mock_proc_audio.name.return_value = "chrome.exe"

            mock_proc_gpu = MagicMock()
            mock_proc_gpu.pid = 200
            mock_proc_gpu.name.return_value = "chrome.exe"

            mock_proc_root = MagicMock()
            mock_proc_root.pid = 100
            mock_proc_root.name.return_value = "chrome.exe"

            mock_proc_explorer = MagicMock()
            mock_proc_explorer.pid = 50
            mock_proc_explorer.name.return_value = "explorer.exe"
            mock_proc_explorer.parent.return_value = None

            mock_proc_audio.parent.return_value = mock_proc_gpu
            mock_proc_gpu.parent.return_value = mock_proc_root
            mock_proc_root.parent.return_value = mock_proc_explorer

            def fake_process(pid: int):
                if pid == 300:
                    return mock_proc_audio
                elif pid == 200:
                    return mock_proc_gpu
                elif pid == 100:
                    return mock_proc_root
                elif pid == 50:
                    return mock_proc_explorer
                raise ValueError(f"Unknown PID {pid}")

            with patch("psutil.Process", side_effect=fake_process):
                root_pid = find_root_process(300, "chrome.exe")
                self.assertEqual(root_pid, 100)

    def test_enumerate_audio_processes_records(self) -> None:
        """Verify enumeration returns rich AudioProcessInfo records with root PID and friendly name."""
        with patch("sys.platform", "win32"):
            sess1 = MagicMock()
            sess1.ProcessId = 1002
            sess1.Process.name.return_value = "spotify.exe"
            sess1.Process.exe.return_value = r"C:\Users\User\AppData\Local\Spotify\spotify.exe"
            sess1.DisplayName = "Spotify Premium"

            sess2 = MagicMock()
            sess2.ProcessId = 1001
            sess2.Process.name.return_value = "spotify.exe"
            sess2.Process.exe.return_value = r"C:\Users\User\AppData\Local\Spotify\spotify.exe"
            sess2.DisplayName = "Spotify Premium"

            sess3 = MagicMock()
            sess3.ProcessId = 2001
            sess3.Process.name.return_value = "discord.exe"
            sess3.Process.exe.return_value = r"C:\Users\User\AppData\Local\Discord\discord.exe"
            sess3.DisplayName = ""

            sess_system = MagicMock()
            sess_system.ProcessId = 0
            sess_system.Process = None

            mock_pycaw = MagicMock()
            mock_pycaw.AudioUtilities.GetAllSessions.return_value = [sess1, sess2, sess3, sess_system]

            with (
                patch.dict("sys.modules", {"pycaw.pycaw": mock_pycaw, "psutil": MagicMock()}),
                patch("os.getpid", return_value=9999),
                patch("core.app_audio.find_root_process", side_effect=lambda pid, name: pid),
            ):
                procs = enumerate_audio_processes()
                self.assertEqual(len(procs), 2)
                # Check properties and dict-like compatibility
                self.assertEqual(procs[0].process_name, "discord.exe")
                self.assertEqual(procs[0]["name"], "discord.exe")
                self.assertEqual(procs[0].display_name, "Discord")
                self.assertEqual(procs[1].process_name, "spotify.exe")
                self.assertEqual(procs[1].display_name, "Spotify Premium")

    def test_app_capture_channel_lifecycle_and_mixing(self) -> None:
        """Verify AppCaptureChannel start, data ingestion, gain ramping, and stop."""
        ch = AppCaptureChannel(
            process_name="game.exe",
            root_pid=5555,
            enabled=True,
            volume=0.8,
            frame_samples=480,
            channels=2,
        )
        self.assertEqual(ch.process_name, "game.exe")
        self.assertEqual(ch.app_id, "game_exe")
        self.assertEqual(ch.volume, 0.8)

        mock_capture = MagicMock()
        mock_backend = MagicMock()
        mock_native = MagicMock()
        mock_native.is_process_specific.return_value = True
        mock_backend._native = mock_native
        mock_capture._backend = mock_backend

        with patch.dict("sys.modules", {"proctap": MagicMock(ProcessAudioCapture=MagicMock(return_value=mock_capture))}):
            started = ch.start_capture()
            self.assertTrue(started)
            self.assertEqual(ch.status, "capturing")
            mock_capture.start.assert_called_once()

            # Ingest 960 stereo samples of 0.5 amplitude
            test_audio = np.ones((960, 2), dtype=np.float32) * 0.5
            ch._on_capture_data(test_audio.tobytes(), 960)

            # Pull and mix into an output accumulator
            mix_out = np.zeros((480, 2), dtype=np.float32)
            has_audio = ch.pull_and_mix(mix_out)
            self.assertTrue(has_audio)
            # Ramped to 0.8: 0.5 * 0.8 = 0.4
            np.testing.assert_allclose(mix_out, 0.4, atol=1e-4)

            ch.stop_capture()
            self.assertFalse(ch.is_capturing)

    def test_app_capture_channel_refuses_system_loopback(self) -> None:
        """Verify channel terminates and enters error state if proctap falls back to system loopback."""
        ch = AppCaptureChannel(process_name="browser.exe", root_pid=8888, enabled=True)
        mock_capture = MagicMock()
        mock_backend = MagicMock()
        mock_native = MagicMock()
        # Fallback detected
        mock_native.is_process_specific.return_value = False
        mock_backend._native = mock_native
        mock_capture._backend = mock_backend

        with patch.dict("sys.modules", {"proctap": MagicMock(ProcessAudioCapture=MagicMock(return_value=mock_capture))}):
            started = ch.start_capture()
            self.assertFalse(started)
            self.assertEqual(ch.status, "error")
            self.assertIn("unavailable", ch.status_message)

    def test_multi_app_source_underrun_isolation(self) -> None:
        """Verify one channel's underrun does not corrupt or zero out another channel's audio."""
        src = AppAudioSource(target_rate=48000, channels=2, frame_samples=480)
        src._enabled = True

        ch1 = AppCaptureChannel("app1.exe", root_pid=1001, enabled=True, volume=1.0)
        ch2 = AppCaptureChannel("app2.exe", root_pid=1002, enabled=True, volume=1.0)
        ch1._status = "capturing"
        ch1._capture = MagicMock()
        ch2._status = "capturing"
        ch2._capture = MagicMock()

        # Channel 1 receives audio, Channel 2 receives nothing (underrun)
        test_audio = np.ones((480, 2), dtype=np.float32) * 0.3
        ch1._on_capture_data(test_audio.tobytes(), 480)

        src._channels = {"app1_exe": ch1, "app2_exe": ch2}

        out = np.zeros((480, 2), dtype=np.float32)
        mixed = src.pull_frame(out)
        self.assertTrue(mixed)
        # Output must contain Channel 1's audio (0.3) unperturbed by Channel 2's underrun
        np.testing.assert_allclose(out, 0.3, atol=1e-4)
        self.assertGreater(ch2.underruns, 0)
        self.assertEqual(ch1.underruns, 0)
        src.close()

    def test_app_audio_source_reconcile_and_state(self) -> None:
        """Verify reconcile manages channel states and armed channels."""
        src = AppAudioSource(target_rate=48000, channels=2, frame_samples=480)
        src.set_enabled(True)

        # Pre-configure an app (e.g. from config.json)
        src.configure_app("spotify_exe", "spotify.exe", enabled=True, volume=0.9)
        self.assertEqual(src._channels["spotify_exe"].status, "not_running")

        # Simulate running apps enumeration
        running = [
            AudioProcessInfo(
                process_name="spotify.exe",
                display_name="Spotify",
                root_pid=4000,
                exe_path=r"C:\Spotify\spotify.exe",
            ),
            AudioProcessInfo(
                process_name="discord.exe",
                display_name="Discord",
                root_pid=5000,
                exe_path=r"C:\Discord\discord.exe",
            ),
        ]

        with patch.object(AppCaptureChannel, "start_capture", return_value=True):
            src._handle_reconcile(running)

            # Spotify was enabled -> started capturing
            spotify_ch = src._channels["spotify_exe"]
            self.assertEqual(spotify_ch.root_pid, 4000)
            self.assertTrue(spotify_ch.enabled)

            # Discord was discovered -> added with enabled=False
            self.assertIn("discord_exe", src._channels)
            discord_ch = src._channels["discord_exe"]
            self.assertFalse(discord_ch.enabled)
            self.assertEqual(discord_ch.root_pid, 5000)

            # Process terminates in next reconciliation
            src._handle_reconcile([running[1]])  # only Discord running
            self.assertEqual(spotify_ch.status, "not_running")
            self.assertIsNone(spotify_ch.root_pid)
            # Stays armed (enabled=True)
            self.assertTrue(spotify_ch.enabled)

        src.close()


if __name__ == "__main__":
    unittest.main()
