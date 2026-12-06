"""Unit tests for Multi-Application App Audio (WASAPI Process Loopback) source and enumeration."""

from __future__ import annotations

import time
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
import psutil  # noqa: F401

from core.auxiliary.app_source import (
    AppAudioSource,
    AppCaptureChannel,
    _safe_close_proctap_capture,
)
from core.auxiliary.process_discovery import (
    AudioProcessInfo,
    enumerate_audio_processes,
    find_root_process,
    is_app_audio_supported,
)
from utils.config import app_id_from_process_name


class TestAppAudio(unittest.TestCase):
    """Test suite for multi-application capture, process tree resolution, and channel mixing."""

    def test_feature_detection_non_windows(self) -> None:
        """Verify feature detection rejects non-Windows platforms."""
        with patch("sys.platform", "linux"):
            supported, reason = is_app_audio_supported()
            self.assertFalse(supported)
            self.assertIn("Windows", reason)

    def test_feature_detection_old_windows_build(self) -> None:
        """Verify feature detection rejects Windows 10 builds older than 20348."""
        mock_winver = MagicMock()
        mock_winver.major = 10
        mock_winver.build = 19041  # 2004 base build < 20348
        with patch("sys.platform", "win32"), patch("sys.getwindowsversion", create=True, return_value=mock_winver):
            supported, reason = is_app_audio_supported()
            self.assertFalse(supported)
            self.assertIn("20348+", reason)

    def test_feature_detection_missing_proctap(self) -> None:
        """Verify feature detection handles missing proctap cleanly."""
        mock_winver = MagicMock()
        mock_winver.major = 10
        mock_winver.build = 22000
        with (
            patch("sys.platform", "win32"),
            patch("sys.getwindowsversion", create=True, return_value=mock_winver),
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

            proc_map = {
                300: mock_proc_audio,
                200: mock_proc_gpu,
                100: mock_proc_root,
                50: mock_proc_explorer,
            }

            def fake_process(pid: int):
                if pid in proc_map:
                    return proc_map[pid]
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
                patch("core.auxiliary.process_discovery.find_root_process", side_effect=lambda pid, name: pid),
            ):
                procs = enumerate_audio_processes()
                self.assertEqual(len(procs), 2)
                # Check properties
                self.assertEqual(procs[0].process_name, "discord.exe")
                self.assertEqual(procs[0].display_name, "Discord")
                self.assertEqual(procs[1].process_name, "spotify.exe")
                self.assertEqual(procs[1].display_name, "Spotify Premium")

    def test_enumerate_audio_processes_handles_missing_endpoint_comerror(self) -> None:
        """Gracefully return [] when no default audio endpoint exists (COMError)."""
        from comtypes import COMError

        mock_pycaw = MagicMock()
        mock_pycaw.AudioUtilities.GetAllSessions.side_effect = COMError(
            -2147023728, "Element not found.", (None, None, None, 0, None)
        )
        with (
            patch("sys.platform", "win32"),
            patch.dict("sys.modules", {"pycaw.pycaw": mock_pycaw, "psutil": MagicMock()}),
            patch("core.system_watch.platform.com.init_mta_com"),
        ):
            self.assertEqual(enumerate_audio_processes(), [])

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
            ch._desired_capturing = True
            ch._desired_pid = 5555
            started = ch._do_start_capture(5555)
            self.assertTrue(started)
            self.assertEqual(ch.status, "capturing")
            mock_capture.start.assert_called_once()

            # Ingest 960 stereo samples of 0.5 amplitude
            test_audio = np.ones((960, 2), dtype=np.float32) * 0.5
            ch._on_capture_data(test_audio.tobytes(), 960)

            # Pull one canonical frame via read_into
            out = np.zeros((480, 2), dtype=np.float32)
            n = ch.read_into(out, 480)
            self.assertEqual(n, 480)
            # Ramped to 0.8: 0.5 * 0.8 = 0.4
            np.testing.assert_allclose(out, 0.4, atol=1e-4)

            ch._desired_capturing = False
            ch._do_stop_capture()
            self.assertFalse(ch.is_capturing)
        ch.close()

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
            ch._desired_capturing = True
            ch._desired_pid = 8888
            started = ch._do_start_capture(8888)
            self.assertFalse(started)
            self.assertEqual(ch.status, "error")
            self.assertIn("unavailable", ch.status_message)
        ch.close()

    def test_multi_app_source_underrun_isolation(self) -> None:
        """Verify one channel's underrun does not corrupt or zero out another channel's audio."""
        src = AppAudioSource(channels=2, frame_samples=480)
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

        published: dict[str, np.ndarray] = {}

        def _publish(source_id: str, frame: np.ndarray) -> None:
            published[source_id] = frame.copy()

        scratch = np.zeros((480, 2), dtype=np.float32)
        pulled = src.pull_channel_frames(_publish, scratch)
        self.assertTrue(pulled)
        self.assertIn("app:app1_exe", published)
        self.assertNotIn("app:app2_exe", published)
        # Channel 1's audio (0.3) is unperturbed by Channel 2's underrun
        np.testing.assert_allclose(published["app:app1_exe"], 0.3, atol=1e-4)
        self.assertGreater(ch2.underruns, 0)
        self.assertEqual(ch1.underruns, 0)
        src.close()

    def test_app_audio_source_reconcile_and_state(self) -> None:
        """Verify reconcile manages channel states and armed channels."""
        src = AppAudioSource(channels=2, frame_samples=480)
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

        with patch.object(AppCaptureChannel, "_do_start_capture", return_value=True):
            src.reconcile(running)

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
            src.reconcile([running[1]])  # only Discord running
            self.assertEqual(spotify_ch.status, "not_running")
            self.assertIsNone(spotify_ch.root_pid)
            # Stays armed (enabled=True)
            self.assertTrue(spotify_ch.enabled)

        src.close()

    def test_safe_close_proctap_capture_single_close(self) -> None:
        """Verify _safe_close_proctap_capture closes capture once cleanly."""
        fake_cap = MagicMock()
        _safe_close_proctap_capture(fake_cap)
        fake_cap.close.assert_called_once()

    def test_rapid_toggles_coalesce_to_last_desired_state(self) -> None:
        """Verify rapid on/off toggles end in the last desired state without overlapping start/stop."""
        ch = AppCaptureChannel("rapid.exe", root_pid=8888, enabled=True)
        active_starts = 0
        active_stops = 0
        overlap_detected = False

        def fake_start(pid: int) -> bool:
            nonlocal active_starts, overlap_detected
            active_starts += 1
            if active_starts > 1 or active_stops > 0:
                overlap_detected = True
            time.sleep(0.001)
            ch._capture = MagicMock()
            ch._capture_pid = pid
            ch._status = "capturing"
            active_starts -= 1
            return True

        def fake_stop() -> None:
            nonlocal active_stops, overlap_detected
            active_stops += 1
            if active_stops > 1 or active_starts > 0:
                overlap_detected = True
            time.sleep(0.001)
            ch._capture = None
            ch._capture_pid = None
            ch._status = "idle"
            active_stops -= 1

        with patch.object(ch, "_do_start_capture", side_effect=fake_start), patch.object(ch, "_do_stop_capture", side_effect=fake_stop):
            for i in range(50):
                ch.request_state(capturing=(i % 2 == 1), root_pid=8888)
            # End with capturing=True
            ch.request_state(capturing=True, root_pid=8888)

            # Wait for worker thread to process coalesced state
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline:
                if ch.is_capturing and not overlap_detected:
                    break
                time.sleep(0.01)

            self.assertFalse(overlap_detected)
            self.assertTrue(ch.is_capturing)

        ch.close()

    def test_generation_based_reset_isolation(self) -> None:
        """Verify reset() increments generation without touching ring buffer/accumulator from caller thread."""
        ch = AppCaptureChannel("gen.exe", root_pid=1234, enabled=True)
        ch._capture = MagicMock()
        initial_gen = ch._generation

        # Push some mock data to accumulator & queue
        ch._accumulator.push(np.ones((100, 2), dtype=np.float32))

        # Reset buffers from lifecycle thread
        ch.reset()
        self.assertEqual(ch._generation, initial_gen + 1)
        # Buffer still holds data from perspective of caller (not wiped on caller thread)
        self.assertGreater(ch._accumulator.length, 0)

        # Consumer read on mixer thread must detect the generation change and safely reset
        out_buf = np.zeros((480, 2), dtype=np.float32)
        n = ch.read_into(out_buf, 480)
        self.assertEqual(n, 0)

        self.assertEqual(ch._consumer_generation, ch._generation)
        self.assertEqual(ch._accumulator.length, 0)
        ch.close()

    def test_oversized_capture_callback_is_chunked_without_truncation(self) -> None:
        """Verify callbacks larger than _chunk_frames (960) are chunked across slots without losing tail samples."""
        ch = AppCaptureChannel("burst.exe", root_pid=4321, enabled=True, volume=1.0, frame_samples=480, channels=2)
        ch._capture = MagicMock()
        ch._status = "capturing"

        # 1920 frames = 4 canonical frames (exceeds single 960-frame slot)
        ramp = np.repeat(np.arange(1920, dtype=np.float32)[:, np.newaxis] / 1920.0, 2, axis=1)
        ch._on_capture_data(ramp.tobytes(), 1920)

        out = np.zeros((480, 2), dtype=np.float32)
        collected = []
        for _ in range(4):
            n = ch.read_into(out, 480)
            self.assertEqual(n, 480)
            collected.append(out.copy())

        np.testing.assert_allclose(np.vstack(collected), ramp, atol=1e-6)
        ch.close()

    def test_multi_dot_executable_reconciles_when_prearmed_by_app_id(self) -> None:
        """Verify pre-arming via app_id still attaches when the true executable name has multiple dots."""
        src = AppAudioSource(channels=2, frame_samples=480)
        src.set_enabled(True)
        src.set_app_enabled("google_chrome_exe", True)
        src.set_app_volume("google_chrome_exe", 0.6)

        running = [
            AudioProcessInfo(
                process_name="google.chrome.exe",
                display_name="Google Chrome",
                root_pid=7777,
                exe_path=r"C:\Program Files\Google\Chrome\Application\google.chrome.exe",
            )
        ]
        with patch.object(AppCaptureChannel, "_do_start_capture", return_value=True):
            src.reconcile(running)

        ch = src._channels["google_chrome_exe"]
        self.assertEqual(ch.process_name, "google.chrome.exe")
        self.assertEqual(ch.display_name, "Google Chrome")
        self.assertEqual(ch.root_pid, 7777)
        self.assertTrue(ch.enabled)
        self.assertAlmostEqual(ch.volume, 0.6)
        src.close()

    def test_on_capture_data_does_not_stamp_new_generation_on_concurrent_bump(self) -> None:
        """Verify stale capture callback cannot tag slots with a concurrently bumped _generation."""
        ch = AppCaptureChannel("race.exe", root_pid=1234, enabled=True, frame_samples=480, channels=2)
        ch._capture = MagicMock()
        ch._status = "capturing"
        ch._generation = 1
        ch._active_capture_generation = 1

        orig_commit = ch._queue.commit_write

        def bump_before_commit(valid_rows: int) -> bool:
            ch._generation = 2
            return orig_commit(valid_rows)

        payload = np.ones((480, 2), dtype=np.float32) * 0.5
        with patch.object(ch._queue, "commit_write", side_effect=bump_before_commit):
            ch._on_capture_data(payload.tobytes(), 480)

        out = np.ones((480, 2), dtype=np.float32)
        n = ch.read_into(out, 480)
        self.assertEqual(n, 0)
        np.testing.assert_allclose(out, 0.0)
        ch.close()


if __name__ == "__main__":
    unittest.main()
