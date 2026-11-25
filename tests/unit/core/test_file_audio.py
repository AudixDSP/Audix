"""Unit tests for FileAudioSource background playback engine."""

from __future__ import annotations

import unittest
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np

from core.file_audio import FileAudioSource, PlaylistItem, RepeatMode


class TestFileAudioSource(unittest.TestCase):
    """Test suite for FileAudioSource playlist, seek, and playback logic."""

    def setUp(self) -> None:
        self.mock_epoch_cb = MagicMock()
        self.source = FileAudioSource(
            target_rate=48000,
            channels=2,
            frame_samples=480,
            on_epoch_advance=self.mock_epoch_cb,
        )

    def tearDown(self) -> None:
        self.source.close()

    def test_initial_state(self) -> None:
        self.assertEqual(self.source.name, "media_player")
        self.assertTrue(self.source.is_enabled)
        self.assertEqual(self.source.volume, 1.0)
        self.assertEqual(len(self.source.playlist), 0)
        self.assertEqual(self.source.current_index, -1)
        self.assertFalse(self.source.is_playing)

    def test_playlist_reordering_and_removal(self) -> None:
        from unittest.mock import patch

        p1 = Path("test1.wav")
        p2 = Path("test2.wav")
        p3 = Path("test3.wav")

        with patch.object(Path, "exists", return_value=True), patch("core.file_audio.probe_audio_duration", return_value=10.0):
            self.source.enqueue_file(p1, play_when_ready=False)
            self.source.enqueue_file(p2, play_when_ready=False)
            self.source.enqueue_file(p3, play_when_ready=False)

        self.assertEqual(len(self.source.playlist), 3)
        self.assertEqual(self.source.playlist[0].path, p1)

        # Move track 0 to position 2
        self.source.move_track(0, 2)
        self.assertEqual(self.source.playlist[0].path, p2)
        self.assertEqual(self.source.playlist[1].path, p3)
        self.assertEqual(self.source.playlist[2].path, p1)

        # Remove track at index 1
        self.source.remove_track(1)
        self.assertEqual(len(self.source.playlist), 2)
        self.assertEqual(self.source.playlist[0].path, p2)
        self.assertEqual(self.source.playlist[1].path, p1)

        # Clear playlist
        self.source.clear_playlist()
        self.assertEqual(len(self.source.playlist), 0)

    def test_repeat_mode_transitions(self) -> None:
        self.assertEqual(self.source.repeat_mode, RepeatMode.OFF)
        self.source.set_repeat_mode(RepeatMode.ALL)
        self.assertEqual(self.source.repeat_mode, RepeatMode.ALL)
        self.source.set_repeat_mode(RepeatMode.ONE)
        self.assertEqual(self.source.repeat_mode, RepeatMode.ONE)

    def test_seek_triggers_epoch_advance_callback(self) -> None:
        item = PlaylistItem(path=Path("track.wav"), title="Track", duration_seconds=100.0)
        self.source._playlist = [item]
        self.source._current_index = 0
        self.source.seek(5.0)
        self.mock_epoch_cb.assert_called_once()

    def test_read_frame_when_stopped_returns_silence(self) -> None:
        buf = np.ones((480, 2), dtype=np.float32)
        has_audio = self.source.pull_frame(buf)
        self.assertFalse(has_audio)
        np.testing.assert_allclose(buf, 0.0)

    def test_move_track_preserves_active_audio_playback(self) -> None:
        """Moving another track above or past playing track must keep active audio synchronized."""
        from core.file_audio import LoadedTrackAudio

        items = [
            PlaylistItem(path=Path("track1.wav"), title="Track 1", duration_seconds=10.0),
            PlaylistItem(path=Path("track2.wav"), title="Track 2", duration_seconds=10.0),
            PlaylistItem(path=Path("track3.wav"), title="Track 3", duration_seconds=10.0),
        ]
        self.source._playlist = list(items)
        self.source._current_index = 1
        self.source._playing = True
        self.source._paused = False

        fake_reader = MagicMock()
        fake_reader.read_into.return_value = 480
        fake_reader.is_finished.return_value = False
        fake_reader.position_samples = 480

        self.source._active_audio = LoadedTrackAudio(
            index=1,
            path=items[1].path,
            multi=np.zeros((0, 2), dtype=np.float32),
            mono=np.zeros(0, dtype=np.float32),
            duration_seconds=10.0,
            num_samples=480000,
            reader=fake_reader,
        )

        # Move track 0 to position 2: track 1 (currently playing) shifts to index 0
        self.source.move_track(0, 2)
        self.assertEqual(self.source.current_index, 0)
        self.assertIsNotNone(self.source._active_audio)
        self.assertEqual(self.source._active_audio.index, 0)

        # Ensure pull_frame continues producing audio and does not cut off
        buf = np.zeros((480, 2), dtype=np.float32)
        has_audio = self.source.pull_frame(buf)
        self.assertTrue(has_audio)

    def test_pull_frame_lock_contention_non_blocking(self) -> None:
        """When UI thread holds the lock, pull_frame must immediately return False and zero out."""
        import threading

        buf = np.ones((480, 2), dtype=np.float32)
        lock_held = threading.Event()
        release_lock = threading.Event()

        def hold_lock():
            with self.source._lock:
                lock_held.set()
                release_lock.wait(timeout=2.0)

        t = threading.Thread(target=hold_lock)
        t.start()
        lock_held.wait(timeout=1.0)
        try:
            has_audio = self.source.pull_frame(buf)
            self.assertFalse(has_audio)
            np.testing.assert_allclose(buf, 0.0)
        finally:
            release_lock.set()
            t.join(timeout=1.0)

    def test_loaded_track_audio_no_mono_field(self) -> None:
        from core.file_audio import LoadedTrackAudio

        loaded = LoadedTrackAudio(
            index=0,
            path=Path("track.wav"),
            multi=np.zeros((100, 2), dtype=np.float32),
            duration_seconds=1.0,
            num_samples=100,
            sample_rate=48000,
        )
        self.assertEqual(loaded.sample_rate, 48000)
        self.assertFalse(hasattr(loaded, "mono"))

    def test_play_none_on_fresh_playlist_sets_current_index_zero(self) -> None:
        """Calling play(None) on a freshly populated playlist selects track 0 (C-05)."""
        from unittest.mock import patch

        item = PlaylistItem(path=Path("fresh.wav"), title="Fresh", duration_seconds=5.0)
        self.source._playlist = [item]
        self.assertEqual(self.source._current_index, -1)

        with patch.object(self.source, "_request_lazy_load") as mock_load:
            self.source.play(None)

        self.assertEqual(self.source._current_index, 0)
        self.assertTrue(self.source.is_playing)
        mock_load.assert_called_once_with(0, play_immediately=True, seek_pos=0)

    def test_repeat_one_requests_new_epoch_on_loop(self) -> None:
        """RepeatMode.ONE must request a new BroadcastRing epoch when looping to 0 (H-08)."""
        from core.file_audio import LoadedTrackAudio

        item = PlaylistItem(path=Path("loop.wav"), title="Loop", duration_seconds=0.01)
        self.source._playlist = [item]
        self.source._current_index = 0
        self.source._playing = True
        self.source._paused = False
        self.source._last_epoch_track_index = 0
        self.source.set_repeat_mode(RepeatMode.ONE)
        self.source._active_audio = LoadedTrackAudio(
            index=0,
            path=item.path,
            multi=np.ones((480, 2), dtype=np.float32) * 0.25,
            duration_seconds=0.01,
            num_samples=480,
            sample_rate=48000,
        )

        buf = np.zeros((480, 2), dtype=np.float32)
        has_audio = self.source.pull_frame(buf)

        self.assertTrue(has_audio)
        self.assertEqual(self.source.position, 0)
        self.assertEqual(self.source.check_epoch_request(), 0)
        self.assertIsNone(self.source.check_epoch_request())

    def test_unsubscribe_track_and_playlist_changed(self) -> None:
        """unsubscribe_track_changed and unsubscribe_playlist_changed stop future notifications."""
        from unittest.mock import patch

        playlist_cb = MagicMock()
        track_cb = MagicMock()

        self.source.subscribe_playlist_changed(playlist_cb)
        self.source.subscribe_track_changed(track_cb)

        with patch.object(Path, "exists", return_value=True), patch("core.file_audio.probe_audio_duration", return_value=5.0):
            self.source.enqueue_file(Path("a.wav"), play_when_ready=False)
        self.source._notify_track_changed(0)

        self.assertEqual(playlist_cb.call_count, 1)
        self.assertEqual(track_cb.call_count, 1)

        self.source.unsubscribe_playlist_changed(playlist_cb)
        self.source.unsubscribe_track_changed(track_cb)
        # Idempotent second unsubscribe
        self.source.unsubscribe_playlist_changed(playlist_cb)
        self.source.unsubscribe_track_changed(track_cb)

        self.source.clear_playlist()
        self.source._notify_track_changed(0)

        self.assertEqual(playlist_cb.call_count, 1)
        self.assertEqual(track_cb.call_count, 1)


if __name__ == "__main__":
    unittest.main()
