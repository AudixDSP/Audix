"""Post-DSP background-audio mixing and playlist controller.

Owns Tier-2 playback cursor state. File loading and decoding happen on a
dedicated non-real-time worker thread and are published to the Tier-2
processing thread via atomic reference/scalar swaps, adhering to the
Copy-On-Write handoff pattern and real-time audio safety invariants
(ARCHITECTURE.md §1.1, §2.1, and §4.2).
"""
from __future__ import annotations

import enum
import queue
import random
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from utils.audio_loader import load_audio_file
from utils.logger import get_logger


class RepeatMode(enum.Enum):
    OFF = "off"
    ONE = "one"
    ALL = "all"


@dataclass(frozen=True)
class BackgroundTrack:
    """A fully-decoded, canonical-rate audio clip. Immutable once created;
    safe to share across threads after publication.
    """
    path: Path
    multi: np.ndarray        # shape (num_samples, channels), float32
    mono: np.ndarray         # shape (num_samples,), float32
    title: str
    duration_seconds: float
    num_samples: int


class BackgroundAudioController:
    """Multi-track background-audio playback and playlist management engine."""

    def __init__(self, target_rate: int = 48000, channels: int = 2) -> None:
        self._logger = get_logger(__name__)
        self._target_rate = target_rate
        self._channels = max(1, channels)

        # UI / caller configuration state
        self._playlist: list[BackgroundTrack] = []
        self._volume: float = 1.0
        self._repeat_mode: RepeatMode = RepeatMode.OFF
        self._shuffle: bool = False
        self._shuffle_order: list[int] = []

        # Playback cursor state (mutated exclusively by Tier-2 or via atomic commands)
        self._current_index: int = -1
        self._position: int = 0
        self._playing: bool = False
        self._paused: bool = False

        # Thread-safe commands for Tier-2 handoff
        self._seek_requested = threading.Event()
        self._pending_seek_position: int = 0

        self._track_change_requested = threading.Event()
        self._pending_track_index: int = -1
        self._pending_play_immediately: bool = True

        # Callbacks for UI notification
        self._on_playlist_changed_callbacks: list[Callable[[], None]] = []
        self._on_track_changed_callbacks: list[Callable[[int], None]] = []

        # Asynchronous background loader thread & queue
        self._load_queue: queue.Queue[Path | None] = queue.Queue()
        self._closing = False
        self._worker = threading.Thread(
            target=self._loader_loop, name="bgaudio-loader", daemon=True
        )
        self._worker.start()

    # ------------------------------------------------------------------
    # Notification & Subscriber API
    # ------------------------------------------------------------------

    def subscribe_playlist_changed(self, callback: Callable[[], None]) -> None:
        self._on_playlist_changed_callbacks.append(callback)

    def subscribe_track_changed(self, callback: Callable[[int], None]) -> None:
        self._on_track_changed_callbacks.append(callback)

    def _notify_playlist_changed(self) -> None:
        for cb in self._on_playlist_changed_callbacks:
            try:
                cb()
            except Exception as exc:
                self._logger.debug(f"Playlist callback failed: {exc}")

    def _notify_track_changed(self, index: int) -> None:
        for cb in self._on_track_changed_callbacks:
            try:
                cb(index)
            except Exception as exc:
                self._logger.debug(f"Track change callback failed: {exc}")

    # ------------------------------------------------------------------
    # Playlist Management (UI Thread API)
    # ------------------------------------------------------------------

    def enqueue_file(self, path: str | Path, play_when_ready: bool = False) -> None:
        """Enqueue an audio file for asynchronous decoding."""
        p = Path(path)
        self._load_queue.put(p)
        if play_when_ready and not self._playing:
            self._pending_play_immediately = True

    def remove_track(self, index: int) -> None:
        """Remove a track from the playlist safely via Copy-On-Write."""
        if 0 <= index < len(self._playlist):
            new_list = list(self._playlist)
            new_list.pop(index)
            self._playlist = new_list
            if self._current_index == index:
                if new_list:
                    self.play(min(index, len(new_list) - 1))
                else:
                    self.stop()
                    self._current_index = -1
            elif self._current_index > index:
                self._current_index -= 1
            self._update_shuffle_order()
            self._notify_playlist_changed()

    def move_track(self, from_index: int, to_index: int) -> None:
        """Reorder tracks in the playlist."""
        if 0 <= from_index < len(self._playlist) and 0 <= to_index < len(self._playlist):
            new_list = list(self._playlist)
            track = new_list.pop(from_index)
            new_list.insert(to_index, track)

            # Update current index reference
            if self._current_index == from_index:
                self._current_index = to_index
            elif from_index < self._current_index <= to_index:
                self._current_index -= 1
            elif to_index <= self._current_index < from_index:
                self._current_index += 1

            self._playlist = new_list
            self._update_shuffle_order()
            self._notify_playlist_changed()

    def clear_playlist(self) -> None:
        """Clear all tracks and stop playback."""
        self.stop()
        self._playlist = []
        self._current_index = -1
        self._shuffle_order = []
        self._notify_playlist_changed()

    # ------------------------------------------------------------------
    # Playback Controls (UI Thread API)
    # ------------------------------------------------------------------

    def play(self, index: int | None = None) -> None:
        """Start or resume playback, optionally specifying track index."""
        if not self._playlist:
            return

        if index is not None and 0 <= index < len(self._playlist):
            self._current_index = index
            self._pending_track_index = index
            self._pending_seek_position = 0
            self._track_change_requested.set()
            self._paused = False
            self._playing = True
            self._notify_track_changed(index)
        else:
            if self._current_index < 0 and self._playlist:
                self.play(0)
            else:
                self._paused = False
                self._playing = True

    def pause(self) -> None:
        """Pause playback without resetting position."""
        if self._playing:
            self._paused = True

    def resume(self) -> None:
        """Resume playback from paused state."""
        if self._playing and self._paused:
            self._paused = False

    def toggle_play_pause(self) -> None:
        """Toggle between Play and Pause states."""
        if not self._playing:
            if self._playlist:
                self.play(self._current_index if self._current_index >= 0 else 0)
        elif self._paused:
            self.resume()
        else:
            self.pause()

    def stop(self) -> None:
        """Stop playback and rewind to beginning."""
        self._playing = False
        self._paused = False
        self._position = 0

    def seek(self, position_seconds: float) -> None:
        """Seek to a timestamp in seconds within the current track."""
        if 0 <= self._current_index < len(self._playlist):
            track = self._playlist[self._current_index]
            sample_pos = int(max(0.0, min(position_seconds, track.duration_seconds)) * self._target_rate)
            self._pending_seek_position = sample_pos
            self._seek_requested.set()

    def next_track(self) -> None:
        """Skip to the next track."""
        if not self._playlist:
            return
        if self._shuffle and self._shuffle_order:
            try:
                curr_pos = self._shuffle_order.index(self._current_index)
                next_idx = self._shuffle_order[(curr_pos + 1) % len(self._shuffle_order)]
            except ValueError:
                next_idx = 0
            self.play(next_idx)
        else:
            next_idx = (self._current_index + 1) % len(self._playlist)
            self.play(next_idx)

    def previous_track(self) -> None:
        """Go to the previous track or restart current track if > 3s elapsed."""
        if not self._playlist:
            return
        current_time = self._position / float(self._target_rate) if self._target_rate else 0.0
        if current_time > 3.0:
            self.seek(0.0)
            return

        if self._shuffle and self._shuffle_order:
            try:
                curr_pos = self._shuffle_order.index(self._current_index)
                prev_idx = self._shuffle_order[(curr_pos - 1) % len(self._shuffle_order)]
            except ValueError:
                prev_idx = 0
            self.play(prev_idx)
        else:
            prev_idx = (self._current_index - 1) % len(self._playlist)
            self.play(prev_idx)

    def set_repeat_mode(self, mode: RepeatMode) -> None:
        self._repeat_mode = mode

    def set_shuffle(self, enabled: bool) -> None:
        self._shuffle = enabled
        self._update_shuffle_order()

    def set_volume(self, volume: float) -> None:
        self._volume = max(0.0, float(volume))

    def _update_shuffle_order(self) -> None:
        if self._playlist:
            self._shuffle_order = list(range(len(self._playlist)))
            random.shuffle(self._shuffle_order)
        else:
            self._shuffle_order = []

    # ------------------------------------------------------------------
    # Telemetry & Status API (Safe for periodic UI polling)
    # ------------------------------------------------------------------

    @property
    def is_playing(self) -> bool:
        return self._playing and not self._paused

    @property
    def is_paused(self) -> bool:
        return self._playing and self._paused

    @property
    def current_index(self) -> int:
        return self._current_index

    @property
    def current_track(self) -> BackgroundTrack | None:
        if 0 <= self._current_index < len(self._playlist):
            return self._playlist[self._current_index]
        return None

    @property
    def current_path(self) -> str | None:
        track = self.current_track
        return str(track.path) if track else None

    @property
    def playlist(self) -> list[BackgroundTrack]:
        return self._playlist

    @property
    def repeat_mode(self) -> RepeatMode:
        return self._repeat_mode

    @property
    def is_shuffle(self) -> bool:
        return self._shuffle

    @property
    def volume(self) -> float:
        return self._volume

    def get_playback_status(self) -> dict:
        """Returns a snapshot of the playback state for GUI updates."""
        track = self.current_track
        pos_samples = self._position
        pos_sec = pos_samples / float(self._target_rate) if self._target_rate else 0.0
        dur_sec = track.duration_seconds if track else 0.0
        title = track.title if track else "No track loaded"

        return {
            "is_playing": self._playing and not self._paused,
            "is_paused": self._playing and self._paused,
            "current_index": self._current_index,
            "title": title,
            "position_seconds": pos_sec,
            "duration_seconds": dur_sec,
            "repeat_mode": self._repeat_mode,
            "is_shuffle": self._shuffle,
            "playlist_count": len(self._playlist),
            "volume": self._volume,
        }

    # ------------------------------------------------------------------
    # Background Loader Thread
    # ------------------------------------------------------------------

    def _loader_loop(self) -> None:
        while not self._closing:
            try:
                path = self._load_queue.get(timeout=0.2)
            except queue.Empty:
                continue

            if path is None or self._closing:
                break

            try:
                multi, mono = load_audio_file(path, self._target_rate, self._channels)
                num_samples = multi.shape[0]
                duration_sec = num_samples / float(self._target_rate)
                track = BackgroundTrack(
                    path=path,
                    multi=multi,
                    mono=mono,
                    title=path.stem,
                    duration_seconds=duration_sec,
                    num_samples=num_samples,
                )

                # Atomic Copy-On-Write publication of new playlist
                new_list = list(self._playlist)
                new_list.append(track)
                self._playlist = new_list
                self._update_shuffle_order()

                # If first track and auto-play requested, trigger playback
                if len(new_list) == 1 and (self._pending_play_immediately or self._current_index < 0):
                    self.play(0)
                    self._pending_play_immediately = False

                self._notify_playlist_changed()
            except Exception as exc:
                self._logger.exception(f"Failed to load background audio '{path}': {exc}")
            finally:
                self._load_queue.task_done()

    # ------------------------------------------------------------------
    # Tier-2 Real-Time Mixing (Zero-allocation in steady state)
    # ------------------------------------------------------------------

    def mix_into(self, output: np.ndarray, mono: bool) -> None:
        """Advance playback and mix into canonical frame in-place.
        Must only be called from the Tier-2 real-time audio thread.
        """
        # Consume pending track change
        if self._track_change_requested.is_set():
            self._current_index = self._pending_track_index
            self._position = self._pending_seek_position
            self._track_change_requested.clear()

        # Consume pending seek request
        if self._seek_requested.is_set():
            self._position = self._pending_seek_position
            self._seek_requested.clear()

        if not self._playing or self._paused or not self._playlist:
            return

        frame_len = output.shape[0]
        written = 0
        max_track_advances = len(self._playlist) + 1
        advances = 0

        while written < frame_len and advances <= max_track_advances:
            if not (0 <= self._current_index < len(self._playlist)):
                self._playing = False
                break

            track = self._playlist[self._current_index]
            source = track.mono if mono else track.multi
            remaining = source.shape[0] - self._position

            if remaining <= 0:
                advances += 1
                if not self._advance_track():
                    break
                continue

            take = min(frame_len - written, remaining)
            vol = self._volume
            if mono:
                output[written:written + take] += source[self._position:self._position + take] * vol
            else:
                output[written:written + take, :] += source[self._position:self._position + take, :] * vol

            self._position += take
            written += take

    def _advance_track(self) -> bool:
        """Advance cursor to next track upon track completion."""
        if self._repeat_mode == RepeatMode.ONE:
            self._position = 0
            return True

        if self._shuffle and self._shuffle_order:
            try:
                curr_pos = self._shuffle_order.index(self._current_index)
                if curr_pos + 1 < len(self._shuffle_order):
                    self._current_index = self._shuffle_order[curr_pos + 1]
                    self._position = 0
                    return True
                elif self._repeat_mode == RepeatMode.ALL and self._shuffle_order:
                    self._update_shuffle_order()
                    self._current_index = self._shuffle_order[0]
                    self._position = 0
                    return True
            except ValueError:
                pass
        else:
            next_index = self._current_index + 1
            if next_index < len(self._playlist):
                self._current_index = next_index
                self._position = 0
                return True
            elif self._repeat_mode == RepeatMode.ALL and self._playlist:
                self._current_index = 0
                self._position = 0
                return True

        self._playing = False
        self._position = 0
        return False

    def close(self) -> None:
        """Shut down background worker thread."""
        self._closing = True
        self._load_queue.put(None)
        self._worker.join(timeout=2.0)
