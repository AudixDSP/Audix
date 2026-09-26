"""Post-DSP background-audio mixing and playlist controller with Lazy Loading.

Stores only lightweight track references (file paths & metadata) in the playlist.
The audio payload for ONLY the currently-playing track is lazily loaded and decoded
into memory on a background worker thread. When switching tracks, clearing the playlist,
or advancing, previous audio buffers are immediately dereferenced and purged from memory,
guaranteeing minimal memory usage and zero audio stuttering/lag.
"""
from __future__ import annotations

import enum
import itertools
import queue
import random
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from utils.audio_loader import load_audio_file, probe_audio_duration
from utils.logger import get_logger


class RepeatMode(enum.Enum):
    OFF = "off"
    ONE = "one"
    ALL = "all"


@dataclass(frozen=True)
class PlaylistItem:
    """Lightweight playlist track reference (stores only metadata/path, NO audio buffers in RAM)."""
    path: Path
    title: str
    duration_seconds: float = 0.0


@dataclass(frozen=True)
class LoadedTrackAudio:
    """Decoded audio buffer for the single active playing track in RAM."""
    index: int
    path: Path
    multi: np.ndarray        # shape (num_samples, channels), float32
    mono: np.ndarray         # shape (num_samples,), float32
    duration_seconds: float
    num_samples: int


class BackgroundAudioController:
    """Multi-track background-audio playback and playlist management engine with Lazy Loading."""

    def __init__(self, target_rate: int = 48000, channels: int = 2) -> None:
        self._logger = get_logger(__name__)
        self._target_rate = target_rate
        self._channels = max(1, channels)

        # UI / caller configuration state (lightweight playlist metadata only)
        self._playlist: list[PlaylistItem] = []
        self._volume: float = 1.0
        self._last_volume: float = 1.0
        self._repeat_mode: RepeatMode = RepeatMode.OFF
        self._shuffle: bool = False
        self._shuffle_order: list[int] = []

        # Playback cursor state
        self._current_index: int = -1
        self._position: int = 0
        self._playing: bool = False
        self._paused: bool = False

        # Active loaded audio buffer (ONLY ONE TRACK IN RAM AT ANY TIME)
        self._active_audio: LoadedTrackAudio | None = None
        self._load_lock = threading.Lock()

        # Thread-safe commands for Tier-2 handoff
        self._seek_requested = threading.Event()
        self._pending_seek_position: int = 0

        self._track_change_requested = threading.Event()
        self._pending_track_index: int = -1

        # Callbacks for UI notification
        self._on_playlist_changed_callbacks: list[Callable[[], None]] = []
        self._on_track_changed_callbacks: list[Callable[[int], None]] = []

        # Asynchronous background loader thread & request queue for lazy loading
        self._load_queue: queue.Queue[tuple[int, int, Path, bool, int] | None] = queue.Queue()
        self._load_id_gen = itertools.count(1)
        self._current_load_id = 0
        self._closing = False
        self._worker = threading.Thread(
            target=self._lazy_loader_loop, name="bgaudio-lazy-loader", daemon=True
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
    # Playlist Management (Lightweight References only)
    # ------------------------------------------------------------------

    def enqueue_file(self, path: str | Path, play_when_ready: bool = False) -> None:
        """Add an audio file reference to the playlist without loading audio data into RAM."""
        p = Path(path)
        if not p.exists():
            return
        duration = probe_audio_duration(p)
        item = PlaylistItem(path=p, title=p.stem, duration_seconds=duration)

        new_list = list(self._playlist)
        new_list.append(item)
        self._playlist = new_list
        self._update_shuffle_order()
        self._notify_playlist_changed()

        if (len(new_list) == 1 and play_when_ready) or (self._current_index < 0 and play_when_ready):
            self.play(0)

    def remove_track(self, index: int) -> None:
        """Remove a track reference from the playlist safely via Copy-On-Write."""
        if 0 <= index < len(self._playlist):
            new_list = list(self._playlist)
            new_list.pop(index)
            self._playlist = new_list
            if self._current_index == index:
                self._clear_active_audio_memory()
                if new_list:
                    self.play(min(index, len(new_list) - 1))
                else:
                    self.stop()
                    self._current_index = -1
            elif self._current_index > index:
                self._current_index -= 1
                with self._load_lock:
                    if self._active_audio is not None:
                        self._active_audio = LoadedTrackAudio(
                            index=self._current_index,
                            path=self._active_audio.path,
                            multi=self._active_audio.multi,
                            mono=self._active_audio.mono,
                            duration_seconds=self._active_audio.duration_seconds,
                            num_samples=self._active_audio.num_samples,
                        )
            self._update_shuffle_order()
            self._notify_playlist_changed()

    def move_track(self, from_index: int, to_index: int) -> None:
        """Reorder tracks in the playlist."""
        if 0 <= from_index < len(self._playlist) and 0 <= to_index < len(self._playlist):
            new_list = list(self._playlist)
            track = new_list.pop(from_index)
            new_list.insert(to_index, track)

            if self._current_index == from_index:
                self._current_index = to_index
            elif from_index < self._current_index <= to_index:
                self._current_index -= 1
            elif to_index <= self._current_index < from_index:
                self._current_index += 1

            with self._load_lock:
                if self._active_audio is not None and self._active_audio.index == from_index:
                    self._active_audio = LoadedTrackAudio(
                        index=self._current_index,
                        path=self._active_audio.path,
                        multi=self._active_audio.multi,
                        mono=self._active_audio.mono,
                        duration_seconds=self._active_audio.duration_seconds,
                        num_samples=self._active_audio.num_samples,
                    )

            self._playlist = new_list
            self._update_shuffle_order()
            self._notify_playlist_changed()

    def clear_playlist(self) -> None:
        """Clear all track references and immediately free active audio buffer memory."""
        self.stop()
        self._clear_active_audio_memory()
        self._playlist = []
        self._current_index = -1
        self._shuffle_order = []
        self._notify_playlist_changed()

    def _clear_active_audio_memory(self) -> None:
        """Immediately release loaded audio arrays to free RAM."""
        with self._load_lock:
            self._active_audio = None

    # ------------------------------------------------------------------
    # Playback Controls with Lazy Loading
    # ------------------------------------------------------------------

    def play(self, index: int | None = None) -> None:
        """Start or resume playback with lazy loading of the requested track."""
        if not self._playlist:
            return

        if index is not None and 0 <= index < len(self._playlist):
            self._current_index = index
            self._position = 0
            self._pending_seek_position = 0
            self._paused = False
            self._playing = True

            if self._active_audio is not None and self._active_audio.index == index:
                self._seek_requested.set()
                self._notify_track_changed(index)
            else:
                self._request_lazy_load(index, play_immediately=True, seek_pos=0)
        else:
            if self._current_index < 0 and self._playlist:
                self.play(0)
            else:
                self._paused = False
                self._playing = True
                if self._active_audio is None and 0 <= self._current_index < len(self._playlist):
                    self._request_lazy_load(self._current_index, play_immediately=True, seek_pos=self._position)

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
        """Stop playback and rewind position."""
        self._playing = False
        self._paused = False
        self._position = 0
        self._last_volume = self._volume

    def seek(self, position_seconds: float) -> None:
        """Seek to a timestamp in seconds within the current track."""
        if 0 <= self._current_index < len(self._playlist):
            item = self._playlist[self._current_index]
            max_dur = item.duration_seconds or (self._active_audio.duration_seconds if self._active_audio else 0.0)
            sample_pos = int(max(0.0, min(position_seconds, max_dur)) * self._target_rate)
            self._pending_seek_position = sample_pos
            self._seek_requested.set()

    def next_track(self) -> None:
        """Skip to the next track in playlist (lazily loaded)."""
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
        self._volume = max(0.0, min(2.0, float(volume)))

    def _update_shuffle_order(self) -> None:
        if self._playlist:
            self._shuffle_order = list(range(len(self._playlist)))
            random.shuffle(self._shuffle_order)
        else:
            self._shuffle_order = []

    # ------------------------------------------------------------------
    # Telemetry & Status API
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
    def current_track(self) -> PlaylistItem | None:
        if 0 <= self._current_index < len(self._playlist):
            return self._playlist[self._current_index]
        return None

    @property
    def current_path(self) -> str | None:
        track = self.current_track
        return str(track.path) if track else None

    @property
    def playlist(self) -> list[PlaylistItem]:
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
        if dur_sec == 0.0 and self._active_audio is not None and self._active_audio.index == self._current_index:
            dur_sec = self._active_audio.duration_seconds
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
    # Lazy Loader Worker Loop
    # ------------------------------------------------------------------

    def _request_lazy_load(self, index: int, play_immediately: bool = True, seek_pos: int = 0) -> None:
        if 0 <= index < len(self._playlist):
            self._current_load_id = next(self._load_id_gen)
            path = self._playlist[index].path
            self._load_queue.put((self._current_load_id, index, path, play_immediately, seek_pos))

    def _lazy_loader_loop(self) -> None:
        while not self._closing:
            try:
                item = self._load_queue.get(timeout=0.2)
            except queue.Empty:
                continue

            if item is None or self._closing:
                break

            req_id, index, path, play_imm, seek_pos = item

            if req_id != self._current_load_id:
                self._load_queue.task_done()
                continue

            try:
                # 1. IMMEDIATE MEMORY CLEARING of previous track before decoding
                with self._load_lock:
                    self._active_audio = None

                # 2. Decode the requested track into memory
                multi, mono = load_audio_file(path, self._target_rate, self._channels)
                num_samples = multi.shape[0]
                duration_sec = num_samples / float(self._target_rate)

                if req_id == self._current_load_id:
                    loaded = LoadedTrackAudio(
                        index=index,
                        path=path,
                        multi=multi,
                        mono=mono,
                        duration_seconds=duration_sec,
                        num_samples=num_samples,
                    )
                    with self._load_lock:
                        self._active_audio = loaded
                        self._position = seek_pos
                        if play_imm:
                            self._playing = True
                            self._paused = False

                    self._notify_track_changed(index)
            except Exception as exc:
                self._logger.exception(f"Failed to lazily load audio '{path}': {exc}")
            finally:
                self._load_queue.task_done()

    # ------------------------------------------------------------------
    # Tier-2 Real-Time Mixing (Zero allocation, lock-free steady state)
    # ------------------------------------------------------------------

    def mix_into(self, output: np.ndarray, mono: bool) -> None:
        """Advance playback and mix into canonical frame in-place.
        Must only be called from the Tier-2 real-time audio thread.
        """
        # Consume pending seek request
        if self._seek_requested.is_set():
            self._position = self._pending_seek_position
            self._seek_requested.clear()

        if not self._playing or self._paused or not self._playlist:
            return

        loaded = self._active_audio
        if loaded is None or loaded.index != self._current_index:
            return

        frame_len = output.shape[0]
        source = loaded.mono if mono else loaded.multi
        remaining = source.shape[0] - self._position

        if remaining <= 0:
            if not self._advance_track():
                return
            return

        take = min(frame_len, remaining)
        vol = self._volume
        if vol != self._last_volume and take > 1:
            ramp = np.linspace(self._last_volume, vol, take, dtype=np.float32)
            if mono:
                output[:take] += source[self._position:self._position + take] * ramp
            else:
                output[:take, :] += source[self._position:self._position + take, :] * ramp[:, np.newaxis]
            self._last_volume = vol
        else:
            if mono:
                output[:take] += source[self._position:self._position + take] * vol
            else:
                output[:take, :] += source[self._position:self._position + take, :] * vol
            self._last_volume = vol

        self._position += take

        if self._position >= source.shape[0]:
            self._advance_track()

    def _advance_track(self) -> bool:
        """Advance cursor to next track upon track completion."""
        if self._repeat_mode == RepeatMode.ONE:
            self._position = 0
            return True

        if self._shuffle and self._shuffle_order:
            try:
                curr_pos = self._shuffle_order.index(self._current_index)
                if curr_pos + 1 < len(self._shuffle_order):
                    next_index = self._shuffle_order[curr_pos + 1]
                    self.play(next_index)
                    return True
                elif self._repeat_mode == RepeatMode.ALL and self._shuffle_order:
                    self._update_shuffle_order()
                    next_index = self._shuffle_order[0]
                    self.play(next_index)
                    return True
            except ValueError:
                pass
        else:
            next_index = self._current_index + 1
            if next_index < len(self._playlist):
                self.play(next_index)
                return True
            elif self._repeat_mode == RepeatMode.ALL and self._playlist:
                self.play(0)
                return True

        self._playing = False
        self._position = 0
        return False

    def close(self) -> None:
        """Shut down background worker thread and clear memory."""
        self._closing = True
        self._load_queue.put(None)
        self._worker.join(timeout=2.0)
        self._clear_active_audio_memory()
