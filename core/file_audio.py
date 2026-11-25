"""File-based background audio playback source with Lazy Loading.

Stores only lightweight track references (file paths & metadata) in the playlist.
The audio payload for ONLY the currently-playing track is lazily loaded and decoded
into memory on a background worker thread. When switching tracks, clearing the playlist,
or advancing, previous audio buffers are immediately dereferenced and purged from memory,
guaranteeing minimal memory usage and zero audio stuttering/lag.
Conforms to AudioSource protocol.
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

from core.audio_source import AudioSource
from utils.audio_loader import AudioStreamReader, load_audio_file, probe_audio_duration
from utils.logger import get_logger

_logger = get_logger(__name__)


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
    multi: np.ndarray  # shape (num_samples, channels), float32
    duration_seconds: float
    num_samples: int
    sample_rate: int = 48000
    reader: AudioStreamReader | None = None

    def __init__(
        self,
        index: int,
        path: Path | str,
        multi: np.ndarray,
        duration_seconds: float,
        num_samples: int,
        sample_rate: int = 48000,
        reader: AudioStreamReader | None = None,
        mono: np.ndarray | None = None,
    ) -> None:
        object.__setattr__(self, "index", index)
        object.__setattr__(self, "path", Path(path))
        object.__setattr__(self, "multi", multi)
        object.__setattr__(self, "duration_seconds", float(duration_seconds))
        object.__setattr__(self, "num_samples", int(num_samples))
        object.__setattr__(self, "sample_rate", int(sample_rate))
        object.__setattr__(self, "reader", reader)


class FileAudioSource(AudioSource):
    """File-based media player source for background audio.

    Implements the AudioSource protocol.
    Owns playlist metadata, lazy loading worker, track decoding, seek, and playback cursor.
    Pulls canonical frames on demand on the mixer thread.
    """

    def __init__(
        self,
        target_rate: int = 48000,
        channels: int = 2,
        frame_samples: int = 480,
        on_epoch_advance: Callable[[], None] | None = None,
    ) -> None:
        self._target_rate = target_rate
        self._channels = max(1, channels)
        self._frame_samples = max(1, frame_samples)
        self._on_epoch_advance = on_epoch_advance

        # Source state
        self._enabled: bool = True
        self._volume: float = 1.0

        # Playlist and playback cursor guarded by self._lock
        self._lock = threading.RLock()
        self._playlist: list[PlaylistItem] = []
        self._repeat_mode: RepeatMode = RepeatMode.OFF
        self._shuffle: bool = False
        self._shuffle_order: list[int] = []

        self._current_index: int = -1
        self._position: int = 0
        self._playing: bool = False
        self._paused: bool = False

        # Single active track in RAM
        self._active_audio: LoadedTrackAudio | None = None

        # Pre-allocated stream scratch buffer
        self._stream_buf_multi = np.zeros((self._frame_samples * 4, self._channels), dtype=np.float32)

        # Thread-safe commands for mixer handoff
        self._seek_requested = threading.Event()
        self._pending_seek_position: int = 0
        self._epoch_needed: bool = False
        self._epoch_track_origin: int = 0
        self._last_epoch_track_index: int = -1

        # Subscribers
        self._on_playlist_changed_callbacks: list[Callable[[], None]] = []
        self._on_track_changed_callbacks: list[Callable[[int], None]] = []

        # Background loader thread & request queue for lazy loading
        self._load_queue: queue.Queue[tuple[int, int, Path, bool, int] | None] = queue.Queue()
        self._load_id_gen = itertools.count(1)
        self._current_load_id = 0
        self._closing = False
        self._worker = threading.Thread(target=self._lazy_loader_loop, name="bgaudio-lazy-loader", daemon=True)
        self._worker.start()

    @property
    def name(self) -> str:
        return "media_player"

    @property
    def is_enabled(self) -> bool:
        return self._enabled

    def set_enabled(self, enabled: bool) -> None:
        self._enabled = bool(enabled)

    @property
    def volume(self) -> float:
        return self._volume

    def set_volume(self, volume: float) -> None:
        self._volume = max(0.0, min(2.0, float(volume)))

    @property
    def is_playing(self) -> bool:
        with self._lock:
            return self._playing and not self._paused

    @property
    def is_paused(self) -> bool:
        with self._lock:
            return self._playing and self._paused

    @property
    def position(self) -> int:
        with self._lock:
            return self._position

    @position.setter
    def position(self, val: int) -> None:
        with self._lock:
            self._position = int(val)

    @property
    def current_index(self) -> int:
        with self._lock:
            return self._current_index

    @current_index.setter
    def current_index(self, val: int) -> None:
        with self._lock:
            self._current_index = int(val)

    @property
    def playing(self) -> bool:
        with self._lock:
            return self._playing

    @playing.setter
    def playing(self, val: bool) -> None:
        with self._lock:
            self._playing = bool(val)

    @property
    def paused(self) -> bool:
        with self._lock:
            return self._paused

    @paused.setter
    def paused(self, val: bool) -> None:
        with self._lock:
            self._paused = bool(val)

    @property
    def active_audio(self) -> LoadedTrackAudio | None:
        with self._lock:
            return self._active_audio

    @active_audio.setter
    def active_audio(self, val: LoadedTrackAudio | None) -> None:
        with self._lock:
            self._active_audio = val

    @property
    def seek_event(self) -> threading.Event:
        return self._seek_requested

    def set_playlist(self, items: list[PlaylistItem]) -> int:
        with self._lock:
            self._playlist = list(items)
            return self._current_index

    @property
    def current_track(self) -> PlaylistItem | None:
        with self._lock:
            if 0 <= self._current_index < len(self._playlist):
                return self._playlist[self._current_index]
            return None

    @property
    def current_path(self) -> str | None:
        track = self.current_track
        return str(track.path) if track else None

    @property
    def playlist(self) -> list[PlaylistItem]:
        with self._lock:
            return list(self._playlist)

    @property
    def repeat_mode(self) -> RepeatMode:
        with self._lock:
            return self._repeat_mode

    @property
    def is_shuffle(self) -> bool:
        with self._lock:
            return self._shuffle

    # ------------------------------------------------------------------
    # Notification & Subscriber API
    # ------------------------------------------------------------------

    def subscribe_playlist_changed(self, callback: Callable[[], None]) -> None:
        with self._lock:
            self._on_playlist_changed_callbacks.append(callback)

    def unsubscribe_playlist_changed(self, callback: Callable[[], None]) -> None:
        with self._lock:
            self._on_playlist_changed_callbacks = [cb for cb in self._on_playlist_changed_callbacks if cb != callback]

    def subscribe_track_changed(self, callback: Callable[[int], None]) -> None:
        with self._lock:
            self._on_track_changed_callbacks.append(callback)

    def unsubscribe_track_changed(self, callback: Callable[[int], None]) -> None:
        with self._lock:
            self._on_track_changed_callbacks = [cb for cb in self._on_track_changed_callbacks if cb != callback]

    def _notify_playlist_changed(self) -> None:
        with self._lock:
            callbacks = list(self._on_playlist_changed_callbacks)
        for cb in callbacks:
            try:
                cb()
            except Exception as exc:
                _logger.debug("Playlist callback failed: %s", exc)

    def _notify_track_changed(self, index: int) -> None:
        with self._lock:
            callbacks = list(self._on_track_changed_callbacks)
        for cb in callbacks:
            try:
                cb(index)
            except Exception as exc:
                _logger.debug("Track change callback failed: %s", exc)

    # ------------------------------------------------------------------
    # Playlist Management
    # ------------------------------------------------------------------

    def enqueue_file(self, path: str | Path, play_when_ready: bool = False) -> None:
        """Add an audio file reference to the playlist without loading audio data into RAM."""
        p = Path(path)
        if not p.exists():
            return
        duration = probe_audio_duration(p)
        item = PlaylistItem(path=p, title=p.stem, duration_seconds=duration)

        with self._lock:
            new_list = list(self._playlist)
            new_list.append(item)
            self._playlist = new_list
            self._update_shuffle_order()
            should_play = (len(new_list) == 1 and play_when_ready) or (self._current_index < 0 and play_when_ready)

        self._notify_playlist_changed()

        if should_play:
            self.play(0)

    def remove_track(self, index: int) -> None:
        """Remove a track reference from the playlist safely via Copy-On-Write."""
        with self._lock:
            if not (0 <= index < len(self._playlist)):
                return
            new_list = list(self._playlist)
            new_list.pop(index)
            self._playlist = new_list
            play_target = None
            stop_needed = False
            if self._current_index == index:
                self._clear_active_audio_memory()
                if new_list:
                    play_target = min(index, len(new_list) - 1)
                else:
                    stop_needed = True
                    self._current_index = -1
            elif self._current_index > index:
                self._current_index -= 1
                if self._active_audio is not None:
                    self._active_audio = LoadedTrackAudio(
                        index=self._current_index,
                        path=self._active_audio.path,
                        multi=self._active_audio.multi,
                        duration_seconds=self._active_audio.duration_seconds,
                        num_samples=self._active_audio.num_samples,
                        sample_rate=self._active_audio.sample_rate,
                        reader=self._active_audio.reader,
                    )
                self._last_epoch_track_index = self._current_index
            self._update_shuffle_order()

        self._notify_playlist_changed()
        if stop_needed:
            self.stop()
        elif play_target is not None:
            self.play(play_target)

    def move_track(self, from_index: int, to_index: int) -> None:
        """Reorder tracks in the playlist."""
        with self._lock:
            if not (0 <= from_index < len(self._playlist) and 0 <= to_index < len(self._playlist)):
                return
            if from_index == to_index:
                return

            new_list = list(self._playlist)
            track = new_list.pop(from_index)
            new_list.insert(to_index, track)

            old_current_index = self._current_index
            if self._current_index == from_index:
                self._current_index = to_index
            elif from_index < self._current_index <= to_index:
                self._current_index -= 1
            elif to_index <= self._current_index < from_index:
                self._current_index += 1

            if self._current_index != old_current_index:
                if self._active_audio is not None:
                    self._active_audio = LoadedTrackAudio(
                        index=self._current_index,
                        path=self._active_audio.path,
                        multi=self._active_audio.multi,
                        duration_seconds=self._active_audio.duration_seconds,
                        num_samples=self._active_audio.num_samples,
                        sample_rate=self._active_audio.sample_rate,
                        reader=self._active_audio.reader,
                    )
                self._last_epoch_track_index = self._current_index

            self._playlist = new_list
            self._update_shuffle_order()

        self._notify_playlist_changed()

    def clear_playlist(self) -> None:
        """Clear all track references and immediately free active audio buffer memory."""
        self.stop()
        with self._lock:
            self._current_load_id = next(self._load_id_gen)
            self._clear_active_audio_memory()
            self._playlist = []
            self._current_index = -1
            self._shuffle_order = []
        self._notify_playlist_changed()

    @property
    def is_seek_requested(self) -> bool:
        return self._seek_requested.is_set()

    def clear_active_audio_memory(self) -> None:
        """Immediately release loaded audio arrays and close background stream readers to free RAM."""
        self._clear_active_audio_memory()

    def _clear_active_audio_memory(self) -> None:
        """Immediately release loaded audio arrays and close background stream readers to free RAM."""
        if self._active_audio is not None and self._active_audio.reader is not None:
            try:
                self._active_audio.reader.close()
            except (OSError, RuntimeError, ValueError) as exc:
                _logger.warning("Failed to close audio reader: %s", exc)
        self._active_audio = None

    # ------------------------------------------------------------------
    # Playback Controls with Lazy Loading
    # ------------------------------------------------------------------

    def _play_locked(self, index: int | None = None) -> int | None:
        """Locked core of play(); returns track index to notify after releasing self._lock."""
        if not self._playlist:
            return None

        if index is not None and 0 <= index < len(self._playlist):
            self._current_index = index
            self._position = 0
            self._pending_seek_position = 0
            self._paused = False
            self._playing = True

            if self._active_audio is not None and self._active_audio.index == index:
                self._seek_requested.set()
                return index
            self._request_lazy_load(index, play_immediately=True, seek_pos=0)
            return None

        if self._current_index < 0 and self._playlist:
            self._current_index = 0
            self._position = 0
            self._pending_seek_position = 0
            self._playing = True
            self._paused = False
            self._request_lazy_load(0, play_immediately=True, seek_pos=0)
            return None

        self._paused = False
        self._playing = True
        if self._active_audio is None and 0 <= self._current_index < len(self._playlist):
            self._request_lazy_load(self._current_index, play_immediately=True, seek_pos=self._position)
        return None

    def play(self, index: int | None = None) -> None:
        """Start or resume playback with lazy loading of the requested track."""
        with self._lock:
            notify_idx = self._play_locked(index)

        if notify_idx is not None:
            self._notify_track_changed(notify_idx)

    def pause(self) -> None:
        with self._lock:
            if self._playing:
                self._paused = True

    def resume(self) -> None:
        with self._lock:
            if self._playing and self._paused:
                self._paused = False

    def toggle_play_pause(self) -> None:
        notify_idx: int | None = None
        with self._lock:
            if not self._playing:
                idx = self._current_index if self._current_index >= 0 else 0
                if self._playlist:
                    notify_idx = self._play_locked(idx)
            elif self._paused:
                self._paused = False
            else:
                self._paused = True
        if notify_idx is not None:
            self._notify_track_changed(notify_idx)

    def stop(self) -> None:
        with self._lock:
            self._playing = False
            self._paused = False
            self._position = 0

    def seek(self, position_seconds: float) -> None:
        with self._lock:
            if 0 <= self._current_index < len(self._playlist):
                item = self._playlist[self._current_index]
                if isinstance(item.duration_seconds, (int, float)) and item.duration_seconds > 0.0:
                    max_dur = float(item.duration_seconds)
                elif self._active_audio is not None:
                    max_dur = float(self._active_audio.duration_seconds)
                else:
                    max_dur = 0.0
                sample_pos = int(max(0.0, min(position_seconds, max_dur)) * self._target_rate)
                self._pending_seek_position = sample_pos
                self._seek_requested.set()
        if self._on_epoch_advance is not None:
            self._on_epoch_advance()

    def read_frame(self, out: np.ndarray) -> int:
        """Compatibility read method that fills out buffer and returns frame count."""
        self.pull_frame(out)
        return out.shape[0]

    def next_track(self) -> None:
        with self._lock:
            if not self._playlist:
                return
            if self._shuffle and self._shuffle_order:
                try:
                    curr_pos = self._shuffle_order.index(self._current_index)
                    next_idx = self._shuffle_order[(curr_pos + 1) % len(self._shuffle_order)]
                except ValueError:
                    next_idx = 0
            else:
                next_idx = (self._current_index + 1) % len(self._playlist)
        self.play(next_idx)

    def previous_track(self) -> None:
        with self._lock:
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
            else:
                prev_idx = (self._current_index - 1) % len(self._playlist)
        self.play(prev_idx)

    def set_repeat_mode(self, mode: RepeatMode) -> None:
        with self._lock:
            self._repeat_mode = mode

    def set_shuffle(self, enabled: bool) -> None:
        with self._lock:
            self._shuffle = enabled
            self._update_shuffle_order()

    def _update_shuffle_order(self) -> None:
        if self._playlist:
            self._shuffle_order = list(range(len(self._playlist)))
            random.shuffle(self._shuffle_order)
        else:
            self._shuffle_order = []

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
                with self._lock:
                    self._clear_active_audio_memory()
                dur = probe_audio_duration(path)

                if dur <= 30.0:
                    multi = load_audio_file(path, self._target_rate, self._channels)
                    num_samples = multi.shape[0]
                    duration_sec = num_samples / float(self._target_rate)
                    reader = None
                else:
                    reader = AudioStreamReader(
                        path=path,
                        target_rate=self._target_rate,
                        channels=self._channels,
                        buffer_seconds=3.0,
                    )
                    if seek_pos > 0:
                        reader.seek(seek_pos)
                    duration_sec = reader.duration_seconds
                    num_samples = reader.num_samples
                    empty_multi = np.empty((0, self._channels), dtype=np.float32)
                    multi = empty_multi

                loaded = LoadedTrackAudio(
                    index=index,
                    path=path,
                    multi=multi,
                    duration_seconds=duration_sec,
                    num_samples=num_samples,
                    sample_rate=self._target_rate,
                    reader=reader,
                )
                with self._lock:
                    if req_id == self._current_load_id and not self._closing:
                        self._active_audio = loaded
                        self._current_index = index
                        self._position = seek_pos
                        if play_imm:
                            self._playing = True
                            self._paused = False
                        should_notify = True
                    else:
                        should_notify = False

                if should_notify:
                    self._notify_track_changed(index)
                elif reader is not None:
                    reader.close()
            except Exception as exc:
                _logger.exception("Failed to lazily load audio '%s': %s", path, exc)
            finally:
                self._load_queue.task_done()

    # ------------------------------------------------------------------
    # Mixer Pull Interface (Called strictly from 'bg-audio-mixer' thread)
    # ------------------------------------------------------------------

    def check_epoch_request(self) -> int | None:
        """Check if an epoch reset is required (new track or seek).

        Returns the track origin position if a new epoch is needed, or None.
        """
        if self._seek_requested.is_set():
            self._seek_requested.clear()
            with self._lock:
                self._position = self._pending_seek_position
                if self._active_audio is not None and self._active_audio.reader is not None:
                    try:
                        self._active_audio.reader.seek(self._pending_seek_position)
                    except (OSError, RuntimeError, ValueError) as exc:
                        _logger.warning("Failed to seek reader on epoch request: %s", exc)
            return self._pending_seek_position

        if self._epoch_needed:
            self._epoch_needed = False
            return self._epoch_track_origin
        return None

    def pull_frame(self, out: np.ndarray) -> bool:
        """Pull one canonical frame into `out`.

        Returns True if audio data was written to `out`, False otherwise.
        Guarantees non-blocking lock acquire on the mixer thread.
        """
        if not self._lock.acquire(blocking=False):
            out.fill(0.0)
            return False

        notify_idx: int | None = None
        result = False
        try:
            loaded = self._active_audio

            # Consume pending seek request
            seek_applied = False
            if self._seek_requested.is_set():
                self._position = self._pending_seek_position
                if loaded is not None and loaded.reader is not None:
                    loaded.reader.seek(self._position)
                self._seek_requested.clear()
                seek_applied = True

            if not self._enabled or not self._playing or self._paused or not self._playlist:
                out.fill(0.0)
                return False

            if loaded is None or loaded.index != self._current_index:
                out.fill(0.0)
                return False

            # Detect epoch change trigger for BroadcastRing
            if loaded.index != self._last_epoch_track_index or seek_applied:
                self._epoch_needed = True
                self._epoch_track_origin = self._position
                self._last_epoch_track_index = loaded.index

            frame_len = self._frame_samples

            if loaded.reader is not None:
                reader = loaded.reader
                take = reader.read_into(self._stream_buf_multi, frame_len)
                self._position = reader.position_samples

                if take <= 0:
                    if reader.is_finished() or self._position >= loaded.num_samples:
                        _, notify_idx = self._advance_track_locked()
                    out.fill(0.0)
                    result = False
                else:
                    out[:take, :] = self._stream_buf_multi[:take, :]
                    if take < frame_len:
                        out[take:, :].fill(0.0)

                    if reader.is_finished() or self._position >= loaded.num_samples:
                        _, notify_idx = self._advance_track_locked()
                    result = True
            else:
                source = loaded.multi
                remaining = source.shape[0] - self._position

                if remaining <= 0:
                    _, notify_idx = self._advance_track_locked()
                    out.fill(0.0)
                    result = False
                else:
                    take = min(frame_len, remaining)
                    if source.ndim == 1:
                        for ch in range(self._channels):
                            out[:take, ch] = source[self._position : self._position + take]
                    elif source.shape[1] < self._channels:
                        for ch in range(self._channels):
                            src_ch = min(ch, source.shape[1] - 1)
                            out[:take, ch] = source[self._position : self._position + take, src_ch]
                    else:
                        out[:take, :] = source[self._position : self._position + take, : self._channels]

                    if take < frame_len:
                        out[take:, :].fill(0.0)

                    self._position += take
                    if self._position >= source.shape[0]:
                        _, notify_idx = self._advance_track_locked()

                    result = True
        finally:
            self._lock.release()

        if notify_idx is not None:
            self._notify_track_changed(notify_idx)
        return result

    def _advance_track_locked(self) -> tuple[bool, int | None]:
        """Advance cursor to next track while holding self._lock; returns (advanced, notify_idx)."""
        if self._repeat_mode == RepeatMode.ONE:
            self._position = 0
            self._epoch_needed = True
            self._epoch_track_origin = 0
            if self._active_audio is not None and self._active_audio.reader is not None:
                self._active_audio.reader.seek(0)
            return True, None

        if self._shuffle and self._shuffle_order:
            try:
                curr_pos = self._shuffle_order.index(self._current_index)
                if curr_pos + 1 < len(self._shuffle_order):
                    next_index = self._shuffle_order[curr_pos + 1]
                    return True, self._play_locked(next_index)
                elif self._repeat_mode == RepeatMode.ALL and self._shuffle_order:
                    self._update_shuffle_order()
                    next_index = self._shuffle_order[0]
                    return True, self._play_locked(next_index)
            except ValueError:
                pass
        else:
            next_index = self._current_index + 1
            if next_index < len(self._playlist):
                return True, self._play_locked(next_index)
            elif self._repeat_mode == RepeatMode.ALL and self._playlist:
                return True, self._play_locked(0)

        self._playing = False
        self._position = 0
        return False, None

    def _advance_track(self) -> bool:
        """Advance cursor to next track upon track completion."""
        with self._lock:
            advanced, notify_idx = self._advance_track_locked()
        if notify_idx is not None:
            self._notify_track_changed(notify_idx)
        return advanced

    def reset(self) -> None:
        self.stop()
        with self._lock:
            self._clear_active_audio_memory()

    def get_playback_status(self, playhead_samples: int | None = None) -> dict:
        """Returns a snapshot of the playback state for GUI updates."""
        with self._lock:
            track = self.current_track
            if self._playing:
                pos_samples = playhead_samples if playhead_samples is not None else self._position
            else:
                pos_samples = self._position
            pos_sec = pos_samples / float(self._target_rate) if self._target_rate else 0.0
            dur_sec = track.duration_seconds if track else 0.0
            if dur_sec == 0.0 and self._active_audio is not None and self._active_audio.index == self._current_index:
                dur_sec = self._active_audio.duration_seconds
            title = track.title if track else "No track loaded"
            is_playing = self._playing and not self._paused
            is_paused = self._playing and self._paused
            curr_idx = self._current_index
            repeat_mode = self._repeat_mode
            is_shuffle = self._shuffle
            pl_count = len(self._playlist)
            volume = self._volume
            enabled = self._enabled

        return {
            "is_playing": is_playing,
            "is_paused": is_paused,
            "current_index": curr_idx,
            "title": title,
            "position_seconds": pos_sec,
            "duration_seconds": dur_sec,
            "repeat_mode": repeat_mode,
            "is_shuffle": is_shuffle,
            "playlist_count": pl_count,
            "volume": volume,
            "enabled": enabled,
        }

    def close(self) -> None:
        self._closing = True
        self._load_queue.put(None)
        self._worker.join(timeout=2.0)
        with self._lock:
            self._clear_active_audio_memory()
