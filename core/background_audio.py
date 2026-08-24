"""Post-DSP background-music mixing.

Owns Tier-2 playback cursor state. File loading/decoding happens on a
dedicated non-real-time worker thread and is published to the Tier-2
processing thread via atomic reference/scalar swaps, mirroring the
Copy-On-Write handoff pattern used by utils.config.ConfigManager and the
threading.Event handoff used by core.engine.AudioEngine for state resets.
"""
from __future__ import annotations

import enum
import threading
from dataclasses import dataclass
from pathlib import Path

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
    safe to share across threads after publication."""
    path: Path
    multi: np.ndarray  # shape (num_samples, channels), float32
    mono: np.ndarray   # shape (num_samples,), float32


class BackgroundAudioController:
    """Extensible background-audio playback engine.

    Ownership rules (ARCHITECTURE.md §4.1):
      * `_playlist`, `_volume`, `_repeat_mode` are replaced wholesale by the
        UI thread (never mutated in place); Tier-2 reads them once per frame.
        Reference/scalar reassignment is atomic under CPython's GIL, the
        same assumption `core/engine.py` already relies on for `self.volume`.
      * `_current_index` / `_position` (the playback cursor) are mutated
        exclusively by the Tier-2 thread, inside `mix_into`.
      * File decoding happens on a dedicated `bgaudio-loader` worker thread
        (mirrors `utils.config.ConfigManager._persist_loop`), so Tier-2 never
        performs file I/O.

    This class intentionally exposes a playlist / repeat-mode model even
    though only single-track "load and play" is wired up to the CLI today,
    so future commands (queue, next/prev, repeat toggle, per-track volume)
    can be added without changing the mixing/ownership model.
    """

    def __init__(self, target_rate: int, channels: int) -> None:
        self._logger = get_logger(__name__)
        self._target_rate = target_rate
        self._channels = max(1, channels)

        # UI-thread-owned / published-by-reference state.
        self._playlist: list[BackgroundTrack] = []
        self._volume: float = 1.0
        self._repeat_mode: RepeatMode = RepeatMode.OFF

        # Tier-2-owned playback cursor.
        self._current_index: int = -1
        self._position: int = 0
        self._playing: bool = False

        # Loader thread + single-slot mailbox (mirrors ConfigManager's
        # persistence worker thread).
        self._load_lock = threading.Lock()
        self._load_cv = threading.Condition(self._load_lock)
        self._pending_load_path: Path | None = None
        self._closing = False
        self._worker = threading.Thread(target=self._loader_loop, name="bgaudio-loader", daemon=True)
        self._worker.start()

        # Handoff for "a new track just finished loading and should start
        # playing now" — consumed once per frame by Tier-2, matching the
        # AudioEngine._reset_requested Event pattern.
        self._new_track_ready = threading.Event()
        self._pending_track_index: int = -1

    # ------------------------------------------------------------------
    # UI-thread command API. Never call these from Tier-1 or Tier-2.
    # ------------------------------------------------------------------
    def enqueue_file(self, path: str) -> None:
        """Replace the playlist with a single track loaded from `path` and
        begin playing it as soon as background decoding completes.
        Non-blocking: safe to call from the UI/CLI thread."""
        with self._load_cv:
            self._pending_load_path = Path(path)
            self._load_cv.notify()

    def stop(self) -> None:
        """Stop playback. Safe to call even if nothing is loaded."""
        self._playing = False

    def set_volume(self, volume: float) -> None:
        self._volume = max(0.0, float(volume))

    def close(self) -> None:
        """Join the loader thread during application shutdown."""
        with self._load_cv:
            self._closing = True
            self._load_cv.notify()
        self._worker.join(timeout=2.0)

    @property
    def is_playing(self) -> bool:
        return self._playing

    @property
    def current_path(self) -> str | None:
        if 0 <= self._current_index < len(self._playlist):
            return str(self._playlist[self._current_index].path)
        return None

    # ------------------------------------------------------------------
    # Loader thread body. Performs blocking file I/O; never runs on
    # Tier-1 or Tier-2.
    # ------------------------------------------------------------------
    def _loader_loop(self) -> None:
        while True:
            with self._load_cv:
                while self._pending_load_path is None and not self._closing:
                    self._load_cv.wait()
                if self._pending_load_path is None and self._closing:
                    return
                path = self._pending_load_path
                self._pending_load_path = None
            try:
                multi, mono = load_audio_file(path, self._target_rate, self._channels)
                track = BackgroundTrack(path=path, multi=multi, mono=mono)
                # Build a brand-new list and reassign wholesale, so no thread
                # ever mutates a list another thread can concurrently read
                # (Copy-On-Write, ARCHITECTURE.md §4.2).
                self._playlist = [track]
                self._pending_track_index = 0
                self._new_track_ready.set()
            except Exception as exc:
                self._logger.exception(f"Failed to load background audio '{path}': {exc}")

    # ------------------------------------------------------------------
    # Tier-2 entry point: call exactly once per canonical frame from
    # core/engine.py, after the DSP pipeline and before output resampling.
    # ------------------------------------------------------------------
    def mix_into(self, output: np.ndarray, mono: bool) -> None:
        """Advance the playback cursor by one canonical frame and additively
        mix background audio (scaled by the current volume) into `output`
        in place. Must only be called from the Tier-2 processing thread.
        Zero-allocation; loop is bounded by playlist length so it can never
        spin unboundedly within a single frame."""
        if self._new_track_ready.is_set():
            self._current_index = self._pending_track_index
            self._position = 0
            self._playing = True
            self._new_track_ready.clear()

        if not self._playing or not self._playlist:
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
            if mono:
                output[written:written + take] += source[self._position:self._position + take] * self._volume
            else:
                output[written:written + take, :] += source[self._position:self._position + take, :] * self._volume
            self._position += take
            written += take

    def _advance_track(self) -> bool:
        """Move the Tier-2-owned cursor to the next track per `_repeat_mode`.
        Returns False if playback should stop."""
        if self._repeat_mode == RepeatMode.ONE:
            self._position = 0
            return True
        next_index = self._current_index + 1
        if next_index < len(self._playlist):
            self._current_index = next_index
            self._position = 0
            return True
        if self._repeat_mode == RepeatMode.ALL and self._playlist:
            self._current_index = 0
            self._position = 0
            return True
        self._playing = False
        self._position = 0
        return False
