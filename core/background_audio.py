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
import math
import queue
import random
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

from core.broadcast_ring import BroadcastRing, RingEpoch, RingReader
from utils.audio_loader import AudioStreamReader, load_audio_file, probe_audio_duration
from utils.logger import get_logger

_RING_SECONDS = 2.0
_TARGET_LAG_FRAMES = 6  # 6 x 480 samples = 60 ms
_MAX_LAG_FRAMES = 30
_DRIFT_KP = 4e-6  # step change per sample of lag error
_DRIFT_MAX_ADJ = 0.002
_PRODUCER_POLL_S = 0.005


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
    reader: AudioStreamReader | None = None


class AutoDucker:
    """Studio-grade Auto-Ducking envelope processor for background audio.

    Implements a 3-stage temporal envelope (Attack, Hold, Release) driven by
    a sidechain RMS energy detector on the incoming microphone frame.
    Guarantees Zero-Allocation during real-time frame processing on Tier-2.
    """

    def __init__(
        self,
        sample_rate: int = 48000,
        frame_samples: int = 480,
        enabled: bool = False,
        threshold_db: float = -35.0,
        attenuation_db: float = 12.0,
        attack_ms: float = 25.0,
        hold_ms: float = 400.0,
        release_ms: float = 500.0,
    ) -> None:
        self.sample_rate = sample_rate
        self.frame_samples = frame_samples
        self.enabled = enabled
        self.threshold_db = threshold_db
        self.attenuation_db = max(0.0, float(attenuation_db))
        self.attack_ms = max(0.1, float(attack_ms))
        self.hold_ms = max(0.0, float(hold_ms))
        self.release_ms = max(1.0, float(release_ms))

        self._target_duck_gain: float = 10.0 ** (-self.attenuation_db / 20.0)
        self._alpha_attack: float = 0.0
        self._alpha_release: float = 0.0
        self._hold_frames: int = 0
        self._recalculate_coefficients()

        # State machine variables (Tier-2 owned in steady-state)
        self._current_gain: float = 1.0
        self._hold_counter: int = 0
        self._state: str = "idle"

    def _recalculate_coefficients(self) -> None:
        frame_sec = self.frame_samples / float(max(1, self.sample_rate))
        att_sec = max(0.001, self.attack_ms / 1000.0)
        self._alpha_attack = 1.0 - math.exp(-frame_sec / att_sec)
        rel_sec = max(0.001, self.release_ms / 1000.0)
        self._alpha_release = 1.0 - math.exp(-frame_sec / rel_sec)
        self._hold_frames = max(0, int(round(self.hold_ms / (frame_sec * 1000.0))))

    @property
    def current_gain(self) -> float:
        return self._current_gain

    @property
    def state(self) -> str:
        return self._state

    def set_threshold_db(self, value: float) -> None:
        self.threshold_db = float(value)

    def set_attenuation_db(self, value: float) -> None:
        self.attenuation_db = max(0.0, float(value))
        self._target_duck_gain = 10.0 ** (-self.attenuation_db / 20.0)

    def set_attack_ms(self, value: float) -> None:
        self.attack_ms = max(0.1, float(value))
        self._recalculate_coefficients()

    def set_hold_ms(self, value: float) -> None:
        self.hold_ms = max(0.0, float(value))
        self._recalculate_coefficients()

    def set_release_ms(self, value: float) -> None:
        self.release_ms = max(1.0, float(value))
        self._recalculate_coefficients()

    def configure(self, settings: dict) -> None:
        if "enabled" in settings:
            self.enabled = bool(settings["enabled"])
        if "threshold_db" in settings:
            self.threshold_db = float(settings["threshold_db"])
        if "attenuation_db" in settings:
            self.set_attenuation_db(float(settings["attenuation_db"]))
        if "attack_ms" in settings:
            self.attack_ms = max(0.1, float(settings["attack_ms"]))
        if "hold_ms" in settings:
            self.hold_ms = max(0.0, float(settings["hold_ms"]))
        if "release_ms" in settings:
            self.release_ms = max(1.0, float(settings["release_ms"]))
        self._recalculate_coefficients()

    def reset(self) -> None:
        self._current_gain = 1.0
        self._hold_counter = 0
        self._state = "idle"

    @staticmethod
    def compute_rms_db(mic_frame: np.ndarray | None) -> float:
        """Compute RMS level in dBFS for an audio frame."""
        if mic_frame is None or mic_frame.size == 0:
            return -100.0
        if mic_frame.ndim == 1:
            mean_sq = float(np.dot(mic_frame, mic_frame)) / mic_frame.shape[0]
        else:
            mean_sq = float(np.sum(mic_frame * mic_frame)) / mic_frame.size
        if mean_sq <= 1e-10:
            return -100.0
        return 10.0 * math.log10(mean_sq)

    def process_frame(self, mic_frame: np.ndarray | None, frame_samples: int = 480) -> tuple[float, float]:
        """Update envelope state and return (start_gain, end_gain)."""
        start_gain = self._current_gain

        if not self.enabled or mic_frame is None or mic_frame.size == 0:
            self._current_gain = 1.0
            self._hold_counter = 0
            self._state = "idle"
            return 1.0, 1.0

        level_db = self.compute_rms_db(mic_frame)

        if level_db >= self.threshold_db:
            self._state = "attack"
            self._hold_counter = self._hold_frames
            target = self._target_duck_gain
            self._current_gain += self._alpha_attack * (target - self._current_gain)
            if self._current_gain <= target or abs(self._current_gain - target) < 1e-3:
                self._current_gain = target
        elif self._hold_counter > 0:
            self._state = "hold"
            self._hold_counter -= 1
        else:
            self._state = "release"
            target = 1.0
            self._current_gain += self._alpha_release * (target - self._current_gain)
            if self._current_gain >= 0.999:
                self._current_gain = 1.0
                self._state = "idle"

        return start_gain, self._current_gain


@dataclass
class _BusVoice:
    """Per-bus audio playback voice holding fractional reader, ducker, and scratch buffers."""
    reader: RingReader
    frame: np.ndarray
    ducker: AutoDucker
    last_duck_gain: float
    mono_scratch: np.ndarray
    ramp_scratch: np.ndarray
    read_pos: float = 0.0
    step: float = 1.0
    epoch_seen: object = None
    last_volume: float = 1.0
    underruns: int = 0
    resyncs: int = 0
    flush_gen: int = 0
    flush_seen: int = 0


class BackgroundAudioController:
    """Multi-track background-audio playback and playlist management engine with Lazy Loading."""

    def __init__(
        self,
        target_rate: int = 48000,
        channels: int = 2,
        config=None,
        device_manager=None,
        start_producer: bool = True,
    ) -> None:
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
        self._config = config
        if config is not None:
            tb = config.get("background_audio", "target_buses")
            self._target_buses: list[str] = list(tb)
            self._volume = float(config.get("background_audio", "volume"))
            self._last_volume = self._volume
            ducking_cfg = config.get("background_audio", "ducking")
            ducker_enabled = bool(ducking_cfg["enabled"])
            ducker_threshold_db = float(ducking_cfg["threshold_db"])
            ducker_attenuation_db = float(ducking_cfg["attenuation_db"])
            ducker_attack_ms = float(ducking_cfg["attack_ms"])
            ducker_hold_ms = float(ducking_cfg["hold_ms"])
            ducker_release_ms = float(ducking_cfg["release_ms"])
        else:
            self._target_buses: list[str] = ["bus_1"]
            self._volume = 1.0
            self._last_volume = 1.0
            ducker_enabled = False
            ducker_threshold_db = -35.0
            ducker_attenuation_db = 12.0
            ducker_attack_ms = 25.0
            ducker_hold_ms = 400.0
            ducker_release_ms = 500.0

        # Per-bus voices dictionary (replaced copy-on-write from control threads)
        self._bus_voices: dict[str, _BusVoice] = {}

        self._target_frame_samples = int(self._target_rate * 0.010)
        self._ducker = AutoDucker(
            sample_rate=self._target_rate,
            frame_samples=self._target_frame_samples,
            enabled=ducker_enabled,
            threshold_db=ducker_threshold_db,
            attenuation_db=ducker_attenuation_db,
            attack_ms=ducker_attack_ms,
            hold_ms=ducker_hold_ms,
            release_ms=ducker_release_ms,
        )

        # Pre-allocated scratch and gain ramp buffers for zero-allocation rendering
        self._rendered_frame = np.zeros((self._target_frame_samples, self._channels), dtype=np.float32)
        self._ramp_weights = np.linspace(0.0, 1.0, self._target_frame_samples, dtype=np.float32)
        self._mix_ramp = np.empty(self._target_frame_samples, dtype=np.float32)
        self._stream_buf_multi = np.zeros((self._target_frame_samples * 4, self._channels), dtype=np.float32)
        self._stream_buf_mono = np.zeros(self._target_frame_samples * 4, dtype=np.float32)

        # Broadcast ring buffer for multi-clock shared timeline
        self._ring = BroadcastRing(int(self._target_rate * _RING_SECONDS), self._channels)
        self._ring_track_index: int = -1
        self._monitor_frame = np.zeros((self._target_frame_samples, self._channels), dtype=np.float32)
        self._idle_deadline: float | None = None

        # Playback cursor state
        self._current_index: int = -1
        self._position: int = 0
        self._playing: bool = False
        self._paused: bool = False

        # Active loaded audio buffer (ONLY ONE TRACK IN RAM AT ANY TIME)
        self._active_audio: LoadedTrackAudio | None = None
        self._load_lock = threading.Lock()

        # Local audio monitor stream
        self._monitor = None
        try:
            from core.media_monitor import MediaMonitor

            self._monitor = MediaMonitor(
                device_manager=device_manager,
                config=config,
                controller=self,
                target_rate=self._target_rate,
                channels=self._channels,
            )
        except Exception as exc:
            self._logger.debug(f"MediaMonitor initialization deferred or failed: {exc}")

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

        # Producer thread 'bg-audio-mixer'
        self._mixer_stop_event = threading.Event()
        self._mixer_thread = threading.Thread(
            target=self._mixer_loop, name="bg-audio-mixer", daemon=True
        )
        if start_producer:
            self._mixer_thread.start()

        if self._config is not None:
            self._config.subscribe(self._apply_config_change)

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
                            reader=self._active_audio.reader,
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
                        reader=self._active_audio.reader,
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
        """Immediately release loaded audio arrays and close background stream readers to free RAM."""
        with self._load_lock:
            if self._active_audio is not None and self._active_audio.reader is not None:
                try:
                    self._active_audio.reader.close()
                except Exception as exc:
                    self._logger.warning("Failed to close audio reader: %s", exc)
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
            if isinstance(item.duration_seconds, (int, float)) and item.duration_seconds > 0.0:
                max_dur = float(item.duration_seconds)
            elif self._active_audio is not None:
                max_dur = float(self._active_audio.duration_seconds)
            else:
                max_dur = 0.0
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

    # ------------------------------------------------------------------
    # Auto-Ducking API
    # ------------------------------------------------------------------

    @property
    def ducker(self) -> AutoDucker:
        return self._ducker

    @property
    def ducking_enabled(self) -> bool:
        return self._ducker.enabled

    def set_ducking_enabled(self, enabled: bool) -> None:
        self._ducker.enabled = bool(enabled)
        for voice in self._bus_voices.values():
            voice.ducker.enabled = bool(enabled)

    def set_ducking_threshold(self, threshold_db: float) -> None:
        self._ducker.set_threshold_db(float(threshold_db))
        for voice in self._bus_voices.values():
            voice.ducker.set_threshold_db(float(threshold_db))

    def set_ducking_attenuation(self, attenuation_db: float) -> None:
        self._ducker.set_attenuation_db(float(attenuation_db))
        for voice in self._bus_voices.values():
            voice.ducker.set_attenuation_db(float(attenuation_db))

    def configure_ducking(self, settings: dict) -> None:
        self._ducker.configure(settings)
        for voice in self._bus_voices.values():
            voice.ducker.configure(settings)

    def reset_ducking(self, bus_id: str | None = None) -> None:
        if bus_id is None:
            self._ducker.reset()
            for voice in self._bus_voices.values():
                voice.ducker.reset()
                voice.last_duck_gain = 1.0
        else:
            voice = self._bus_voices.get(bus_id)
            if voice is not None:
                voice.ducker.reset()
                voice.last_duck_gain = 1.0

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

    def _playhead_samples(self) -> int:
        ring = self._ring
        epoch = ring.epoch
        active_read_pos = []
        for bus_id in self._target_buses:
            voice = self._bus_voices.get(bus_id)
            if voice is not None and voice.epoch_seen is epoch:
                active_read_pos.append(voice.read_pos)

        if active_read_pos:
            abs_pos = max(active_read_pos)
        else:
            abs_pos = ring.write_pos - _TARGET_LAG_FRAMES * self._target_frame_samples

        playhead = epoch.track_origin + (abs_pos - epoch.base_pos)
        return max(0, int(round(playhead)))

    def get_playback_status(self) -> dict:
        """Returns a snapshot of the playback state for GUI updates."""
        track = self.current_track
        if self._playing:
            pos_samples = self._playhead_samples()
        else:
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
            "monitor_enabled": self.monitor_enabled,
            "monitor_volume": self.monitor_volume,
        }

    # ------------------------------------------------------------------
    # Local Media Monitoring API
    # ------------------------------------------------------------------

    @property
    def monitor(self):
        return self._monitor

    @property
    def monitor_enabled(self) -> bool:
        return self._monitor.is_enabled if self._monitor is not None else False

    @property
    def monitor_volume(self) -> float:
        return self._monitor.volume if self._monitor is not None else 1.0

    def set_monitor_enabled(self, enabled: bool, device_index: int | None = None) -> None:
        if self._monitor is not None:
            if enabled:
                self._monitor.enable(device_index)
            else:
                self._monitor.disable()

    def set_monitor_volume(self, volume: float) -> None:
        if self._monitor is not None:
            self._monitor.volume = volume

    def set_monitor_device(self, device_index: int | None) -> None:
        if self._monitor is not None:
            self._monitor.set_device(device_index)

    def attach_monitor(self, config=None, device_manager=None) -> None:
        if self._monitor is None:
            try:
                from core.media_monitor import MediaMonitor

                self._monitor = MediaMonitor(
                    device_manager=device_manager,
                    config=config,
                    controller=self,
                    target_rate=self._target_rate,
                    channels=self._channels,
                )
            except Exception as exc:
                self._logger.warning(f"Failed to initialize MediaMonitor: {exc}")
        else:
            if config is not None:
                self._monitor.set_config(config)
            if device_manager is not None:
                self._monitor.set_device_manager(device_manager)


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
                self._clear_active_audio_memory()

                # 2. Probe track duration to choose between in-RAM vs Streaming
                dur = probe_audio_duration(path)

                # For audio under 30 seconds (sound effects, short clips), load entirely into memory.
                # For longer audio (music, podcasts, long tracks), use chunked streaming with a 3s ring buffer.
                if dur <= 30.0:
                    multi, mono = load_audio_file(path, self._target_rate, self._channels)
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
                    empty_mono = np.empty(0, dtype=np.float32)
                    multi = empty_multi
                    mono = empty_mono

                if req_id == self._current_load_id:
                    loaded = LoadedTrackAudio(
                        index=index,
                        path=path,
                        multi=multi,
                        mono=mono,
                        duration_seconds=duration_sec,
                        num_samples=num_samples,
                        reader=reader,
                    )
                    with self._load_lock:
                        self._active_audio = loaded
                        self._position = seek_pos
                        if play_imm:
                            self._playing = True
                            self._paused = False

                    self._notify_track_changed(index)
                else:
                    if reader is not None:
                        reader.close()
            except Exception as exc:
                self._logger.exception(f"Failed to lazily load audio '{path}': {exc}")
            finally:
                self._load_queue.task_done()

    # ------------------------------------------------------------------
    # Producer Thread & Frame Rendering
    # ------------------------------------------------------------------

    def _mixer_loop(self) -> None:
        from core import rt_sched

        with rt_sched.register_current_thread("bg-audio-mixer"):
            while not self._closing:
                if self._mixer_stop_event.wait(_PRODUCER_POLL_S):
                    break
                if self._closing:
                    break
                self._tick_once()

    def _tick_once(self) -> None:
        if self._seek_requested.is_set():
            self._render_into_ring()

        ring = self._ring
        current_epoch = ring.epoch
        frame_samples = self._target_frame_samples

        # Build the list of active reader positions:
        # for each voice whose bus is targeted and whose epoch_seen is ring.epoch
        active_read_pos = []
        for bus_id in self._target_buses:
            voice = self._bus_voices.get(bus_id)
            if voice is not None and voice.epoch_seen is current_epoch:
                active_read_pos.append(voice.read_pos)

        if active_read_pos:
            # DEMAND mode: paced by consumer
            self._idle_deadline = None
            target_write = max(active_read_pos) + (_TARGET_LAG_FRAMES + 1) * frame_samples
            min_read = min(active_read_pos)
            while (
                ring.write_pos < target_write
                and (ring.write_pos - min_read) < (ring.capacity - 2 * frame_samples)
            ):
                if not self._render_into_ring():
                    break
        else:
            # IDLE mode: nobody consuming, pace by wall clock
            now = time.monotonic()
            frame_dur = frame_samples / float(max(1, self._target_rate))
            if self._idle_deadline is None:
                self._idle_deadline = now

            if now >= self._idle_deadline:
                frames_due = int((now - self._idle_deadline) / frame_dur) + 1
                if frames_due > 5:
                    frames_due = 5
                    self._idle_deadline = now + frame_dur
                else:
                    self._idle_deadline += frames_due * frame_dur
                for _ in range(frames_due):
                    if not self._render_into_ring():
                        break

    def _render_into_ring(self) -> bool:
        loaded = self._active_audio

        # Consume pending seek request
        seek_applied = False
        if self._seek_requested.is_set():
            self._position = self._pending_seek_position
            if loaded is not None and loaded.reader is not None:
                loaded.reader.seek(self._position)
            self._seek_requested.clear()
            seek_applied = True

        if not self._playing or self._paused or not self._playlist:
            return False

        if loaded is None or loaded.index != self._current_index:
            return False

        # Epoch handling: when loaded.index != self._ring_track_index or right after a seek was applied,
        # call self._ring.start_new_epoch(track_origin=self._position) (before writing the first frame of the new content)
        # and update self._ring_track_index.
        if loaded.index != self._ring_track_index or seek_applied:
            self._ring.start_new_epoch(track_origin=self._position)
            self._ring_track_index = loaded.index

        frame_len = self._target_frame_samples

        if loaded.reader is not None:
            # Chunked streaming path via ring buffer
            reader = loaded.reader
            take = reader.read_into(self._stream_buf_multi, self._stream_buf_mono, frame_len)
            self._position = reader.position_samples

            if take <= 0:
                if reader.is_finished() or self._position >= loaded.num_samples:
                    self._advance_track()
                return False

            self._rendered_frame[:take, :] = self._stream_buf_multi[:take, :]
            if take < frame_len:
                self._rendered_frame[take:, :].fill(0.0)

            if reader.is_finished() or self._position >= loaded.num_samples:
                self._advance_track()
        else:
            # Pre-loaded full array in RAM path
            source = loaded.multi
            remaining = source.shape[0] - self._position

            if remaining <= 0:
                if not self._advance_track():
                    return False
                return False

            take = min(frame_len, remaining)
            if source.ndim == 1:
                for ch in range(self._channels):
                    self._rendered_frame[:take, ch] = source[self._position : self._position + take]
            elif source.shape[1] < self._channels:
                for ch in range(self._channels):
                    src_ch = min(ch, source.shape[1] - 1)
                    self._rendered_frame[:take, ch] = source[self._position : self._position + take, src_ch]
            else:
                self._rendered_frame[:take, :] = source[self._position : self._position + take, :self._channels]

            if take < frame_len:
                self._rendered_frame[take:, :].fill(0.0)

            self._position += take
            if self._position >= source.shape[0]:
                self._advance_track()

        # The ring always holds raw, unscaled audio
        self._ring.write(self._rendered_frame)

        # Monitor: if self._monitor is enabled, apply the global volume
        # (with the same ramp logic as today, using self._last_volume / self._volume)
        # to a pre-allocated self._monitor_frame COPY and push_frame that copy.
        if self._monitor is not None and self._monitor.is_enabled:
            np.copyto(self._monitor_frame, self._rendered_frame)
            effective_start = self._last_volume
            effective_end = self._volume

            if effective_start != effective_end:
                np.multiply(self._ramp_weights, (effective_end - effective_start), out=self._mix_ramp)
                np.add(self._mix_ramp, effective_start, out=self._mix_ramp)
                for ch in range(self._channels):
                    self._monitor_frame[:, ch] *= self._mix_ramp
                self._last_volume = effective_end
            elif effective_end != 1.0:
                self._monitor_frame *= effective_end
            else:
                self._last_volume = effective_end

            self._monitor.push_frame(self._monitor_frame)
        else:
            self._last_volume = self._volume

        return True

    def _render_next_frame(self) -> np.ndarray | None:
        """Compatibility wrapper for tests and external callers."""
        if self._render_into_ring():
            return self._rendered_frame
        return None

    # ------------------------------------------------------------------
    # Bus Voice Management & Routing API
    # ------------------------------------------------------------------

    def register_bus(self, bus_id: str) -> None:
        """Register an independent audio bus voice (copy-on-write)."""
        if bus_id in self._bus_voices:
            return
        new_voices = dict(self._bus_voices)
        ducker = AutoDucker(
            sample_rate=self._target_rate,
            frame_samples=self._target_frame_samples,
            enabled=self._ducker.enabled,
            threshold_db=self._ducker.threshold_db,
            attenuation_db=self._ducker.attenuation_db,
            attack_ms=self._ducker.attack_ms,
            hold_ms=self._ducker.hold_ms,
            release_ms=self._ducker.release_ms,
        )
        new_voices[bus_id] = _BusVoice(
            reader=RingReader(self._target_frame_samples, self._channels),
            frame=np.zeros((self._target_frame_samples, self._channels), dtype=np.float32),
            ducker=ducker,
            last_duck_gain=1.0,
            mono_scratch=np.empty((self._target_frame_samples,), dtype=np.float32),
            ramp_scratch=np.empty((self._target_frame_samples,), dtype=np.float32),
            read_pos=0.0,
            step=1.0,
            epoch_seen=None,
            last_volume=self._volume,
            underruns=0,
            resyncs=0,
            flush_gen=0,
            flush_seen=0,
        )
        self._bus_voices = new_voices

    def unregister_bus(self, bus_id: str) -> None:
        """Unregister an audio bus voice (copy-on-write)."""
        if bus_id not in self._bus_voices:
            return
        new_voices = dict(self._bus_voices)
        new_voices.pop(bus_id)
        self._bus_voices = new_voices

    @property
    def target_buses(self) -> list[str]:
        return list(self._target_buses)

    def set_target_buses(self, buses: list[str]) -> None:
        target_list = list(buses)
        old_targets = set(self._target_buses)
        self._target_buses = target_list
        new_targets = set(target_list)
        changed = old_targets ^ new_targets
        for bus_id in changed:
            voice = self._bus_voices.get(bus_id)
            if voice is not None:
                voice.flush_gen += 1

    def is_bus_targeted(self, bus_id: str) -> bool:
        return bus_id in self._target_buses

    # ------------------------------------------------------------------
    # Tier-2 Real-Time Mixing (Zero allocation, lock-free steady state)
    # ------------------------------------------------------------------

    def mix_into(
        self,
        output: np.ndarray,
        mono: bool,
        mic_frame: np.ndarray | None = None,
        bus_id: str | None = None,
    ) -> None:
        """Cheap and bus-local mixing into canonical frame in-place.
        Must only be called from Tier-2 audio thread for the specified bus.
        """
        # 1. voice = self._bus_voices.get(bus_id); return if None or bus_id not in self._target_buses.
        if bus_id is None:
            return
        voice = self._bus_voices.get(bus_id)
        if voice is None:
            return

        # 2. If voice.flush_gen != voice.flush_seen: voice.flush_seen = voice.flush_gen; voice.epoch_seen = None (forces a resync).
        if voice.flush_gen != voice.flush_seen:
            voice.flush_seen = voice.flush_gen
            voice.epoch_seen = None

        if bus_id not in self._target_buses:
            return

        # 3. ring = self._ring; epoch = ring.epoch; write_pos = ring.write_pos (read each once).
        # n = min(output.shape[0], frame_samples).
        ring = self._ring
        epoch = ring.epoch
        write_pos = ring.write_pos
        frame_samples = self._target_frame_samples
        n = min(output.shape[0], frame_samples)
        if n <= 0:
            return

        # 4. If epoch is not voice.epoch_seen: voice.epoch_seen = epoch; voice.read_pos = float(max(epoch.base_pos + 1, write_pos - _TARGET_LAG_FRAMES * frame_samples)); voice.step = 1.0.
        if epoch is not voice.epoch_seen:
            voice.epoch_seen = epoch
            voice.read_pos = float(max(epoch.base_pos + 1, write_pos - _TARGET_LAG_FRAMES * frame_samples))
            voice.step = 1.0

        # 5. lag = write_pos - voice.read_pos. If lag < n * voice.step + 4: voice.underruns += 1; return (no mixing, no cursor movement).
        # If lag > _MAX_LAG_FRAMES * frame_samples or lag > ring.capacity - 2 * frame_samples:
        # hard resync voice.read_pos = float(write_pos - _TARGET_LAG_FRAMES * frame_samples), voice.resyncs += 1, then continue.
        lag = write_pos - voice.read_pos
        if lag < n * voice.step + 4:
            voice.underruns += 1
            return

        if lag > _MAX_LAG_FRAMES * frame_samples or lag > ring.capacity - 2 * frame_samples:
            voice.read_pos = float(write_pos - _TARGET_LAG_FRAMES * frame_samples)
            voice.resyncs += 1
            lag = write_pos - voice.read_pos

        # 6. Drift control: err = lag - _TARGET_LAG_FRAMES * frame_samples; adj = clip(_DRIFT_KP * err, -_DRIFT_MAX_ADJ, _DRIFT_MAX_ADJ); voice.step = 1.0 + adj.
        err = (lag - n) - _TARGET_LAG_FRAMES * frame_samples
        adj = max(-_DRIFT_MAX_ADJ, min(_DRIFT_MAX_ADJ, _DRIFT_KP * err))
        voice.step = 1.0 + adj

        # 7. voice.reader.read(ring, voice.read_pos, voice.step, voice.frame); voice.read_pos += voice.step * n.
        voice.reader.read(ring, voice.read_pos, voice.step, voice.frame)
        voice.read_pos += voice.step * n

        # 8. Gain: total start gain voice.last_duck_gain * voice.last_volume, end gain duck_end * self._volume
        # (global volume is now applied here, per voice, with the existing ramp mechanism); afterwards voice.last_volume = self._volume.
        # Then keep the existing ducking / mono-downmix / channel-mapping / accumulate-into-output code, using voice.frame as the source.
        take = n
        duck_start, duck_end = voice.ducker.process_frame(mic_frame, take)
        effective_start = voice.last_duck_gain * voice.last_volume
        effective_end = duck_end * self._volume
        frame_slot = voice.frame

        if effective_start != effective_end and take > 1:
            if take == self._target_frame_samples:
                weights = self._ramp_weights
                ramp_buf = voice.ramp_scratch
            else:
                weights = np.linspace(0.0, 1.0, take, endpoint=True, dtype=np.float32)
                ramp_buf = np.empty(take, dtype=np.float32)
            np.multiply(weights, (effective_end - effective_start), out=ramp_buf[:take])
            np.add(ramp_buf[:take], effective_start, out=ramp_buf[:take])

            if mono:
                if frame_slot.ndim > 1 and frame_slot.shape[1] > 1:
                    np.mean(frame_slot[:take], axis=1, out=voice.mono_scratch[:take])
                    source = voice.mono_scratch[:take]
                else:
                    source = frame_slot[:take, 0] if frame_slot.ndim > 1 else frame_slot[:take]
                output[:take] += source * ramp_buf[:take]
            else:
                for ch in range(output.shape[1]):
                    src_ch = ch if ch < frame_slot.shape[1] else 0
                    output[:take, ch] += frame_slot[:take, src_ch] * ramp_buf[:take]
            voice.last_duck_gain = duck_end
            voice.last_volume = self._volume
        else:
            if mono:
                if frame_slot.ndim > 1 and frame_slot.shape[1] > 1:
                    np.mean(frame_slot[:take], axis=1, out=voice.mono_scratch[:take])
                    source = voice.mono_scratch[:take]
                else:
                    source = frame_slot[:take, 0] if frame_slot.ndim > 1 else frame_slot[:take]
                if effective_end != 1.0:
                    output[:take] += source * effective_end
                else:
                    output[:take] += source
            else:
                if effective_end != 1.0:
                    for ch in range(output.shape[1]):
                        src_ch = ch if ch < frame_slot.shape[1] else 0
                        output[:take, ch] += frame_slot[:take, src_ch] * effective_end
                else:
                    for ch in range(output.shape[1]):
                        src_ch = ch if ch < frame_slot.shape[1] else 0
                        output[:take, ch] += frame_slot[:take, src_ch]
            voice.last_duck_gain = duck_end
            voice.last_volume = self._volume

    def _apply_config_change(self, path: str, value: Any) -> None:
        """Handle background_audio configuration updates."""
        if path == "background_audio.volume":
            self.set_volume(float(value))
        elif path == "background_audio.monitor_volume":
            self.set_monitor_volume(float(value))
        elif path == "background_audio.monitor_enabled":
            if bool(value):
                dev_idx = None
                if self._config is not None:
                    dev_idx = self._config.get("background_audio", "monitor_device_index")
                self.set_monitor_enabled(True, dev_idx)
            else:
                self.set_monitor_enabled(False)
        elif path == "background_audio.monitor_device_index":
            self.set_monitor_device(value)
        elif path == "background_audio.target_buses":
            targets = list(value) if isinstance(value, list) else []
            self.set_target_buses(targets)
        elif path == "background_audio.ducking":
            if isinstance(value, dict):
                self.configure_ducking(value)
        elif path == "background_audio.ducking.enabled":
            self.set_ducking_enabled(bool(value))
        elif path == "background_audio.ducking.threshold_db":
            self.set_ducking_threshold(float(value))
        elif path == "background_audio.ducking.attenuation_db":
            self.set_ducking_attenuation(float(value))
        elif path == "background_audio.ducking.attack_ms":
            val = float(value)
            self._ducker.set_attack_ms(val)
            for voice in self._bus_voices.values():
                voice.ducker.set_attack_ms(val)
        elif path == "background_audio.ducking.hold_ms":
            val = float(value)
            self._ducker.set_hold_ms(val)
            for voice in self._bus_voices.values():
                voice.ducker.set_hold_ms(val)
        elif path == "background_audio.ducking.release_ms":
            val = float(value)
            self._ducker.set_release_ms(val)
            for voice in self._bus_voices.values():
                voice.ducker.set_release_ms(val)
        elif path == "":
            if isinstance(value, dict):
                bg = value.get("background_audio")
                if isinstance(bg, dict):
                    if "volume" in bg:
                        self.set_volume(float(bg["volume"]))
                    if "monitor_volume" in bg:
                        self.set_monitor_volume(float(bg["monitor_volume"]))
                    if "monitor_device_index" in bg:
                        self.set_monitor_device(bg["monitor_device_index"])
                    if "monitor_enabled" in bg:
                        menabled = bool(bg["monitor_enabled"])
                        dev_idx = bg.get("monitor_device_index")
                        self.set_monitor_enabled(menabled, dev_idx)
                    if "ducking" in bg and isinstance(bg["ducking"], dict):
                        self.configure_ducking(bg["ducking"])
                    if "target_buses" in bg and isinstance(bg["target_buses"], list):
                        self.set_target_buses(list(bg["target_buses"]))

    def _advance_track(self) -> bool:
        """Advance cursor to next track upon track completion."""
        if self._repeat_mode == RepeatMode.ONE:
            self._position = 0
            if self._active_audio is not None and self._active_audio.reader is not None:
                self._active_audio.reader.seek(0)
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
                # Boundary: active index was not found in shuffle order; fall back to sequential transition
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
        """Shut down background worker thread, close monitor stream, and clear memory."""
        self._closing = True
        self._mixer_stop_event.set()
        self._load_queue.put(None)
        if self._mixer_thread.is_alive():
            self._mixer_thread.join(timeout=2.0)
        self._worker.join(timeout=2.0)
        if self._config is not None:
            self._config.unsubscribe(self._apply_config_change)
        if self._monitor is not None:
            self._monitor.close()
            self._monitor = None
        self._clear_active_audio_memory()
        self._bus_voices = {}
