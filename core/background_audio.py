"""Post-DSP background-audio mixing and auxiliary inputs controller.

Coordinates two independent background audio sources:
1. Media Player (FileAudioSource): local file playback with playlist and lazy loading.
2. App Audio (AppAudioSource): live WASAPI process loopback capture of a selected desktop app.

Both sources write into their own lock-free SPSC rings.
The mixer unit running on the 'bg-audio-mixer' thread pulls frames from each enabled source,
applies per-source linear gain ramps, sums into a pre-allocated scratch buffer, and feeds
the result into the BroadcastRing for multi-bus distribution and local monitoring.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

from core.app_audio import AppAudioSource
from core.broadcast_ring import BroadcastRing, RingReader
from core.ducking import DuckingProcessor
from core.file_audio import FileAudioSource, LoadedTrackAudio, PlaylistItem, RepeatMode
from utils.gain_ramp import GainRamp
from utils.logger import get_logger

_RING_SECONDS = 2.0
_TARGET_LAG_FRAMES = 6  # 6 x 480 samples = 60 ms
_MAX_LAG_FRAMES = 30
_DRIFT_KP = 4e-6  # step change per sample of lag error
_DRIFT_MAX_ADJ = 0.002
_PRODUCER_POLL_S = 0.005


@dataclass
class _BusVoice:
    """Per-bus audio playback voice holding fractional reader, ducker, and scratch buffers."""

    reader: RingReader
    frame: np.ndarray
    ducker: DuckingProcessor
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
    """Multi-source auxiliary background audio controller and real-time mixer engine."""

    def __init__(
        self,
        target_rate: int = 48000,
        channels: int = 2,
        config=None,
        device_manager=None,
        start_producer: bool = True,
        frame_ms: int | None = None,
        watch_service=None,
    ) -> None:
        self._logger = get_logger(__name__)
        self._target_rate = target_rate
        self._channels = max(1, channels)
        if frame_ms is None:
            cfg_ms = config.get("audio", "frame_ms") if config is not None else None
            resolved_frame_ms = int(cfg_ms) if isinstance(cfg_ms, (int, float)) else 10
        else:
            resolved_frame_ms = int(frame_ms)
        self._target_frame_samples = int(self._target_rate * (resolved_frame_ms / 1000.0))
        self._watch_service = watch_service
        self._sessions_subscription: Any = None

        # Independent sources
        self._file_source = FileAudioSource(
            target_rate=self._target_rate,
            channels=self._channels,
            frame_samples=self._target_frame_samples,
        )
        self._app_source = AppAudioSource(
            target_rate=self._target_rate,
            channels=self._channels,
            frame_samples=self._target_frame_samples,
        )

        # Master / Stream mix volume
        self._volume: float = 1.0
        self._last_volume: float = 1.0
        self._config = config
        self._target_buses_lock = threading.Lock()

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

            # Load per-source configs
            mp_cfg = config.get("background_audio", "media_player")
            self._file_source.set_enabled(bool(mp_cfg["enabled"]))
            self._file_source.set_volume(float(mp_cfg["volume"]))

            app_cfg = config.get("background_audio", "app_audio")
            app_enabled = bool(app_cfg["enabled"])
            app_vol = float(app_cfg["volume"])
            self._app_source.set_volume(app_vol)
            if app_enabled:
                self._app_source.set_enabled(True)
        else:
            self._target_buses = ["bus_1"]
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

        self._ducker = DuckingProcessor(
            sample_rate=self._target_rate,
            frame_samples=self._target_frame_samples,
            enabled=ducker_enabled,
            threshold_db=ducker_threshold_db,
            attenuation_db=ducker_attenuation_db,
            attack_ms=ducker_attack_ms,
            hold_ms=ducker_hold_ms,
            release_ms=ducker_release_ms,
        )

        # Pre-allocated scratch buffers for mixing
        self._file_frame = np.zeros((self._target_frame_samples, self._channels), dtype=np.float32)
        self._app_frame = np.zeros((self._target_frame_samples, self._channels), dtype=np.float32)
        self._rendered_frame = np.zeros((self._target_frame_samples, self._channels), dtype=np.float32)

        # Per-source gain ramps to prevent zipper noise on volume changes
        self._file_gain_ramp = GainRamp(self._target_frame_samples, initial_gain=self._file_source.volume)
        self._app_gain_ramp = GainRamp(self._target_frame_samples, initial_gain=self._app_source.volume)

        # Monitor gain ramp buffers
        self._ramp_weights = np.linspace(0.0, 1.0, self._target_frame_samples, dtype=np.float32)
        self._mix_ramp = np.empty(self._target_frame_samples, dtype=np.float32)

        # Broadcast ring buffer for multi-clock shared timeline
        self._ring = BroadcastRing(int(self._target_rate * _RING_SECONDS), self._channels)
        self._monitor_frame = np.zeros((self._target_frame_samples, self._channels), dtype=np.float32)
        self._idle_deadline: float | None = None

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
            self._logger.debug("MediaMonitor initialization deferred or failed: %s", exc)

        # Producer thread 'bg-audio-mixer'
        self._closing = False
        self._mixer_stop_event = threading.Event()
        self._mixer_thread = threading.Thread(target=self._mixer_loop, name="bg-audio-mixer", daemon=True)
        if start_producer:
            self._mixer_thread.start()

        if self._config is not None:
            self._config.subscribe(self._apply_config_change)

        if self._watch_service is not None:
            try:
                from core.system_watch.types import WATCHER_AUDIO_SESSIONS

                self._sessions_subscription = self._watch_service.subscribe(
                    WATCHER_AUDIO_SESSIONS,
                    self._on_audio_sessions_changed,
                    replay=True,
                )
            except Exception as exc:
                self._logger.debug("Failed subscribing to audio_sessions watch: %s", exc)

    def _on_audio_sessions_changed(self, changeset: Any) -> None:
        """Triggered automatically when audio applications start, stop, or change audio sessions."""
        try:
            current_apps = list(changeset.current.values())
            self._app_source.reconcile(current_apps)
        except Exception as exc:
            self._logger.warning("Error reconciling App Audio sessions: %s", exc)

    # ------------------------------------------------------------------
    # Source Accessors & Per-Source Control API
    # ------------------------------------------------------------------

    @property
    def file_source(self) -> FileAudioSource:
        return self._file_source

    @property
    def app_source(self) -> AppAudioSource:
        return self._app_source

    @property
    def media_player_enabled(self) -> bool:
        return self._file_source.is_enabled

    def set_media_player_enabled(self, enabled: bool) -> None:
        self._file_source.set_enabled(enabled)

    @property
    def media_player_volume(self) -> float:
        return self._file_source.volume

    def set_media_player_volume(self, volume: float) -> None:
        self._file_source.set_volume(volume)

    @property
    def app_audio_enabled(self) -> bool:
        return self._app_source.is_enabled

    def set_app_audio_enabled(self, enabled: bool) -> None:
        self._app_source.set_enabled(enabled)

    @property
    def app_audio_volume(self) -> float:
        return self._app_source.volume

    def set_app_audio_volume(self, volume: float) -> None:
        self._app_source.set_volume(volume)

    def set_app_enabled(self, app_id: str, enabled: bool) -> None:
        self._app_source.set_app_enabled(app_id, enabled)

    def set_app_volume(self, app_id: str, volume: float) -> None:
        self._app_source.set_app_volume(app_id, volume)

    def get_app_status(self, app_id: str) -> dict[str, Any] | None:
        return self._app_source.get_app_status(app_id)

    def get_all_apps_status(self) -> dict[str, dict[str, Any]]:
        return self._app_source.get_all_apps_status()

    def reconcile_app_audio(self, running_apps: list[Any]) -> None:
        self._app_source.reconcile(running_apps)

    def get_app_audio_status(self) -> dict[str, Any]:
        return self._app_source.get_status()

    # ------------------------------------------------------------------
    # Backwards-Compatible Media Player Attributes & Methods
    # ------------------------------------------------------------------

    @property
    def _playlist(self) -> list[PlaylistItem]:
        return self._file_source.playlist

    @_playlist.setter
    def _playlist(self, val: list[PlaylistItem]) -> None:
        self._file_source.set_playlist(val)

    @property
    def _active_audio(self) -> LoadedTrackAudio | None:
        return self._file_source.active_audio

    @_active_audio.setter
    def _active_audio(self, val: LoadedTrackAudio | None) -> None:
        self._file_source.active_audio = val

    @property
    def _current_index(self) -> int:
        return self._file_source.current_index

    @_current_index.setter
    def _current_index(self, val: int) -> None:
        self._file_source.current_index = val

    @property
    def _playing(self) -> bool:
        return self._file_source.playing

    @_playing.setter
    def _playing(self, val: bool) -> None:
        self._file_source.playing = val

    @property
    def _paused(self) -> bool:
        return self._file_source.paused

    @_paused.setter
    def _paused(self, val: bool) -> None:
        self._file_source.paused = val

    @property
    def _position(self) -> int:
        return self._file_source.position

    @_position.setter
    def _position(self, val: int) -> None:
        self._file_source.position = val

    @property
    def _seek_requested(self) -> threading.Event:
        return self._file_source.seek_event

    @property
    def playlist(self) -> list[PlaylistItem]:
        return self._file_source.playlist

    @property
    def current_index(self) -> int:
        return self._file_source.current_index

    @property
    def current_track(self) -> PlaylistItem | None:
        return self._file_source.current_track

    @property
    def current_path(self) -> str | None:
        return self._file_source.current_path

    @property
    def is_playing(self) -> bool:
        return self._file_source.is_playing

    @property
    def is_paused(self) -> bool:
        return self._file_source.is_paused

    @property
    def repeat_mode(self) -> RepeatMode:
        return self._file_source.repeat_mode

    @property
    def is_shuffle(self) -> bool:
        return self._file_source.is_shuffle

    def subscribe_playlist_changed(self, callback: Callable[[], None]) -> None:
        self._file_source.subscribe_playlist_changed(callback)

    def unsubscribe_playlist_changed(self, callback: Callable[[], None]) -> None:
        self._file_source.unsubscribe_playlist_changed(callback)

    def subscribe_track_changed(self, callback: Callable[[int], None]) -> None:
        self._file_source.subscribe_track_changed(callback)

    def unsubscribe_track_changed(self, callback: Callable[[int], None]) -> None:
        self._file_source.unsubscribe_track_changed(callback)

    def enqueue_file(self, path: str | Path, play_when_ready: bool = False) -> None:
        self._file_source.enqueue_file(path, play_when_ready=play_when_ready)

    def remove_track(self, index: int) -> None:
        self._file_source.remove_track(index)

    def move_track(self, from_index: int, to_index: int) -> None:
        self._file_source.move_track(from_index, to_index)

    def clear_playlist(self) -> None:
        self._file_source.clear_playlist()

    def _clear_active_audio_memory(self) -> None:
        self._file_source.clear_active_audio_memory()

    def play(self, index: int | None = None) -> None:
        self._file_source.play(index)

    def pause(self) -> None:
        self._file_source.pause()

    def resume(self) -> None:
        self._file_source.resume()

    def toggle_play_pause(self) -> None:
        self._file_source.toggle_play_pause()

    def stop(self) -> None:
        self._file_source.stop()

    def seek(self, position_seconds: float) -> None:
        self._file_source.seek(position_seconds)

    def _mix_sources(self, num_samples: int | None = None) -> np.ndarray:
        """Mix enabled sources into rendered scratch frame."""
        self._rendered_frame.fill(0.0)
        file_active = self._file_source.is_enabled and self._file_source.is_playing and not self._file_source.is_paused and bool(self._file_source.playlist)
        app_active = self._app_source.is_enabled

        if file_active:
            if self._file_source.pull_frame(self._file_frame):
                self._file_gain_ramp.apply(self._file_frame, self._file_source.volume)
                self._rendered_frame += self._file_frame

        if app_active:
            if self._app_source.pull_frame(self._app_frame):
                self._app_gain_ramp.apply(self._app_frame, self._app_source.volume)
                self._rendered_frame += self._app_frame

        np.nan_to_num(self._rendered_frame, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        return self._rendered_frame

    def next_track(self) -> None:
        self._file_source.next_track()

    def previous_track(self) -> None:
        self._file_source.previous_track()

    def set_repeat_mode(self, mode: RepeatMode) -> None:
        self._file_source.set_repeat_mode(mode)

    def set_shuffle(self, enabled: bool) -> None:
        self._file_source.set_shuffle(enabled)

    # ------------------------------------------------------------------
    # Master Volume & Routing API
    # ------------------------------------------------------------------

    @property
    def volume(self) -> float:
        return self._volume

    def set_volume(self, volume: float) -> None:
        self._volume = max(0.0, min(2.0, float(volume)))

    @property
    def target_buses(self) -> list[str]:
        with self._target_buses_lock:
            return list(self._target_buses)

    def set_target_buses(self, buses: list[str]) -> None:
        target_list = list(buses)
        with self._target_buses_lock:
            old_targets = set(self._target_buses)
            self._target_buses = target_list
            new_targets = set(target_list)
        changed = old_targets ^ new_targets
        for bus_id in changed:
            voice = self._bus_voices.get(bus_id)
            if voice is not None:
                voice.flush_gen += 1

    def is_bus_targeted(self, bus_id: str) -> bool:
        """Thread-safe check whether a given audio bus is targeted for background audio mixing."""
        with self._target_buses_lock:
            return bus_id in self._target_buses

    # ------------------------------------------------------------------
    # Auto-Ducking API
    # ------------------------------------------------------------------

    @property
    def ducker(self) -> DuckingProcessor:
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
            voice_target: _BusVoice | None = self._bus_voices.get(bus_id)
            if voice_target is not None:
                voice_target.ducker.reset()
                voice_target.last_duck_gain = 1.0

    # ------------------------------------------------------------------
    # Telemetry & Status API
    # ------------------------------------------------------------------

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
        playhead = self._playhead_samples() if self._file_source.is_playing else None
        status = self._file_source.get_playback_status(playhead_samples=playhead)
        status["master_volume"] = self._volume
        status["monitor_enabled"] = self.monitor_enabled
        status["monitor_volume"] = self.monitor_volume
        return status

    # ------------------------------------------------------------------
    # Local Media Monitoring API
    # ------------------------------------------------------------------

    @property
    def monitor(self):
        return self._monitor

    @property
    def broadcast_ring(self) -> BroadcastRing:
        """Return the shared broadcast ring buffer."""
        return self._ring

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
                self._logger.warning("Failed to initialize MediaMonitor: %s", exc)
        else:
            if config is not None:
                self._monitor.set_config(config)
            if device_manager is not None:
                self._monitor.set_device_manager(device_manager)

    # ------------------------------------------------------------------
    # Producer Thread & Frame Rendering (Mixer Unit)
    # ------------------------------------------------------------------

    def _mixer_loop(self) -> None:
        from core import rt_sched

        last_err_log = 0.0
        with rt_sched.register_current_thread("bg-audio-mixer"):
            while not self._closing:
                if self._mixer_stop_event.wait(_PRODUCER_POLL_S):
                    break
                if self._closing:
                    break
                try:
                    self._tick_once()
                except Exception as exc:
                    now = time.monotonic()
                    if now - last_err_log >= 5.0:
                        self._logger.warning("Transient error in bg-audio-mixer tick: %s", exc)
                        last_err_log = now

    def _tick_once(self) -> None:
        if self._file_source.is_seek_requested:
            self._render_into_ring()

        ring = self._ring
        current_epoch = ring.epoch
        frame_samples = self._target_frame_samples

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
            while ring.write_pos < target_write and (ring.write_pos - min_read) < (ring.capacity - 2 * frame_samples):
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
        """Mix enabled auxiliary sources into BroadcastRing in-place."""
        file_active = self._file_source.is_enabled and self._file_source.is_playing and not self._file_source.is_paused and bool(self._file_source.playlist)
        app_active = self._app_source.is_enabled

        if not file_active and not app_active:
            if self._file_source.is_seek_requested:
                new_track_origin = self._file_source.check_epoch_request()
                if new_track_origin is not None:
                    self._ring.start_new_epoch(track_origin=new_track_origin)
            return False

        self._rendered_frame.fill(0.0)
        mixed_any = False

        # 1. Pull from File Source (Media Player)
        if file_active:
            got_file = self._file_source.pull_frame(self._file_frame)
            if got_file:
                self._file_gain_ramp.apply(self._file_frame, self._file_source.volume)
                self._rendered_frame += self._file_frame
                mixed_any = True
            else:
                self._file_gain_ramp.reset(self._file_source.volume)

        # 2. Pull from App Audio Source (WASAPI Process Loopback)
        if app_active:
            got_app = self._app_source.pull_frame(self._app_frame)
            if got_app:
                self._app_gain_ramp.apply(self._app_frame, self._app_source.volume)
                self._rendered_frame += self._app_frame
            else:
                self._app_gain_ramp.reset(self._app_source.volume)
            # Even on underrun (silence), app source is active so mixer must pace frames
            mixed_any = True

        # 3. Handle epoch synchronization after pull_frame() and before ring.write()
        new_track_origin = self._file_source.check_epoch_request()
        if new_track_origin is not None:
            self._ring.start_new_epoch(track_origin=new_track_origin)

        if not mixed_any:
            return False

        # 4. Handle NaN / Inf without steady-state allocations
        np.nan_to_num(self._rendered_frame, copy=False, nan=0.0, posinf=1.0, neginf=-1.0)

        # 5. Write unscaled raw mixed audio to broadcast ring
        self._ring.write(self._rendered_frame)

        # 6. Feed local monitor if active (scaled by master volume)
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

    @property
    def watch_service(self) -> Any:
        """Expose injected SystemWatchService instance."""
        return self._watch_service

    def _render_next_frame(self) -> np.ndarray | None:
        """Render the next audio frame into the internal broadcast ring buffer."""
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
        ducker = DuckingProcessor(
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
        """Bus-local mixing from BroadcastRing into canonical frame in-place.

        Must only be called from Tier-2 audio thread for the specified bus.
        """
        if bus_id is None:
            return
        voice = self._bus_voices.get(bus_id)
        if voice is None:
            return

        if voice.flush_gen != voice.flush_seen:
            voice.flush_seen = voice.flush_gen
            voice.epoch_seen = None

        if bus_id not in self._target_buses:
            return

        ring = self._ring
        epoch = ring.epoch
        write_pos = ring.write_pos
        frame_samples = self._target_frame_samples
        n = min(output.shape[0], frame_samples)
        if n <= 0:
            return

        if epoch is not voice.epoch_seen:
            voice.epoch_seen = epoch
            voice.read_pos = float(max(epoch.base_pos + 1, write_pos - _TARGET_LAG_FRAMES * frame_samples))
            voice.step = 1.0

        lag = write_pos - voice.read_pos
        if lag < n * voice.step + 4:
            voice.underruns += 1
            return

        if lag > _MAX_LAG_FRAMES * frame_samples or lag > ring.capacity - 2 * frame_samples:
            voice.read_pos = float(write_pos - _TARGET_LAG_FRAMES * frame_samples)
            voice.resyncs += 1
            lag = write_pos - voice.read_pos

        err = (lag - n) - _TARGET_LAG_FRAMES * frame_samples
        adj = max(-_DRIFT_MAX_ADJ, min(_DRIFT_MAX_ADJ, _DRIFT_KP * err))
        voice.step = 1.0 + adj

        voice.reader.read(ring, voice.read_pos, voice.step, voice.frame)
        voice.read_pos += voice.step * n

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

            scratch = voice.mono_scratch[:take]
            if mono:
                if frame_slot.ndim > 1 and frame_slot.shape[1] > 1:
                    np.mean(frame_slot[:take], axis=1, out=scratch)
                    np.multiply(scratch, ramp_buf[:take], out=scratch)
                else:
                    source = frame_slot[:take, 0] if frame_slot.ndim > 1 else frame_slot[:take]
                    np.multiply(source, ramp_buf[:take], out=scratch)
                np.add(output[:take], scratch, out=output[:take])
            else:
                for ch in range(output.shape[1]):
                    src_ch = ch if ch < frame_slot.shape[1] else 0
                    np.multiply(frame_slot[:take, src_ch], ramp_buf[:take], out=scratch)
                    np.add(output[:take, ch], scratch, out=output[:take, ch])
            voice.last_duck_gain = duck_end
            voice.last_volume = self._volume
        else:
            scratch = voice.mono_scratch[:take]
            if mono:
                if frame_slot.ndim > 1 and frame_slot.shape[1] > 1:
                    np.mean(frame_slot[:take], axis=1, out=scratch)
                    if effective_end != 1.0:
                        np.multiply(scratch, effective_end, out=scratch)
                    np.add(output[:take], scratch, out=output[:take])
                else:
                    source = frame_slot[:take, 0] if frame_slot.ndim > 1 else frame_slot[:take]
                    if effective_end != 1.0:
                        np.multiply(source, effective_end, out=scratch)
                        np.add(output[:take], scratch, out=output[:take])
                    else:
                        np.add(output[:take], source, out=output[:take])
            else:
                for ch in range(output.shape[1]):
                    src_ch = ch if ch < frame_slot.shape[1] else 0
                    if effective_end != 1.0:
                        np.multiply(frame_slot[:take, src_ch], effective_end, out=scratch)
                        np.add(output[:take, ch], scratch, out=output[:take, ch])
                    else:
                        np.add(output[:take, ch], frame_slot[:take, src_ch], out=output[:take, ch])
            voice.last_duck_gain = duck_end
            voice.last_volume = self._volume

    # ------------------------------------------------------------------
    # Config Subscription Handler
    # ------------------------------------------------------------------

    def _apply_config_change(self, path: str, value: Any) -> None:
        """Handle background_audio configuration updates."""
        if path == "background_audio.volume":
            self.set_volume(float(value))
        elif path == "background_audio.media_player.enabled":
            self.set_media_player_enabled(bool(value))
        elif path == "background_audio.media_player.volume":
            self.set_media_player_volume(float(value))
        elif path == "background_audio.app_audio.enabled":
            self.set_app_audio_enabled(bool(value))
        elif path == "background_audio.app_audio.volume":
            self.set_app_audio_volume(float(value))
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
                    if "media_player" in bg and isinstance(bg["media_player"], dict):
                        mp = bg["media_player"]
                        if "enabled" in mp:
                            self.set_media_player_enabled(bool(mp["enabled"]))
                        if "volume" in mp:
                            self.set_media_player_volume(float(mp["volume"]))
                    if "app_audio" in bg and isinstance(bg["app_audio"], dict):
                        app = bg["app_audio"]
                        if "enabled" in app:
                            self.set_app_audio_enabled(bool(app["enabled"]))
                        if "volume" in app:
                            self.set_app_audio_volume(float(app["volume"]))
                        apps_dict = app.get("apps", {})
                        if isinstance(apps_dict, dict):
                            self._app_source.reset_apps(apps_dict)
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

    def close(self) -> None:
        """Shut down background worker threads, close monitor and app capture streams, and clear memory."""
        self._closing = True
        self._mixer_stop_event.set()
        if self._mixer_thread.is_alive():
            self._mixer_thread.join(timeout=2.0)
        if self._sessions_subscription is not None:
            try:
                self._sessions_subscription.unsubscribe()
            except Exception as exc:
                self._logger.debug("Error unsubscribing from audio_sessions watch: %s", exc)
            self._sessions_subscription = None
        if self._config is not None:
            try:
                self._config.unsubscribe(self._apply_config_change)
            except Exception as exc:
                self._logger.debug("Error unsubscribing from config changes: %s", exc)
        if self._monitor is not None:
            try:
                self._monitor.close()
            except Exception as exc:
                self._logger.error("Error closing media monitor: %s", exc, exc_info=True)
            self._monitor = None
        try:
            self._file_source.close()
        except Exception as exc:
            self._logger.error("Error closing file audio source: %s", exc, exc_info=True)
        try:
            self._app_source.close()
        except Exception as exc:
            self._logger.error("Error closing app audio source: %s", exc, exc_info=True)
        self._bus_voices = {}
