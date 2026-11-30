"""Post-DSP background-audio mixing and auxiliary inputs controller.

Coordinates two independent background audio sources:
1. Media Player (FileAudioSource): local file playback with playlist and lazy loading.
2. App Audio (AppAudioSource): live WASAPI process loopback capture of desktop apps.

Both sources are published individually into ``AudioRoutingMatrix`` on the
``bg-audio-mixer`` thread so each source can be routed independently to any
output bus or Local Monitor with per-cell volume and ducking.
"""

from __future__ import annotations

import contextlib
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from core.auxiliary.app_source import AppAudioSource
from core.auxiliary.ducking import DuckingProcessor
from core.auxiliary.file_source import FileAudioSource, PlaylistItem, RepeatMode
from core.routing import AudioRoutingMatrix, RoutingChangeEvent, SourceDescriptor, SourceKind
from utils.gain_ramp import GainRamp
from utils.logger import get_logger

_PRODUCER_POLL_S = 0.005


class BackgroundAudioController:
    """Multi-source auxiliary background audio controller and real-time publisher."""

    def __init__(
        self,
        target_rate: int = 48000,
        channels: int = 2,
        config=None,
        device_manager=None,
        start_producer: bool = True,
        frame_ms: int | None = None,
        watch_service=None,
        routing_matrix: AudioRoutingMatrix | None = None,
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
        self._config = config

        # Session-only Per-Source x Per-Bus routing matrix
        self._owns_routing_matrix = routing_matrix is None
        self._routing_matrix = (
            routing_matrix
            if routing_matrix is not None
            else AudioRoutingMatrix(
                target_rate=self._target_rate,
                channels=self._channels,
                frame_samples=self._target_frame_samples,
                config=config,
            )
        )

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

        if config is not None:
            ducking_cfg = config.get("background_audio", "ducking")
            ducker_enabled = bool(ducking_cfg["enabled"])
            ducker_threshold_db = float(ducking_cfg["threshold_db"])
            ducker_attenuation_db = float(ducking_cfg["attenuation_db"])
            ducker_attack_ms = float(ducking_cfg["attack_ms"])
            ducker_hold_ms = float(ducking_cfg["hold_ms"])
            ducker_release_ms = float(ducking_cfg["release_ms"])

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
            ducker_enabled = False
            ducker_threshold_db = -35.0
            ducker_attenuation_db = 12.0
            ducker_attack_ms = 25.0
            ducker_hold_ms = 400.0
            ducker_release_ms = 500.0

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
        if not self._owns_routing_matrix:
            self._routing_matrix.configure_ducking(
                {
                    "enabled": ducker_enabled,
                    "threshold_db": ducker_threshold_db,
                    "attenuation_db": ducker_attenuation_db,
                    "attack_ms": ducker_attack_ms,
                    "hold_ms": ducker_hold_ms,
                    "release_ms": ducker_release_ms,
                }
            )
            if config is not None:
                with contextlib.suppress(KeyError, AttributeError, TypeError):
                    self._routing_matrix.set_monitor_enabled(bool(config.get("background_audio", "monitor_enabled")))

        # Register configured buses and media_player source on the routing matrix
        if config is not None:
            with contextlib.suppress(KeyError, AttributeError, TypeError):
                buses_cfg = config.get("buses")
                if isinstance(buses_cfg, dict):
                    for b_id, b_data in buses_cfg.items():
                        b_name = b_data.get("name", b_id) if isinstance(b_data, dict) else b_id
                        self._routing_matrix.register_bus(str(b_id), str(b_name))

        self._routing_matrix.register_source(
            SourceDescriptor(
                source_id="media_player",
                kind=SourceKind.MEDIA_PLAYER,
                display_name="Media Player",
                active=self._file_source.is_enabled,
            )
        )
        self._sync_app_sources_to_matrix()
        self._app_source.set_route_checker(self._routing_matrix.is_source_routed_anywhere)
        self._routing_matrix.subscribe(self._on_routing_changed)

        # Pre-allocated scratch buffers for publisher thread
        self._file_frame = np.zeros((self._target_frame_samples, self._channels), dtype=np.float32)
        self._app_frame = np.zeros((self._target_frame_samples, self._channels), dtype=np.float32)
        self._monitor_frame = np.zeros((self._target_frame_samples, self._channels), dtype=np.float32)

        # Per-source gain ramp to prevent zipper noise on media_player volume changes
        self._file_gain_ramp = GainRamp(self._target_frame_samples, initial_gain=self._file_source.volume)
        self._idle_deadline: float | None = None

        # Local audio monitor stream
        self._monitor = None
        try:
            from core.auxiliary.media_monitor import MediaMonitor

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
                from core.system_watch.models import WATCHER_AUDIO_SESSIONS

                self._sessions_subscription = self._watch_service.subscribe(
                    WATCHER_AUDIO_SESSIONS,
                    self._on_audio_sessions_changed,
                    replay=True,
                )
            except Exception as exc:
                self._logger.debug("Failed subscribing to audio_sessions watch: %s", exc)

    def _on_routing_changed(self, event: RoutingChangeEvent) -> None:
        """Re-sync app capture desired states when routing changes enable or disable an app route."""
        if event.kind in ("cell_changed", "bus_added", "bus_removed"):
            self._app_source.sync_desired_states()

    def _sync_app_sources_to_matrix(self) -> None:
        """Synchronize discovered/configured AppAudioSource channels into AudioRoutingMatrix."""
        apps_status = self._app_source.get_all_apps_status()
        group_enabled = self._app_source.is_enabled
        active_ids: set[str] = set()

        for app_id, info in apps_status.items():
            src_id = f"app:{app_id}"
            active_ids.add(src_id)
            descriptor = SourceDescriptor(
                source_id=src_id,
                kind=SourceKind.APPLICATION,
                display_name=str(info.get("display_name") or app_id),
                subtitle=str(info.get("process_name") or ""),
                active=bool(group_enabled and info.get("enabled", False)),
            )
            if self._routing_matrix.get_source(src_id) != descriptor:
                self._routing_matrix.register_source(descriptor)

        for existing in self._routing_matrix.list_sources(kind=SourceKind.APPLICATION):
            if existing.source_id not in active_ids:
                self._routing_matrix.unregister_source(existing.source_id)

    def _on_audio_sessions_changed(self, changeset: Any) -> None:
        """Triggered automatically when audio applications start, stop, or change audio sessions."""
        try:
            current_apps = list(changeset.current.values())
            self._app_source.reconcile(current_apps)
            self._sync_app_sources_to_matrix()
        except Exception as exc:
            self._logger.warning("Error reconciling App Audio sessions: %s", exc)

    # ------------------------------------------------------------------
    # Routing Matrix & Source Accessors
    # ------------------------------------------------------------------

    @property
    def routing_matrix(self) -> AudioRoutingMatrix:
        """Expose the session-only Per-Source x Per-Bus AudioRoutingMatrix."""
        return self._routing_matrix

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
        val = bool(enabled)
        self._file_source.set_enabled(val)
        self._routing_matrix.update_source_state("media_player", active=val)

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
        self._sync_app_sources_to_matrix()

    @property
    def app_audio_volume(self) -> float:
        return self._app_source.volume

    def set_app_audio_volume(self, volume: float) -> None:
        self._app_source.set_volume(volume)

    def set_app_enabled(self, app_id: str, enabled: bool) -> None:
        self._app_source.set_app_enabled(app_id, enabled)
        self._sync_app_sources_to_matrix()

    def set_app_volume(self, app_id: str, volume: float) -> None:
        self._app_source.set_app_volume(app_id, volume)

    def get_app_status(self, app_id: str) -> dict[str, Any] | None:
        return self._app_source.get_app_status(app_id)

    def get_all_apps_status(self) -> dict[str, dict[str, Any]]:
        return self._app_source.get_all_apps_status()

    def reconcile_app_audio(self, running_apps: list[Any]) -> None:
        self._app_source.reconcile(running_apps)
        self._sync_app_sources_to_matrix()

    def get_app_audio_status(self) -> dict[str, Any]:
        return self._app_source.get_status()

    # ------------------------------------------------------------------
    # Media Player Forwarding Properties & Methods
    # ------------------------------------------------------------------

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

    def next_track(self) -> None:
        self._file_source.next_track()

    def previous_track(self) -> None:
        self._file_source.previous_track()

    def set_repeat_mode(self, mode: RepeatMode) -> None:
        self._file_source.set_repeat_mode(mode)

    def set_shuffle(self, enabled: bool) -> None:
        self._file_source.set_shuffle(enabled)

    # ------------------------------------------------------------------
    # Routing Query Delegation
    # ------------------------------------------------------------------

    def is_bus_targeted(self, bus_id: str) -> bool:
        """Lock-free check whether any routed source targets ``bus_id``."""
        return self._routing_matrix.is_bus_targeted(bus_id)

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
        val = bool(enabled)
        self._ducker.enabled = val
        self._routing_matrix.configure_ducking({"enabled": val})

    def set_ducking_threshold(self, threshold_db: float) -> None:
        val = float(threshold_db)
        self._ducker.set_threshold_db(val)
        self._routing_matrix.configure_ducking({"threshold_db": val})

    def set_ducking_attenuation(self, attenuation_db: float) -> None:
        val = float(attenuation_db)
        self._ducker.set_attenuation_db(val)
        self._routing_matrix.configure_ducking({"attenuation_db": val})

    def configure_ducking(self, settings: dict[str, Any]) -> None:
        self._ducker.configure(settings)
        self._routing_matrix.configure_ducking(settings)

    def reset_ducking(self, bus_id: str | None = None) -> None:
        if bus_id is None:
            self._ducker.reset()
        self._routing_matrix.reset_ducking(bus_id)

    # ------------------------------------------------------------------
    # Telemetry & Status API
    # ------------------------------------------------------------------

    def get_playback_status(self) -> dict[str, Any]:
        """Returns a snapshot of the playback state for GUI updates."""
        status = self._file_source.get_playback_status()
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
    def monitor_enabled(self) -> bool:
        return self._monitor.is_enabled if self._monitor is not None else False

    @property
    def monitor_volume(self) -> float:
        return self._monitor.volume if self._monitor is not None else 1.0

    def set_monitor_enabled(self, enabled: bool, device_index: int | None = None) -> None:
        val = bool(enabled)
        if self._monitor is not None:
            if val:
                self._monitor.enable(device_index)
            else:
                self._monitor.disable()
        self._routing_matrix.set_monitor_enabled(val)

    def set_monitor_volume(self, volume: float) -> None:
        if self._monitor is not None:
            self._monitor.volume = volume

    def set_monitor_device(self, device_index: int | None) -> None:
        if self._monitor is not None:
            self._monitor.set_device(device_index)

    def attach_monitor(self, config=None, device_manager=None) -> None:
        if self._monitor is None:
            try:
                from core.auxiliary.media_monitor import MediaMonitor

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
    # Producer Thread & Per-Source Frame Publishing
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

        now = time.monotonic()
        frame_dur = self._target_frame_samples / float(max(1, self._target_rate))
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

    def _publish_app_channel_frame(self, source_id: str, frame: np.ndarray) -> None:
        """Apply group app_audio Source Trim, sanitize, and publish one app frame."""
        vol = self._app_source.volume
        if vol != 1.0:
            np.multiply(frame, vol, out=frame)
        np.nan_to_num(frame, copy=False, nan=0.0, posinf=1.0, neginf=-1.0)
        self._routing_matrix.publish_source_frame(source_id, frame)

    def _render_into_ring(self) -> bool:
        """Pull active auxiliary sources and publish per-source frames into AudioRoutingMatrix."""
        file_active = (
            self._file_source.is_enabled
            and self._file_source.is_playing
            and not self._file_source.is_paused
            and bool(self._file_source.playlist)
        )
        app_active = self._app_source.is_enabled

        published_any = False

        # 1. Media Player source (with Source Trim & deferred epoch forwarding)
        if file_active:
            got_file = self._file_source.pull_frame(self._file_frame)
            new_track_origin = self._file_source.check_epoch_request()
            if new_track_origin is not None:
                self._routing_matrix.start_source_epoch("media_player", new_track_origin)
            if got_file:
                self._file_gain_ramp.apply(self._file_frame, self._file_source.volume)
                np.nan_to_num(self._file_frame, copy=False, nan=0.0, posinf=1.0, neginf=-1.0)
                self._routing_matrix.publish_source_frame("media_player", self._file_frame)
                published_any = True
            else:
                self._file_gain_ramp.reset(self._file_source.volume)
        elif self._file_source.is_seek_requested:
            new_track_origin = self._file_source.check_epoch_request()
            if new_track_origin is not None:
                self._routing_matrix.start_source_epoch("media_player", new_track_origin)

        # 2. App Audio sources (per-app channels with group Source Trim)
        if app_active and self._app_source.pull_channel_frames(self._publish_app_channel_frame, self._app_frame):
            published_any = True

        # 3. Local Monitor output via routing matrix
        if (
            self._monitor is not None
            and self._monitor.is_enabled
            and self._routing_matrix.render_monitor_frame(self._monitor_frame)
        ):
            self._monitor.push_frame(self._monitor_frame)
            published_any = True

        return published_any

    @property
    def watch_service(self) -> Any:
        """Expose injected SystemWatchService instance."""
        return self._watch_service

    # ------------------------------------------------------------------
    # Bus Registration & Tier-2 Real-Time Mixing
    # ------------------------------------------------------------------

    def register_bus(self, bus_id: str) -> None:
        """Register an output bus on the routing matrix."""
        name = bus_id
        if self._config is not None:
            with contextlib.suppress(KeyError, AttributeError, TypeError):
                cfg_name = self._config.get("buses", bus_id, "name")
                if isinstance(cfg_name, str) and cfg_name.strip():
                    name = cfg_name.strip()
        self._routing_matrix.register_bus(bus_id, name)

    def unregister_bus(self, bus_id: str) -> None:
        """Unregister an output bus from the routing matrix."""
        self._routing_matrix.unregister_bus(bus_id)

    def mix_into(
        self,
        output: np.ndarray,
        mono: bool,
        mic_frame: np.ndarray | None = None,
        bus_id: str | None = None,
    ) -> None:
        """Bus-local mixing from AudioRoutingMatrix into canonical frame in-place.

        Must only be called from Tier-2 audio thread for the specified bus.
        """
        if bus_id is None:
            return
        self._routing_matrix.mix_into_bus(bus_id, output, mono, mic_frame=mic_frame)

    # ------------------------------------------------------------------
    # Config Subscription Handler
    # ------------------------------------------------------------------

    def _matrix_handles_config(self) -> bool:
        return bool(
            getattr(self._routing_matrix, "_config_subscribed", False)
            and getattr(self._routing_matrix, "_config", None) is self._config
        )

    def _apply_config_change(self, path: str, value: Any) -> None:
        """Handle background_audio and bus lifecycle configuration updates."""
        if path == "background_audio.media_player.enabled":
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
        elif path == "background_audio.ducking":
            if isinstance(value, dict):
                self._ducker.configure(value)
                if not self._matrix_handles_config():
                    self._routing_matrix.configure_ducking(value)
        elif path == "background_audio.ducking.enabled":
            val_b = bool(value)
            self._ducker.enabled = val_b
            if not self._matrix_handles_config():
                self._routing_matrix.configure_ducking({"enabled": val_b})
        elif path == "background_audio.ducking.threshold_db":
            val = float(value)
            self._ducker.set_threshold_db(val)
            if not self._matrix_handles_config():
                self._routing_matrix.configure_ducking({"threshold_db": val})
        elif path == "background_audio.ducking.attenuation_db":
            val = float(value)
            self._ducker.set_attenuation_db(val)
            if not self._matrix_handles_config():
                self._routing_matrix.configure_ducking({"attenuation_db": val})
        elif path == "background_audio.ducking.attack_ms":
            val = float(value)
            self._ducker.set_attack_ms(val)
            if not self._matrix_handles_config():
                self._routing_matrix.configure_ducking({"attack_ms": val})
        elif path == "background_audio.ducking.hold_ms":
            val = float(value)
            self._ducker.set_hold_ms(val)
            if not self._matrix_handles_config():
                self._routing_matrix.configure_ducking({"hold_ms": val})
        elif path == "background_audio.ducking.release_ms":
            val = float(value)
            self._ducker.set_release_ms(val)
            if not self._matrix_handles_config():
                self._routing_matrix.configure_ducking({"release_ms": val})
        elif path == "bus.added" and isinstance(value, str):
            self.register_bus(value)
        elif path == "bus.deleted" and isinstance(value, str):
            self._routing_matrix.unregister_source(f"mic:{value}")
            self.unregister_bus(value)
        elif path.startswith("buses.") and path.endswith(".name"):
            parts = path.split(".")
            if len(parts) == 3:
                bus_name = str(value).strip() or parts[1]
                self._routing_matrix.register_bus(parts[1], bus_name)
                self._routing_matrix.update_source_state(f"mic:{parts[1]}", display_name=f"{bus_name} Mic")
        elif path == "" and isinstance(value, dict):
            buses = value.get("buses")
            if isinstance(buses, dict):
                current_ids = set(buses.keys())
                for existing_id in self._routing_matrix.list_buses():
                    if existing_id not in current_ids:
                        self._routing_matrix.unregister_source(f"mic:{existing_id}")
                        self._routing_matrix.unregister_bus(existing_id)
                for b_id, b_data in buses.items():
                    b_name = b_data.get("name", b_id) if isinstance(b_data, dict) else b_id
                    self._routing_matrix.register_bus(str(b_id), str(b_name))

            bg = value.get("background_audio")
            if isinstance(bg, dict):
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
                        self._sync_app_sources_to_matrix()
                if "monitor_volume" in bg:
                    self.set_monitor_volume(float(bg["monitor_volume"]))
                if "monitor_device_index" in bg:
                    self.set_monitor_device(bg["monitor_device_index"])
                if "monitor_enabled" in bg:
                    menabled = bool(bg["monitor_enabled"])
                    dev_idx = bg.get("monitor_device_index")
                    self.set_monitor_enabled(menabled, dev_idx)
                if "ducking" in bg and isinstance(bg["ducking"], dict):
                    self._ducker.configure(bg["ducking"])
                    if not self._matrix_handles_config():
                        self._routing_matrix.configure_ducking(bg["ducking"])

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
        self._routing_matrix.unsubscribe(self._on_routing_changed)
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
        if self._owns_routing_matrix:
            self._routing_matrix.close()
