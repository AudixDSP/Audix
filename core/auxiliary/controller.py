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
from core.auxiliary.file_source import FileAudioSource, PlaylistItem, RepeatMode
from core.routing import AudioRoutingMatrix, RoutingChangeEvent, SourceDescriptor, SourceKind
from utils.constants import CANONICAL_FRAME_MS, CANONICAL_SAMPLE_RATE
from utils.gain_ramp import GainRamp
from utils.logger import get_logger

_PRODUCER_POLL_S = 0.005


def _normalize_bus_name(raw_name: Any, bus_id: str) -> str:
    """Return stripped non-empty display name for a bus, falling back to ``bus_id``."""
    if raw_name is None:
        return bus_id
    return str(raw_name).strip() or bus_id


class BackgroundAudioController:
    """Multi-source auxiliary background audio controller and real-time publisher."""

    def __init__(
        self,
        target_rate: int = CANONICAL_SAMPLE_RATE,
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
            resolved_frame_ms = int(cfg_ms) if isinstance(cfg_ms, (int, float)) else CANONICAL_FRAME_MS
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
            channels=self._channels,
            frame_samples=self._target_frame_samples,
        )

        if config is not None:
            mp_cfg = config.get("background_audio", "media_player")
            self._file_source.set_enabled(bool(mp_cfg["enabled"]))
            self._file_source.set_volume(float(mp_cfg["volume"]))

            app_cfg = config.get("background_audio", "app_audio")
            self._app_source.set_volume(float(app_cfg["volume"]))
            if bool(app_cfg["enabled"]):
                self._app_source.set_enabled(True)

            if not self._owns_routing_matrix and not self._routing_matrix.is_config_synced:
                ducking_cfg = config.get("background_audio", "ducking")
                self._routing_matrix.configure_ducking(
                    {
                        "enabled": bool(ducking_cfg["enabled"]),
                        "threshold_db": float(ducking_cfg["threshold_db"]),
                        "attenuation_db": float(ducking_cfg["attenuation_db"]),
                        "attack_ms": float(ducking_cfg["attack_ms"]),
                        "hold_ms": float(ducking_cfg["hold_ms"]),
                        "release_ms": float(ducking_cfg["release_ms"]),
                    }
                )
                with contextlib.suppress(KeyError, AttributeError, TypeError):
                    self._routing_matrix.set_monitor_enabled(bool(config.get("background_audio", "monitor_enabled")))

            # Register configured buses on the routing matrix
            with contextlib.suppress(KeyError, AttributeError, TypeError):
                buses_cfg = config.get("buses")
                if isinstance(buses_cfg, dict):
                    for b_id, b_data in buses_cfg.items():
                        bus_key = str(b_id)
                        raw_name = b_data.get("name", bus_key) if isinstance(b_data, dict) else bus_key
                        self._routing_matrix.register_bus(bus_key, _normalize_bus_name(raw_name, bus_key))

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
                target_rate=self._target_rate,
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
    def app_audio_enabled(self) -> bool:
        return self._app_source.is_enabled

    def set_app_audio_enabled(self, enabled: bool) -> None:
        self._app_source.set_enabled(enabled)
        self._sync_app_sources_to_matrix()

    def set_app_enabled(self, app_id: str, enabled: bool) -> None:
        self._app_source.set_app_enabled(app_id, enabled)
        self._sync_app_sources_to_matrix()

    def set_app_volume(self, app_id: str, volume: float) -> None:
        self._app_source.set_app_volume(app_id, volume)

    def get_app_status(self, app_id: str) -> dict[str, Any] | None:
        return self._app_source.get_app_status(app_id)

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

    def play(self, index: int | None = None) -> None:
        self._file_source.play(index)

    def pause(self) -> None:
        self._file_source.pause()

    def resume(self) -> None:
        self._file_source.resume()

    def toggle_play_pause(self) -> None:
        self._file_source.toggle_play_pause()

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

    def reset_ducking(self, bus_id: str | None = None) -> None:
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
            if self._file_source.check_epoch_request() is not None:
                self._routing_matrix.start_source_epoch("media_player")
            if got_file:
                self._file_gain_ramp.apply(self._file_frame, self._file_source.volume)
                np.nan_to_num(self._file_frame, copy=False, nan=0.0, posinf=1.0, neginf=-1.0)
                self._routing_matrix.publish_source_frame("media_player", self._file_frame)
                published_any = True
            else:
                self._file_gain_ramp.reset(self._file_source.volume)
        elif self._file_source.is_seek_requested and self._file_source.check_epoch_request() is not None:
            self._routing_matrix.start_source_epoch("media_player")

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
        raw_name: Any = None
        if self._config is not None:
            with contextlib.suppress(KeyError, AttributeError, TypeError):
                raw_name = self._config.get("buses", bus_id, "name")
        self._routing_matrix.register_bus(bus_id, _normalize_bus_name(raw_name, bus_id))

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

    def _apply_background_audio_setting(
        self,
        key: str,
        value: Any,
        *,
        monitor_device_index: Any = None,
    ) -> None:
        if key == "media_player.enabled":
            val = bool(value)
            self._file_source.set_enabled(val)
            self._routing_matrix.update_source_state("media_player", active=val)
        elif key == "media_player.volume":
            self._file_source.set_volume(float(value))
        elif key == "app_audio.enabled":
            self.set_app_audio_enabled(bool(value))
        elif key == "app_audio.volume":
            self._app_source.set_volume(float(value))
        elif key == "monitor_volume":
            self.set_monitor_volume(float(value))
        elif key == "monitor_device_index":
            self.set_monitor_device(value)
        elif key == "monitor_enabled":
            if bool(value):
                self.set_monitor_enabled(True, monitor_device_index)
            else:
                self.set_monitor_enabled(False)

    def _apply_config_change(self, path: str, value: Any) -> None:
        """Handle background_audio and bus lifecycle configuration updates."""
        if path.startswith("background_audio."):
            sub = path[len("background_audio.") :]
            dev_idx = (
                self._config.get("background_audio", "monitor_device_index")
                if sub == "monitor_enabled" and self._config is not None
                else None
            )
            self._apply_background_audio_setting(sub, value, monitor_device_index=dev_idx)
        elif path == "bus.added" and isinstance(value, str):
            self.register_bus(value)
        elif path == "bus.deleted" and isinstance(value, str):
            self._routing_matrix.unregister_source(f"mic:{value}")
            self.unregister_bus(value)
        elif path.startswith("buses.") and path.endswith(".name"):
            parts = path.split(".")
            if len(parts) == 3:
                bus_name = _normalize_bus_name(value, parts[1])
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
                    bus_key = str(b_id)
                    raw_name = b_data.get("name", bus_key) if isinstance(b_data, dict) else bus_key
                    b_name = _normalize_bus_name(raw_name, bus_key)
                    self._routing_matrix.register_bus(bus_key, b_name)
                    self._routing_matrix.update_source_state(f"mic:{bus_key}", display_name=f"{b_name} Mic")

            bg = value.get("background_audio")
            if isinstance(bg, dict):
                for section in ("media_player", "app_audio"):
                    sec_cfg = bg.get(section)
                    if isinstance(sec_cfg, dict):
                        for field in ("enabled", "volume"):
                            if field in sec_cfg:
                                self._apply_background_audio_setting(f"{section}.{field}", sec_cfg[field])
                for key in ("monitor_volume", "monitor_device_index", "monitor_enabled"):
                    if key in bg:
                        self._apply_background_audio_setting(
                            key,
                            bg[key],
                            monitor_device_index=bg.get("monitor_device_index"),
                        )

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
