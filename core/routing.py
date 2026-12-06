"""Session-only Per-Source x Per-Bus real-time audio routing matrix.

Manages per-source BroadcastRing buffers, Copy-On-Write per-destination execution plans,
Catmull-Rom fractional readers with proportional drift control, per-cell GainRamps,
and bus-local sidechain ducking without Tier-2 locks or steady-state heap allocations.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

import numpy as np

from core.auxiliary.ducking import DuckingProcessor
from core.broadcast_ring import BroadcastRing, RingReader
from utils.gain_ramp import GainRamp
from utils.logger import get_logger

MONITOR_DEST_ID: str = "monitor"

_DEFAULT_RING_SECONDS: float = 2.0
_TARGET_LAG_FRAMES: int = 6  # 6 x 480 samples = 60 ms at 48 kHz
_MAX_LAG_FRAMES: int = 30
_DRIFT_KP: float = 4e-6  # step adjustment per sample of lag error
_DRIFT_MAX_ADJ: float = 0.002


class SourceKind(StrEnum):
    """Category of an audio source registered in the routing matrix."""

    MICROPHONE = "microphone"
    MEDIA_PLAYER = "media_player"
    APPLICATION = "application"


@dataclass(frozen=True)
class SourceDescriptor:
    """Immutable metadata describing a routable audio source."""

    source_id: str
    kind: SourceKind
    display_name: str
    subtitle: str = ""
    bus_id: str | None = None
    active: bool = True


@dataclass(frozen=True)
class RouteCell:
    """Immutable routing state for one (source_id, dest_id) crosspoint."""

    enabled: bool
    volume: float
    ducking: bool = True


@dataclass(frozen=True)
class RoutingChangeEvent:
    """Lightweight notification emitted to UI/control subscribers on matrix changes."""

    kind: str
    source_id: str | None = None
    dest_id: str | None = None


@dataclass
class _SourceRingEntry:
    """Per-source BroadcastRing plus pre-allocated scratch buffer for channel adaptation."""

    ring: BroadcastRing
    publish_scratch: np.ndarray


@dataclass
class _RouteTap:
    """Pre-allocated Tier-2 consumer state for one active (source_id -> dest_id) route."""

    source_id: str
    ring: BroadcastRing
    reader: RingReader
    gain_ramp: GainRamp
    frame: np.ndarray
    mono_scratch: np.ndarray
    target_volume: float
    ducking: bool
    is_microphone: bool = False
    frame_ready: bool = False
    read_pos: float = 0.0
    step: float = 1.0
    epoch_seen: object = None
    underruns: int = 0
    resyncs: int = 0


@dataclass(frozen=True)
class _DestPlan:
    """Immutable Copy-On-Write execution plan for one destination (bus or monitor)."""

    dest_id: str
    taps: tuple[_RouteTap, ...]
    ducker: DuckingProcessor | None = None
    sidechain_scratch: np.ndarray | None = None


def _read_config_section(config: Any, section: str) -> dict[str, Any]:
    """Read a config section dict safely from ConfigManager or ConfigBridge."""
    if config is None:
        return {}
    try:
        raw = config.get(section)
    except KeyError:
        return {}
    return raw if isinstance(raw, dict) else {}


def _parse_cell_dict(raw: Any, fallback: RouteCell) -> RouteCell:
    if not isinstance(raw, dict):
        return fallback
    enabled = bool(raw.get("enabled", fallback.enabled))
    try:
        volume = float(raw.get("volume", fallback.volume))
    except (TypeError, ValueError):
        volume = fallback.volume
    ducking = bool(raw.get("ducking", fallback.ducking))
    return RouteCell(enabled=enabled, volume=volume, ducking=ducking)


class AudioRoutingMatrix:
    """Lock-free, zero-allocation Tier-2 routing matrix with session-only in-memory state.

    All dynamic per-source/per-bus routes live exclusively in RAM for the current session
    and are never persisted to ``config.json``. Defaults and slider bounds are injected
    via ``config`` (``routing_matrix.*`` keys) or explicit constructor arguments.
    """

    def __init__(
        self,
        *,
        target_rate: int | None = None,
        channels: int = 2,
        frame_samples: int | None = None,
        config: Any = None,
        default_cell: RouteCell | None = None,
        default_mic_self_cell: RouteCell | None = None,
        volume_min: float | None = None,
        volume_max: float | None = None,
        volume_step: float | None = None,
        ring_seconds: float = _DEFAULT_RING_SECONDS,
        monitor_enabled: bool | None = None,
    ) -> None:
        self._logger = get_logger(__name__)
        self._config = config
        self._channels = max(1, int(channels))

        audio_cfg = _read_config_section(config, "audio")
        if target_rate is None:
            raw_rate = audio_cfg.get("target_rate", 48000)
            self._target_rate = max(8000, int(raw_rate))
        else:
            self._target_rate = max(8000, int(target_rate))

        if frame_samples is None:
            raw_frame_ms = audio_cfg.get("frame_ms", 10)
            frame_ms = float(raw_frame_ms) if isinstance(raw_frame_ms, (int, float)) else 10.0
            self._frame_samples = max(1, int(round(self._target_rate * (frame_ms / 1000.0))))
        else:
            self._frame_samples = max(1, int(frame_samples))

        self._ring_capacity = max(self._frame_samples * 8, int(round(self._target_rate * max(0.2, float(ring_seconds)))))

        # Resolve defaults & bounds from config["routing_matrix"] or explicit injection
        rm_cfg = _read_config_section(config, "routing_matrix")
        bg_cfg = _read_config_section(config, "background_audio")

        self._volume_min = float(
            volume_min
            if volume_min is not None
            else rm_cfg.get("volume_min", 0.0)
        )
        self._volume_max = float(
            volume_max
            if volume_max is not None
            else rm_cfg.get("volume_max", 2.0)
        )
        if self._volume_max < self._volume_min:
            self._volume_max = self._volume_min

        self._volume_step = max(
            1e-4,
            float(
                volume_step
                if volume_step is not None
                else rm_cfg.get("volume_step", 0.01)
            ),
        )

        fallback_cell = RouteCell(enabled=False, volume=self._clamp_volume(1.0), ducking=True)
        resolved_default_cell = default_cell if default_cell is not None else _parse_cell_dict(rm_cfg.get("default_cell"), fallback_cell)
        self._default_cell = RouteCell(
            enabled=bool(resolved_default_cell.enabled),
            volume=self._clamp_volume(resolved_default_cell.volume),
            ducking=bool(resolved_default_cell.ducking),
        )

        fallback_mic_self = RouteCell(enabled=True, volume=self._clamp_volume(1.0), ducking=False)
        resolved_mic_self = default_mic_self_cell if default_mic_self_cell is not None else _parse_cell_dict(rm_cfg.get("default_mic_self_cell"), fallback_mic_self)
        self._default_mic_self_cell = RouteCell(
            enabled=bool(resolved_mic_self.enabled),
            volume=self._clamp_volume(resolved_mic_self.volume),
            ducking=False,
        )

        # Bus-local ducking parameters template (synchronized from background_audio.ducking)
        raw_duck_cfg = bg_cfg.get("ducking")
        duck_cfg: dict[str, Any] = raw_duck_cfg if isinstance(raw_duck_cfg, dict) else {}
        self._ducking_settings: dict[str, Any] = {
            "enabled": bool(duck_cfg.get("enabled", False)),
            "threshold_db": float(duck_cfg.get("threshold_db", -35.0)),
            "attenuation_db": float(duck_cfg.get("attenuation_db", 12.0)),
            "attack_ms": float(duck_cfg.get("attack_ms", 25.0)),
            "hold_ms": float(duck_cfg.get("hold_ms", 400.0)),
            "release_ms": float(duck_cfg.get("release_ms", 500.0)),
        }

        # Control-plane mutex (NEVER acquired on Tier-2 audio methods)
        self._lock = threading.RLock()

        # Local Monitor active gating state (default from background_audio.monitor_enabled, else False)
        self._monitor_enabled: bool = bool(
            monitor_enabled if monitor_enabled is not None else bg_cfg.get("monitor_enabled", False)
        )

        # Control-plane mutable state
        self._sources: dict[str, SourceDescriptor] = {}
        self._buses: dict[str, str] = {}
        self._bus_duckers: dict[str, DuckingProcessor] = {}
        self._bus_sidechain_scratches: dict[str, np.ndarray] = {}
        self._cells: dict[tuple[str, str], RouteCell] = {}
        self._subscribers: list[Callable[[RoutingChangeEvent], None]] = []

        # Copy-On-Write immutable/atomic snapshots consumed lock-free by Tier-2
        self._ring_entries: dict[str, _SourceRingEntry] = {}
        self._dest_plans: dict[str, _DestPlan] = {
            MONITOR_DEST_ID: _DestPlan(dest_id=MONITOR_DEST_ID, taps=(), ducker=None),
        }
        self._external_routed_sources: frozenset[str] = frozenset()
        self._self_mic_cells: dict[str, RouteCell] = {}

        self._config_subscribed = False
        if self._config is not None:
            self._config.subscribe(self._on_config_changed)
            self._config_subscribed = True

    # ------------------------------------------------------------------
    # Properties & Bounds
    # ------------------------------------------------------------------

    @property
    def target_rate(self) -> int:
        return self._target_rate

    @property
    def channels(self) -> int:
        return self._channels

    @property
    def frame_samples(self) -> int:
        return self._frame_samples

    @property
    def volume_min(self) -> float:
        return self._volume_min

    @property
    def volume_max(self) -> float:
        return self._volume_max

    @property
    def volume_step(self) -> float:
        return self._volume_step

    @property
    def default_cell(self) -> RouteCell:
        return self._default_cell

    @property
    def is_config_synced(self) -> bool:
        """Whether this routing matrix is subscribed to live config updates."""
        return self._config_subscribed

    @property
    def default_mic_self_cell(self) -> RouteCell:
        return self._default_mic_self_cell

    @property
    def monitor_enabled(self) -> bool:
        return self._monitor_enabled

    def set_monitor_enabled(self, enabled: bool) -> None:
        """Enable or disable Local Monitor output without clearing saved monitor cells."""
        val = bool(enabled)
        with self._lock:
            if self._monitor_enabled == val:
                return
            self._monitor_enabled = val
            self._rebuild_dest_plan_locked(MONITOR_DEST_ID)
        self._notify(RoutingChangeEvent(kind="cell_changed", dest_id=MONITOR_DEST_ID))

    def _clamp_volume(self, volume: float) -> float:
        return max(self._volume_min, min(self._volume_max, float(volume)))

    # ------------------------------------------------------------------
    # Lifecycle & Subscriptions
    # ------------------------------------------------------------------

    def close(self) -> None:
        """Unsubscribe from ConfigManager and clear listeners."""
        if self._config_subscribed and self._config is not None:
            self._config_subscribed = False
            self._config.unsubscribe(self._on_config_changed)
        with self._lock:
            self._subscribers.clear()

    def subscribe(self, callback: Callable[[RoutingChangeEvent], None]) -> None:
        """Register a thread-safe change listener."""
        with self._lock:
            if callback not in self._subscribers:
                self._subscribers.append(callback)

    def unsubscribe(self, callback: Callable[[RoutingChangeEvent], None]) -> None:
        """Remove a previously registered change listener."""
        with self._lock:
            if callback in self._subscribers:
                self._subscribers.remove(callback)

    def _notify(self, event: RoutingChangeEvent) -> None:
        with self._lock:
            callbacks = tuple(self._subscribers)
        for cb in callbacks:
            try:
                cb(event)
            except Exception as exc:
                self._logger.debug("RoutingMatrix subscriber error: %s", exc)

    # ------------------------------------------------------------------
    # Ducking Configuration
    # ------------------------------------------------------------------

    def configure_ducking(self, settings: dict[str, Any]) -> None:
        """Update ducking parameters on all bus-local DuckingProcessor instances."""
        with self._lock:
            for key in ("enabled", "threshold_db", "attenuation_db", "attack_ms", "hold_ms", "release_ms"):
                if key in settings:
                    self._ducking_settings[key] = bool(settings[key]) if key == "enabled" else float(settings[key])
            for ducker in self._bus_duckers.values():
                ducker.configure(self._ducking_settings)

    def reset_ducking(self, bus_id: str | None = None) -> None:
        """Reset bus-local DuckingProcessor state lock-free for one bus or all buses."""
        if bus_id is not None:
            plan = self._dest_plans.get(bus_id)
            if plan is not None and plan.ducker is not None:
                plan.ducker.reset()
            return
        for plan in self._dest_plans.values():
            if plan.ducker is not None:
                plan.ducker.reset()

    def _on_config_changed(self, path: str, value: Any) -> None:
        if path == "background_audio.monitor_enabled":
            self.set_monitor_enabled(bool(value))
        elif path == "background_audio.ducking" and isinstance(value, dict):
            self.configure_ducking(value)
        elif path.startswith("background_audio.ducking."):
            key = path.split(".")[-1]
            self.configure_ducking({key: value})
        elif path == "" and isinstance(value, dict):
            bg = value.get("background_audio")
            if isinstance(bg, dict):
                if "monitor_enabled" in bg:
                    self.set_monitor_enabled(bool(bg["monitor_enabled"]))
                if "ducking" in bg and isinstance(bg["ducking"], dict):
                    self.configure_ducking(bg["ducking"])

    # ------------------------------------------------------------------
    # Source & Bus Registration
    # ------------------------------------------------------------------

    def _ensure_ring_locked(self, source_id: str) -> _SourceRingEntry:
        entry = self._ring_entries.get(source_id)
        if entry is not None:
            return entry
        entry = _SourceRingEntry(
            ring=BroadcastRing(self._ring_capacity, self._channels),
            publish_scratch=np.zeros((self._frame_samples, self._channels), dtype=np.float32),
        )
        new_entries = dict(self._ring_entries)
        new_entries[source_id] = entry
        self._ring_entries = new_entries
        return entry

    def register_source(self, descriptor: SourceDescriptor) -> None:
        """Register or update an audio source and lazily create its BroadcastRing."""
        with self._lock:
            existed = descriptor.source_id in self._sources
            self._sources[descriptor.source_id] = descriptor
            self._ensure_ring_locked(descriptor.source_id)
            self._rebuild_all_plans_locked()
            self._rebuild_self_mic_cells_locked()
        self._notify(
            RoutingChangeEvent(
                kind="source_updated" if existed else "source_added",
                source_id=descriptor.source_id,
            )
        )

    def unregister_source(self, source_id: str) -> None:
        """Unregister an audio source and remove all session routes originating from it."""
        with self._lock:
            if source_id not in self._sources:
                return
            self._sources.pop(source_id, None)
            stale_keys = [k for k in self._cells if k[0] == source_id]
            for key in stale_keys:
                self._cells.pop(key, None)
            if source_id in self._ring_entries:
                new_entries = dict(self._ring_entries)
                new_entries.pop(source_id, None)
                self._ring_entries = new_entries
            self._rebuild_all_plans_locked()
            self._rebuild_self_mic_cells_locked()
        self._notify(RoutingChangeEvent(kind="source_removed", source_id=source_id))

    def update_source_state(
        self,
        source_id: str,
        *,
        display_name: str | None = None,
        subtitle: str | None = None,
        active: bool | None = None,
        bus_id: str | None = None,
    ) -> SourceDescriptor | None:
        """Update metadata or active state for a registered source."""
        with self._lock:
            current = self._sources.get(source_id)
            if current is None:
                return None
            updated = SourceDescriptor(
                source_id=current.source_id,
                kind=current.kind,
                display_name=current.display_name if display_name is None else display_name,
                subtitle=current.subtitle if subtitle is None else subtitle,
                bus_id=current.bus_id if bus_id is None else bus_id,
                active=current.active if active is None else bool(active),
            )
            if updated == current:
                return current
            self._sources[source_id] = updated
            if updated.active != current.active or updated.bus_id != current.bus_id:
                self._rebuild_all_plans_locked()
                self._rebuild_self_mic_cells_locked()
        self._notify(RoutingChangeEvent(kind="source_updated", source_id=source_id))
        return updated

    def list_sources(self, kind: SourceKind | None = None) -> list[SourceDescriptor]:
        """Return a snapshot list of registered sources, optionally filtered by kind."""
        with self._lock:
            if kind is None:
                return list(self._sources.values())
            return [src for src in self._sources.values() if src.kind == kind]

    def get_source(self, source_id: str) -> SourceDescriptor | None:
        """Return the descriptor for ``source_id``, or ``None`` if unregistered."""
        with self._lock:
            return self._sources.get(source_id)

    def register_bus(self, bus_id: str, name: str = "") -> None:
        """Register an output bus destination with its own bus-local DuckingProcessor."""
        with self._lock:
            existed = bus_id in self._buses
            self._buses[bus_id] = name or self._buses.get(bus_id, bus_id)
            if bus_id not in self._bus_duckers:
                self._bus_duckers[bus_id] = DuckingProcessor(
                    sample_rate=self._target_rate,
                    frame_samples=self._frame_samples,
                    enabled=bool(self._ducking_settings["enabled"]),
                    threshold_db=float(self._ducking_settings["threshold_db"]),
                    attenuation_db=float(self._ducking_settings["attenuation_db"]),
                    attack_ms=float(self._ducking_settings["attack_ms"]),
                    hold_ms=float(self._ducking_settings["hold_ms"]),
                    release_ms=float(self._ducking_settings["release_ms"]),
                )
            if bus_id not in self._bus_sidechain_scratches:
                self._bus_sidechain_scratches[bus_id] = np.zeros((self._frame_samples,), dtype=np.float32)
            self._rebuild_dest_plan_locked(bus_id)
            self._rebuild_self_mic_cells_locked()
        self._notify(RoutingChangeEvent(kind="bus_updated" if existed else "bus_added", dest_id=bus_id))

    def unregister_bus(self, bus_id: str) -> None:
        """Unregister an output bus and purge all session routes targeting it."""
        with self._lock:
            if bus_id not in self._buses:
                return
            self._buses.pop(bus_id, None)
            self._bus_duckers.pop(bus_id, None)
            self._bus_sidechain_scratches.pop(bus_id, None)
            stale_keys = [k for k in self._cells if k[1] == bus_id]
            for key in stale_keys:
                self._cells.pop(key, None)
            if bus_id in self._dest_plans:
                new_plans = dict(self._dest_plans)
                new_plans.pop(bus_id, None)
                self._dest_plans = new_plans
                self._refresh_external_routed_sources_locked()
            self._rebuild_self_mic_cells_locked()
        self._notify(RoutingChangeEvent(kind="bus_removed", dest_id=bus_id))

    def list_buses(self) -> list[str]:
        """Return ordered list of registered output bus IDs."""
        with self._lock:
            return list(self._buses.keys())

    def get_bus_name(self, bus_id: str) -> str:
        """Return the display name for a registered bus ID."""
        with self._lock:
            return self._buses.get(bus_id, bus_id)

    # ------------------------------------------------------------------
    # Crosspoint Cell Operations (Session-Only In-Memory)
    # ------------------------------------------------------------------

    def _is_microphone_source_locked(self, source_id: str) -> bool:
        src = self._sources.get(source_id)
        return src is not None and src.kind == SourceKind.MICROPHONE

    def _is_self_mic_pair_locked(self, source_id: str, dest_id: str) -> bool:
        src = self._sources.get(source_id)
        return src is not None and src.kind == SourceKind.MICROPHONE and src.bus_id is not None and src.bus_id == dest_id

    def _default_cell_for_locked(self, source_id: str, dest_id: str) -> RouteCell:
        if self._is_self_mic_pair_locked(source_id, dest_id):
            return self._default_mic_self_cell
        if self._is_microphone_source_locked(source_id):
            return RouteCell(
                enabled=self._default_cell.enabled,
                volume=self._default_cell.volume,
                ducking=False,
            )
        return self._default_cell

    def _get_cell_locked(self, source_id: str, dest_id: str) -> RouteCell:
        cell = self._cells.get((source_id, dest_id))
        if cell is not None:
            return cell
        return self._default_cell_for_locked(source_id, dest_id)

    def get_cell(self, source_id: str, dest_id: str) -> RouteCell:
        """Return the effective RouteCell for (source_id, dest_id)."""
        with self._lock:
            return self._get_cell_locked(source_id, dest_id)

    def set_cell(
        self,
        source_id: str,
        dest_id: str,
        *,
        enabled: bool | None = None,
        volume: float | None = None,
        ducking: bool | None = None,
    ) -> RouteCell:
        """Update one crosspoint cell in memory and publish COW plan updates."""
        with self._lock:
            current = self._get_cell_locked(source_id, dest_id)
            is_self_mic = self._is_self_mic_pair_locked(source_id, dest_id)
            is_mic = self._is_microphone_source_locked(source_id)
            next_enabled = current.enabled if enabled is None else bool(enabled)
            next_volume = current.volume if volume is None else self._clamp_volume(volume)
            next_ducking = (
                False
                if is_mic or dest_id == MONITOR_DEST_ID
                else (current.ducking if ducking is None else bool(ducking))
            )

            updated = RouteCell(enabled=next_enabled, volume=next_volume, ducking=next_ducking)
            if updated == current and (source_id, dest_id) in self._cells:
                return updated

            self._cells[(source_id, dest_id)] = updated
            if is_self_mic:
                self._rebuild_self_mic_cells_locked()
            elif dest_id == MONITOR_DEST_ID or dest_id in self._buses:
                self._rebuild_dest_plan_locked(dest_id)
        self._notify(RoutingChangeEvent(kind="cell_changed", source_id=source_id, dest_id=dest_id))
        return updated

    def reset_cell(self, source_id: str, dest_id: str) -> RouteCell:
        """Reset a crosspoint cell back to its configured default."""
        with self._lock:
            self._cells.pop((source_id, dest_id), None)
            default = self._default_cell_for_locked(source_id, dest_id)
            if self._is_self_mic_pair_locked(source_id, dest_id):
                self._rebuild_self_mic_cells_locked()
            elif dest_id == MONITOR_DEST_ID or dest_id in self._buses:
                self._rebuild_dest_plan_locked(dest_id)
        self._notify(RoutingChangeEvent(kind="cell_changed", source_id=source_id, dest_id=dest_id))
        return default

    # ------------------------------------------------------------------
    # Routing Queries
    # ------------------------------------------------------------------

    def is_source_routed_anywhere(self, source_id: str) -> bool:
        """Return True if ``source_id`` is enabled on any registered bus or Local Monitor."""
        with self._lock:
            src = self._sources.get(source_id)
            if src is None or not src.active:
                return False
            for bus_id in self._buses:
                if self._get_cell_locked(source_id, bus_id).enabled:
                    return True
            return self._monitor_enabled and self._get_cell_locked(source_id, MONITOR_DEST_ID).enabled

    def has_external_routes(self, source_id: str) -> bool:
        """Lock-free Tier-2 check whether a source is routed to any destination other than its own bus_id."""
        return source_id in self._external_routed_sources

    def is_bus_targeted(self, bus_id: str) -> bool:
        """Return True when any auxiliary or foreign-mic source is routed to ``bus_id``."""
        plan = self._dest_plans.get(bus_id)
        return plan is not None and len(plan.taps) > 0

    def get_self_mic_cell(self, bus_id: str) -> RouteCell:
        """Lock-free Tier-2 lookup of a bus's direct in-place self-mic RouteCell."""
        return self._self_mic_cells.get(bus_id, self._default_mic_self_cell)

    # ------------------------------------------------------------------
    # Copy-On-Write Plan Construction (Control Thread Only)
    # ------------------------------------------------------------------

    def _rebuild_self_mic_cells_locked(self) -> None:
        new_self: dict[str, RouteCell] = {}
        for bus_id in self._buses:
            cell = self._default_mic_self_cell
            for src in self._sources.values():
                if src.kind == SourceKind.MICROPHONE and src.bus_id == bus_id:
                    cell = self._get_cell_locked(src.source_id, bus_id)
                    break
            new_self[bus_id] = cell
        self._self_mic_cells = new_self

    def _refresh_external_routed_sources_locked(self) -> None:
        routed: set[str] = set()
        for plan in self._dest_plans.values():
            for tap in plan.taps:
                routed.add(tap.source_id)
        self._external_routed_sources = frozenset(routed)

    def _rebuild_all_plans_locked(self) -> None:
        dest_ids = list(self._buses.keys()) + [MONITOR_DEST_ID]
        new_plans: dict[str, _DestPlan] = {}
        for dest_id in dest_ids:
            new_plans[dest_id] = self._build_dest_plan_locked(dest_id)
        self._dest_plans = new_plans
        self._refresh_external_routed_sources_locked()

    def _rebuild_dest_plan_locked(self, dest_id: str) -> None:
        new_plans = dict(self._dest_plans)
        new_plans[dest_id] = self._build_dest_plan_locked(dest_id)
        self._dest_plans = new_plans
        self._refresh_external_routed_sources_locked()

    def _build_dest_plan_locked(self, dest_id: str) -> _DestPlan:
        if dest_id == MONITOR_DEST_ID and not self._monitor_enabled:
            return _DestPlan(dest_id=MONITOR_DEST_ID, taps=(), ducker=None, sidechain_scratch=None)

        old_plan = self._dest_plans.get(dest_id)
        existing_taps: dict[str, _RouteTap] = {tap.source_id: tap for tap in old_plan.taps} if old_plan is not None else {}

        taps: list[_RouteTap] = []
        for src in self._sources.values():
            if not src.active:
                continue
            # Self-mic routes are applied directly in-place via get_self_mic_cell() to prevent feedback
            if src.kind == SourceKind.MICROPHONE and src.bus_id == dest_id:
                continue
            cell = self._get_cell_locked(src.source_id, dest_id)
            if not cell.enabled:
                continue

            entry = self._ensure_ring_locked(src.source_id)
            is_mic = src.kind == SourceKind.MICROPHONE
            tap_ducking = cell.ducking and dest_id != MONITOR_DEST_ID and not is_mic
            tap = existing_taps.get(src.source_id)
            if tap is not None and tap.ring is entry.ring:
                # Preserve reader cursor & GainRamp state for glitch-free volume/ducking edits
                tap.target_volume = cell.volume
                tap.ducking = tap_ducking
                tap.is_microphone = is_mic
            else:
                tap = _RouteTap(
                    source_id=src.source_id,
                    ring=entry.ring,
                    reader=RingReader(self._frame_samples, self._channels),
                    gain_ramp=GainRamp(self._frame_samples, initial_gain=0.0),
                    frame=np.zeros((self._frame_samples, self._channels), dtype=np.float32),
                    mono_scratch=np.empty((self._frame_samples,), dtype=np.float32),
                    target_volume=cell.volume,
                    ducking=tap_ducking,
                    is_microphone=is_mic,
                )
            taps.append(tap)

        ducker = None if dest_id == MONITOR_DEST_ID else self._bus_duckers.get(dest_id)
        sidechain_scratch = None if dest_id == MONITOR_DEST_ID else self._bus_sidechain_scratches.get(dest_id)
        return _DestPlan(dest_id=dest_id, taps=tuple(taps), ducker=ducker, sidechain_scratch=sidechain_scratch)

    # ------------------------------------------------------------------
    # Tier-2 Real-Time Audio API (Lock-Free, Zero Steady-State Allocation)
    # ------------------------------------------------------------------

    def publish_source_frame(self, source_id: str, frame: np.ndarray) -> None:
        """Write an unscaled canonical audio frame into ``source_id``'s BroadcastRing."""
        n = frame.shape[0]
        if n == 0:
            return
        entry = self._ring_entries.get(source_id)
        if entry is None:
            with self._lock:
                entry = self._ensure_ring_locked(source_id)

        ring = entry.ring
        ch = ring.channels
        if frame.ndim == 2 and frame.shape[1] == ch:
            ring.write(frame)
            return

        # Channel-adapt into pre-allocated scratch without heap allocation
        take = min(n, entry.publish_scratch.shape[0])
        scratch = entry.publish_scratch[:take]
        if frame.ndim == 1:
            for c in range(ch):
                np.copyto(scratch[:, c], frame[:take])
        elif frame.shape[1] == 1:
            for c in range(ch):
                np.copyto(scratch[:, c], frame[:take, 0])
        elif ch == 1:
            np.mean(frame[:take], axis=1, out=scratch[:, 0])
        else:
            for c in range(ch):
                src_c = c if c < frame.shape[1] else 0
                np.copyto(scratch[:, c], frame[:take, src_c])
        ring.write(scratch)

    def start_source_epoch(self, source_id: str, track_origin: int = 0) -> None:
        """Start a new continuous timeline epoch on ``source_id``'s BroadcastRing."""
        entry = self._ring_entries.get(source_id)
        if entry is None:
            with self._lock:
                entry = self._ensure_ring_locked(source_id)
        entry.ring.start_new_epoch(track_origin)

    def _read_tap_frame(self, tap: _RouteTap, n: int) -> bool:
        """Read ``n`` interpolated samples from ``tap.ring`` into ``tap.frame`` with drift control."""
        ring = tap.ring
        epoch = ring.epoch
        write_pos = ring.write_pos
        frame_samples = self._frame_samples

        if epoch is not tap.epoch_seen:
            tap.epoch_seen = epoch
            tap.read_pos = float(max(epoch.base_pos + 1, write_pos - _TARGET_LAG_FRAMES * frame_samples))
            tap.step = 1.0

        lag = write_pos - tap.read_pos
        if lag < n * tap.step + 4:
            tap.underruns += 1
            return False

        if lag > _MAX_LAG_FRAMES * frame_samples or lag > ring.capacity - 2 * frame_samples:
            tap.read_pos = float(write_pos - _TARGET_LAG_FRAMES * frame_samples)
            tap.resyncs += 1
            lag = write_pos - tap.read_pos

        err = (lag - n) - _TARGET_LAG_FRAMES * frame_samples
        adj = max(-_DRIFT_MAX_ADJ, min(_DRIFT_MAX_ADJ, _DRIFT_KP * err))
        tap.step = 1.0 + adj

        tap.reader.read(ring, tap.read_pos, tap.step, tap.frame, n=n)
        tap.read_pos += tap.step * n
        return True

    @staticmethod
    def _accumulate_frame(
        tap: _RouteTap,
        output: np.ndarray,
        n: int,
        mono: bool,
    ) -> None:
        """Sum ``tap.frame[:n]`` in-place into ``output[:n]`` with zero allocations."""
        src = tap.frame[:n]
        if output.ndim == 1:
            if src.shape[1] > 1:
                scratch = tap.mono_scratch[:n]
                np.mean(src, axis=1, out=scratch)
                np.add(output[:n], scratch, out=output[:n])
            else:
                np.add(output[:n], src[:, 0], out=output[:n])
            return

        if mono:
            if src.shape[1] > 1:
                scratch = tap.mono_scratch[:n]
                np.mean(src, axis=1, out=scratch)
                for ch in range(output.shape[1]):
                    np.add(output[:n, ch], scratch, out=output[:n, ch])
            else:
                for ch in range(output.shape[1]):
                    np.add(output[:n, ch], src[:, 0], out=output[:n, ch])
            return

        for ch in range(output.shape[1]):
            src_ch = ch if ch < src.shape[1] else 0
            np.add(output[:n, ch], src[:, src_ch], out=output[:n, ch])

    def mix_into_bus(
        self,
        bus_id: str,
        output: np.ndarray,
        mono: bool,
        mic_frame: np.ndarray | None = None,
    ) -> None:
        """Mix all routed auxiliary and foreign-mic sources into ``output`` in-place.

        Lock-free and zero-allocation in steady state. Self-mic frames are intentionally
        excluded from ``_DestPlan`` to prevent ring feedback; callers apply the bus's
        own mic gain directly using ``get_self_mic_cell(bus_id)``.
        """
        plan = self._dest_plans.get(bus_id)
        if plan is None or not plan.taps:
            return

        n = min(output.shape[0], self._frame_samples)
        if n <= 0:
            return

        any_ducking = False
        any_foreign_mic_ready = False
        for tap in plan.taps:
            ready = self._read_tap_frame(tap, n)
            tap.frame_ready = ready
            if ready:
                if tap.ducking:
                    any_ducking = True
                if tap.is_microphone:
                    any_foreign_mic_ready = True

        duck_end = 1.0
        ducker = plan.ducker
        if ducker is not None and any_ducking:
            sidechain: np.ndarray | None = mic_frame
            if any_foreign_mic_ready and plan.sidechain_scratch is not None:
                sc = plan.sidechain_scratch[:n]
                if mic_frame is not None and mic_frame.size > 0:
                    m_n = min(n, mic_frame.shape[0])
                    if m_n < n:
                        sc.fill(0.0)
                    if mic_frame.ndim == 1:
                        np.copyto(sc[:m_n], mic_frame[:m_n])
                    elif mic_frame.shape[1] == 1:
                        np.copyto(sc[:m_n], mic_frame[:m_n, 0])
                    else:
                        np.mean(mic_frame[:m_n], axis=1, out=sc[:m_n])
                else:
                    sc.fill(0.0)

                for tap in plan.taps:
                    if tap.frame_ready and tap.is_microphone:
                        vol = tap.target_volume
                        if vol <= 0.0:
                            continue
                        src = tap.frame[:n]
                        if src.shape[1] > 1:
                            np.mean(src, axis=1, out=tap.mono_scratch[:n])
                            if vol != 1.0:
                                np.multiply(tap.mono_scratch[:n], vol, out=tap.mono_scratch[:n])
                            np.add(sc, tap.mono_scratch[:n], out=sc)
                        elif vol != 1.0:
                            np.multiply(src[:, 0], vol, out=tap.mono_scratch[:n])
                            np.add(sc, tap.mono_scratch[:n], out=sc)
                        else:
                            np.add(sc, src[:, 0], out=sc)
                sidechain = sc
            _, duck_end = ducker.process_frame(sidechain, n)

        for tap in plan.taps:
            if not tap.frame_ready:
                continue
            effective_gain = tap.target_volume * (duck_end if tap.ducking else 1.0)
            tap.gain_ramp.apply(tap.frame[:n], effective_gain)
            self._accumulate_frame(tap, output, n, mono)

    def render_monitor_frame(self, out_frame: np.ndarray) -> bool:
        """Mix all sources routed to ``MONITOR_DEST_ID`` into pre-allocated ``out_frame``.

        Returns ``True`` if at least one routed source contributed samples to ``out_frame``.
        """
        out_frame.fill(0.0)
        plan = self._dest_plans.get(MONITOR_DEST_ID)
        if plan is None or not plan.taps:
            return False

        n = min(out_frame.shape[0], self._frame_samples)
        if n <= 0:
            return False

        mono = out_frame.ndim == 1
        mixed_any = False
        for tap in plan.taps:
            if not self._read_tap_frame(tap, n):
                continue
            tap.gain_ramp.apply(tap.frame[:n], tap.target_volume)
            self._accumulate_frame(tap, out_frame, n, mono)
            mixed_any = True
        return mixed_any
