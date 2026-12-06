"""Unit tests for core.routing.AudioRoutingMatrix (pure unittest + numpy, no PyQt6)."""

from __future__ import annotations

import threading
import time
import unittest
from typing import Any

import numpy as np

from core.routing import (
    MONITOR_DEST_ID,
    AudioRoutingMatrix,
    RouteCell,
    RoutingChangeEvent,
    SourceDescriptor,
    SourceKind,
)


class _StubConfig:
    """Minimal ConfigManager-compatible stub verifying read-only config defaults & zero persistence."""

    def __init__(self, data: dict[str, Any]) -> None:
        self._data = data
        self.set_calls: list[tuple[str, Any]] = []
        self._listeners: list[Any] = []

    def get(self, section: str, key: str | None = None, *extra: str) -> Any:
        node: Any = self._data[section]
        if key is not None:
            node = node[key]
        for part in extra:
            node = node[part]
        return node

    def set(self, path: str, value: Any) -> None:
        self.set_calls.append((path, value))

    def subscribe(self, cb: Any) -> None:
        self._listeners.append(cb)

    def unsubscribe(self, cb: Any) -> None:
        if cb in self._listeners:
            self._listeners.remove(cb)


def _prime_source(matrix: AudioRoutingMatrix, source_id: str, value: float, frames: int = 8, frame_samples: int = 480) -> None:
    """Publish enough constant frames so Catmull-Rom RingReader reaches nominal lag without underrun."""
    block = np.full((frame_samples, 2), value, dtype=np.float32)
    for _ in range(frames):
        matrix.publish_source_frame(source_id, block)


class TestAudioRoutingMatrix(unittest.TestCase):
    """Verify multi-bus routing, cross-bus mic isolation, monitor rendering, ducking, and concurrency."""

    def setUp(self) -> None:
        self.frame_samples = 480
        self.matrix = AudioRoutingMatrix(
            target_rate=48000,
            channels=2,
            frame_samples=self.frame_samples,
            default_cell=RouteCell(enabled=False, volume=1.0, ducking=True),
            default_mic_self_cell=RouteCell(enabled=True, volume=1.0, ducking=False),
            volume_min=0.0,
            volume_max=2.0,
            volume_step=0.05,
        )
        self.matrix.register_bus("bus_1", "Primary Bus")
        self.matrix.register_bus("bus_2", "Stream Bus")

    def tearDown(self) -> None:
        self.matrix.close()

    def test_config_injection_defaults_and_session_only_state(self) -> None:
        cfg = _StubConfig(
            {
                "audio": {"target_rate": 48000, "frame_ms": 10},
                "routing_matrix": {
                    "default_cell": {"enabled": False, "volume": 0.85, "ducking": False},
                    "default_mic_self_cell": {"enabled": True, "volume": 0.9},
                    "volume_min": 0.1,
                    "volume_max": 1.5,
                    "volume_step": 0.02,
                },
            }
        )
        rm = AudioRoutingMatrix(config=cfg, channels=2)
        try:
            rm.register_bus("bus_1", "Primary")
            rm.register_source(SourceDescriptor("mic:bus_1", SourceKind.MICROPHONE, "Mic 1", bus_id="bus_1"))
            rm.register_source(SourceDescriptor("media_player", SourceKind.MEDIA_PLAYER, "Media Player"))

            self.assertEqual(rm.volume_min, 0.1)
            self.assertEqual(rm.volume_max, 1.5)
            self.assertEqual(rm.volume_step, 0.02)
            self.assertEqual(rm.get_cell("media_player", "bus_1"), RouteCell(enabled=False, volume=0.85, ducking=False))
            self.assertEqual(rm.get_self_mic_cell("bus_1"), RouteCell(enabled=True, volume=0.9, ducking=False))

            # Clamping and session-only mutation (never writes to config)
            clamped = rm.set_cell("media_player", "bus_1", enabled=True, volume=9.9)
            self.assertAlmostEqual(clamped.volume, 1.5, places=5)
            self.assertEqual(cfg.set_calls, [])
        finally:
            rm.close()

    def test_independent_multi_bus_routing_and_send_volumes(self) -> None:
        self.matrix.register_source(SourceDescriptor("media_player", SourceKind.MEDIA_PLAYER, "Media Player"))
        self.matrix.register_source(SourceDescriptor("app:spotify", SourceKind.APPLICATION, "Spotify"))

        # Media player -> bus_1 at 0.5, bus_2 at 1.5; Spotify -> bus_2 only at 0.25
        self.matrix.set_cell("media_player", "bus_1", enabled=True, volume=0.5, ducking=False)
        self.matrix.set_cell("media_player", "bus_2", enabled=True, volume=1.5, ducking=False)
        self.matrix.set_cell("app:spotify", "bus_2", enabled=True, volume=0.25, ducking=False)

        _prime_source(self.matrix, "media_player", 0.2, frames=8, frame_samples=self.frame_samples)
        _prime_source(self.matrix, "app:spotify", 0.4, frames=8, frame_samples=self.frame_samples)

        out_bus1 = np.zeros((self.frame_samples, 2), dtype=np.float32)
        out_bus2 = np.zeros((self.frame_samples, 2), dtype=np.float32)

        # Frame 1 ramps smoothly from 0.0 -> target; Frame 2 reaches steady-state
        self.matrix.mix_into_bus("bus_1", out_bus1, mono=False)
        self.matrix.mix_into_bus("bus_2", out_bus2, mono=False)
        out_bus1.fill(0.0)
        out_bus2.fill(0.0)
        self.matrix.mix_into_bus("bus_1", out_bus1, mono=False)
        self.matrix.mix_into_bus("bus_2", out_bus2, mono=False)

        # bus_1: 0.2 * 0.5 = 0.10
        self.assertAlmostEqual(float(np.mean(out_bus1)), 0.10, places=3)
        # bus_2: 0.2 * 1.5 + 0.4 * 0.25 = 0.30 + 0.10 = 0.40
        self.assertAlmostEqual(float(np.mean(out_bus2)), 0.40, places=3)

        # Adjusting bus_1 volume does not affect bus_2
        self.matrix.set_cell("media_player", "bus_1", volume=1.0)
        _prime_source(self.matrix, "media_player", 0.2, frames=2, frame_samples=self.frame_samples)
        _prime_source(self.matrix, "app:spotify", 0.4, frames=2, frame_samples=self.frame_samples)

        out_bus1.fill(0.0)
        out_bus2.fill(0.0)
        self.matrix.mix_into_bus("bus_1", out_bus1, mono=False)
        self.matrix.mix_into_bus("bus_2", out_bus2, mono=False)
        # Second frame after ramp completes:
        out_bus1.fill(0.0)
        out_bus2.fill(0.0)
        self.matrix.mix_into_bus("bus_1", out_bus1, mono=False)
        self.matrix.mix_into_bus("bus_2", out_bus2, mono=False)

        self.assertAlmostEqual(float(np.mean(out_bus1)), 0.20, places=3)
        self.assertAlmostEqual(float(np.mean(out_bus2)), 0.40, places=3)

    def test_cross_bus_mic_routing_without_self_ring_feedback(self) -> None:
        self.matrix.register_source(SourceDescriptor("mic:bus_1", SourceKind.MICROPHONE, "Primary Mic", bus_id="bus_1"))
        self.matrix.register_source(SourceDescriptor("mic:bus_2", SourceKind.MICROPHONE, "Stream Mic", bus_id="bus_2"))

        # Self-mic cell is enabled by default, but must NEVER be mixed via bus_1's ring plan
        self.assertTrue(self.matrix.get_self_mic_cell("bus_1").enabled)
        self.assertFalse(self.matrix.has_external_routes("mic:bus_1"))
        self.assertTrue(self.matrix.is_source_routed_anywhere("mic:bus_1"))
        self.assertFalse(self.matrix.is_bus_targeted("bus_1"))

        # Route mic:bus_1 to bus_2 at 0.75
        self.matrix.set_cell("mic:bus_1", "bus_2", enabled=True, volume=0.75, ducking=False)
        self.assertTrue(self.matrix.has_external_routes("mic:bus_1"))
        self.assertTrue(self.matrix.is_bus_targeted("bus_2"))
        self.assertFalse(self.matrix.is_bus_targeted("bus_1"))

        # Publish mono 1D frames from mic:bus_1
        mono_mic = np.full((self.frame_samples,), 0.4, dtype=np.float32)
        for _ in range(8):
            self.matrix.publish_source_frame("mic:bus_1", mono_mic)

        # Mixing bus_1 must NOT feed mic:bus_1 back into bus_1
        out_bus1 = np.zeros((self.frame_samples, 2), dtype=np.float32)
        self.matrix.mix_into_bus("bus_1", out_bus1, mono=False)
        self.assertAlmostEqual(float(np.max(np.abs(out_bus1))), 0.0, places=6)

        # Mixing bus_2 MUST receive mic:bus_1 at 0.4 * 0.75 = 0.30 (after 1-frame smooth ramp)
        out_bus2 = np.zeros((self.frame_samples, 2), dtype=np.float32)
        self.matrix.mix_into_bus("bus_2", out_bus2, mono=False)
        out_bus2.fill(0.0)
        self.matrix.mix_into_bus("bus_2", out_bus2, mono=False)
        self.assertAlmostEqual(float(np.mean(out_bus2)), 0.30, places=3)

        # Self-mic cell updates work independently
        self.matrix.set_cell("mic:bus_1", "bus_1", enabled=False, volume=0.5)
        self.assertEqual(self.matrix.get_self_mic_cell("bus_1"), RouteCell(enabled=False, volume=0.5, ducking=False))
        self.matrix.reset_cell("mic:bus_1", "bus_1")
        self.assertEqual(self.matrix.get_self_mic_cell("bus_1"), RouteCell(enabled=True, volume=1.0, ducking=False))

    def test_routing_query_helpers(self) -> None:
        self.matrix.register_source(SourceDescriptor("mic:bus_1", SourceKind.MICROPHONE, "Mic 1", bus_id="bus_1"))
        self.matrix.register_source(SourceDescriptor("media_player", SourceKind.MEDIA_PLAYER, "Media"))

        self.assertFalse(self.matrix.is_source_routed_anywhere("media_player"))
        self.assertFalse(self.matrix.has_external_routes("mic:bus_1"))

        # Route mic:bus_1 to monitor -> external route only when monitor_enabled is True
        self.matrix.set_cell("mic:bus_1", MONITOR_DEST_ID, enabled=True, volume=1.0)
        self.assertFalse(self.matrix.has_external_routes("mic:bus_1"))
        self.matrix.set_monitor_enabled(True)
        self.assertTrue(self.matrix.has_external_routes("mic:bus_1"))

        # Disable self-mic and monitor -> not routed anywhere
        self.matrix.set_cell("mic:bus_1", "bus_1", enabled=False)
        self.matrix.set_cell("mic:bus_1", MONITOR_DEST_ID, enabled=False)
        self.assertFalse(self.matrix.has_external_routes("mic:bus_1"))
        self.assertFalse(self.matrix.is_source_routed_anywhere("mic:bus_1"))

        # Deactivating a source makes queries return False
        self.matrix.set_cell("media_player", "bus_1", enabled=True, volume=1.0)
        self.assertTrue(self.matrix.is_source_routed_anywhere("media_player"))
        self.assertTrue(self.matrix.is_bus_targeted("bus_1"))
        self.matrix.update_source_state("media_player", active=False)
        self.assertFalse(self.matrix.is_source_routed_anywhere("media_player"))
        self.assertFalse(self.matrix.is_bus_targeted("bus_1"))

    def test_render_monitor_frame(self) -> None:
        self.matrix.register_source(SourceDescriptor("media_player", SourceKind.MEDIA_PLAYER, "Media"))
        self.matrix.register_source(SourceDescriptor("app:game", SourceKind.APPLICATION, "Game"))

        out_mon = np.full((self.frame_samples, 2), 0.99, dtype=np.float32)
        self.assertFalse(self.matrix.render_monitor_frame(out_mon))
        self.assertAlmostEqual(float(np.max(np.abs(out_mon))), 0.0, places=6)

        self.matrix.set_monitor_enabled(True)
        self.matrix.set_cell("media_player", MONITOR_DEST_ID, enabled=True, volume=0.5)
        self.matrix.set_cell("app:game", MONITOR_DEST_ID, enabled=True, volume=0.25)

        _prime_source(self.matrix, "media_player", 0.4, frames=8, frame_samples=self.frame_samples)
        _prime_source(self.matrix, "app:game", 0.8, frames=8, frame_samples=self.frame_samples)

        # Frame 1 ramps smoothly from 0.0; Frame 2 reaches steady-state
        self.assertTrue(self.matrix.render_monitor_frame(out_mon))
        self.assertTrue(self.matrix.render_monitor_frame(out_mon))
        # 0.4 * 0.5 + 0.8 * 0.25 = 0.20 + 0.20 = 0.40
        self.assertAlmostEqual(float(np.mean(out_mon)), 0.40, places=3)

    def test_bus_registration_and_unregistration_cleanup(self) -> None:
        events: list[RoutingChangeEvent] = []
        self.matrix.subscribe(events.append)

        self.matrix.register_source(SourceDescriptor("mic:bus_1", SourceKind.MICROPHONE, "Mic 1", bus_id="bus_1"))
        self.matrix.register_source(SourceDescriptor("media_player", SourceKind.MEDIA_PLAYER, "Media"))
        self.matrix.set_cell("mic:bus_1", "bus_2", enabled=True, volume=0.6)
        self.matrix.set_cell("media_player", "bus_2", enabled=True, volume=0.8)

        self.assertTrue(self.matrix.has_external_routes("mic:bus_1"))
        self.assertTrue(self.matrix.is_source_routed_anywhere("media_player"))
        self.assertEqual(self.matrix.list_buses(), ["bus_1", "bus_2"])

        self.matrix.unregister_bus("bus_2")

        self.assertEqual(self.matrix.list_buses(), ["bus_1"])
        self.assertFalse(self.matrix.has_external_routes("mic:bus_1"))
        self.assertFalse(self.matrix.is_source_routed_anywhere("media_player"))
        self.assertFalse(self.matrix.is_bus_targeted("bus_2"))

        # Mixing into unregistered bus is a safe no-op
        out = np.zeros((self.frame_samples, 2), dtype=np.float32)
        self.matrix.mix_into_bus("bus_2", out, mono=False)
        self.assertAlmostEqual(float(np.max(np.abs(out))), 0.0, places=6)

        # Re-registering bus_2 starts with clean default cells (old overrides were purged)
        self.matrix.register_bus("bus_2", "Stream Bus")
        self.assertFalse(self.matrix.get_cell("media_player", "bus_2").enabled)
        self.assertTrue(any(ev.kind == "bus_removed" and ev.dest_id == "bus_2" for ev in events))

    def test_ducking_isolation_per_cell_and_per_bus(self) -> None:
        self.matrix.configure_ducking(
            {
                "enabled": True,
                "threshold_db": -30.0,
                "attenuation_db": 12.0,  # ~0.2512 gain
                "attack_ms": 1.0,
                "hold_ms": 200.0,
                "release_ms": 200.0,
            }
        )
        self.matrix.register_source(SourceDescriptor("media_player", SourceKind.MEDIA_PLAYER, "Media"))
        self.matrix.register_source(SourceDescriptor("app:discord", SourceKind.APPLICATION, "Discord"))

        # On bus_1: media_player has ducking=True, app:discord has ducking=False
        self.matrix.set_cell("media_player", "bus_1", enabled=True, volume=1.0, ducking=True)
        self.matrix.set_cell("app:discord", "bus_1", enabled=True, volume=1.0, ducking=False)
        # On bus_2: media_player has ducking=True (no mic speech on bus_2 -> should NOT duck)
        self.matrix.set_cell("media_player", "bus_2", enabled=True, volume=1.0, ducking=True)

        _prime_source(self.matrix, "media_player", 0.5, frames=12, frame_samples=self.frame_samples)
        _prime_source(self.matrix, "app:discord", 0.5, frames=12, frame_samples=self.frame_samples)

        loud_mic = np.full((self.frame_samples,), 0.5, dtype=np.float32)  # -6 dBFS >> -30 dBFS
        silent_mic = np.zeros((self.frame_samples,), dtype=np.float32)

        out_bus1 = np.zeros((self.frame_samples, 2), dtype=np.float32)
        out_bus2 = np.zeros((self.frame_samples, 2), dtype=np.float32)

        # Process 4 frames so attack envelope & GainRamp settle cleanly
        for _ in range(4):
            self.matrix.publish_source_frame("media_player", np.full((self.frame_samples, 2), 0.5, dtype=np.float32))
            self.matrix.publish_source_frame("app:discord", np.full((self.frame_samples, 2), 0.5, dtype=np.float32))
            out_bus1.fill(0.0)
            out_bus2.fill(0.0)
            self.matrix.mix_into_bus("bus_1", out_bus1, mono=False, mic_frame=loud_mic)
            self.matrix.mix_into_bus("bus_2", out_bus2, mono=False, mic_frame=silent_mic)

        expected_duck_gain = 10.0 ** (-12.0 / 20.0)
        # bus_1: media (0.5 * duck_gain) + discord (0.5 * 1.0)
        expected_bus1 = 0.5 * expected_duck_gain + 0.5
        self.assertAlmostEqual(float(np.mean(out_bus1)), expected_bus1, places=2)

        # bus_2: silent mic -> media stays full 0.5
        self.assertAlmostEqual(float(np.mean(out_bus2)), 0.50, places=2)

        # reset_ducking(bus_1) resets bus_1's ducker without raising
        self.matrix.reset_ducking("bus_1")
        self.matrix.reset_ducking()

    def test_concurrent_thread_safe_mutations_and_tier2_mixing(self) -> None:
        self.matrix.register_source(SourceDescriptor("media_player", SourceKind.MEDIA_PLAYER, "Media"))
        self.matrix.register_source(SourceDescriptor("app:browser", SourceKind.APPLICATION, "Browser"))
        self.matrix.register_source(SourceDescriptor("mic:bus_1", SourceKind.MICROPHONE, "Mic 1", bus_id="bus_1"))

        stop_event = threading.Event()
        errors: list[BaseException] = []

        def producer_worker() -> None:
            try:
                block = np.full((self.frame_samples, 2), 0.1, dtype=np.float32)
                while not stop_event.is_set():
                    self.matrix.publish_source_frame("media_player", block)
                    self.matrix.publish_source_frame("app:browser", block)
                    self.matrix.publish_source_frame("mic:bus_1", block)
                    time.sleep(0.001)
            except BaseException as exc:
                errors.append(exc)

        def consumer_worker() -> None:
            try:
                out_b1 = np.zeros((self.frame_samples, 2), dtype=np.float32)
                out_b2 = np.zeros((self.frame_samples, 2), dtype=np.float32)
                out_mon = np.zeros((self.frame_samples, 2), dtype=np.float32)
                mic = np.full((self.frame_samples,), 0.2, dtype=np.float32)
                while not stop_event.is_set():
                    out_b1.fill(0.0)
                    out_b2.fill(0.0)
                    self.matrix.mix_into_bus("bus_1", out_b1, mono=False, mic_frame=mic)
                    self.matrix.mix_into_bus("bus_2", out_b2, mono=True, mic_frame=mic)
                    self.matrix.render_monitor_frame(out_mon)
                    _ = self.matrix.get_self_mic_cell("bus_1")
            except BaseException as exc:
                errors.append(exc)

        def mutator_worker() -> None:
            try:
                for i in range(60):
                    enabled = (i % 2) == 0
                    vol = 0.2 + (i % 10) * 0.15
                    self.matrix.set_cell("media_player", "bus_1", enabled=enabled, volume=vol, ducking=not enabled)
                    self.matrix.set_cell("app:browser", "bus_2", enabled=not enabled, volume=vol)
                    self.matrix.set_cell("mic:bus_1", "bus_2", enabled=enabled, volume=0.5)
                    self.matrix.set_cell("media_player", MONITOR_DEST_ID, enabled=enabled, volume=vol)
                    if i == 25:
                        self.matrix.start_source_epoch("media_player", track_origin=i)
                    if i == 40:
                        self.matrix.reset_cell("media_player", "bus_1")
                    time.sleep(0.002)
            except BaseException as exc:
                errors.append(exc)

        threads = [
            threading.Thread(target=producer_worker, daemon=True),
            threading.Thread(target=consumer_worker, daemon=True),
            threading.Thread(target=mutator_worker, daemon=True),
        ]
        for t in threads:
            t.start()

        threads[2].join(timeout=5.0)
        stop_event.set()
        threads[0].join(timeout=2.0)
        threads[1].join(timeout=2.0)

        self.assertEqual(errors, [])

    def test_monitor_enabled_gating_preserves_cells_and_notifies(self) -> None:
        events: list[RoutingChangeEvent] = []
        self.matrix.subscribe(events.append)
        self.matrix.register_source(SourceDescriptor("app:spotify", SourceKind.APPLICATION, "Spotify"))
        self.matrix.set_cell("app:spotify", MONITOR_DEST_ID, enabled=True, volume=0.75)

        # Monitor defaults to disabled: cells are saved, but routing queries and monitor render are gated off
        self.assertFalse(self.matrix.monitor_enabled)
        self.assertFalse(self.matrix.is_source_routed_anywhere("app:spotify"))
        self.assertFalse(self.matrix.has_external_routes("app:spotify"))

        _prime_source(self.matrix, "app:spotify", 0.4, frames=8, frame_samples=self.frame_samples)
        out_mon = np.zeros((self.frame_samples, 2), dtype=np.float32)
        self.assertFalse(self.matrix.render_monitor_frame(out_mon))

        # Enabling monitor restores saved cells without re-setting them and emits cell_changed for MONITOR_DEST_ID
        events.clear()
        self.matrix.set_monitor_enabled(True)
        self.assertTrue(self.matrix.monitor_enabled)
        self.assertTrue(self.matrix.is_source_routed_anywhere("app:spotify"))
        self.assertTrue(self.matrix.has_external_routes("app:spotify"))
        self.assertTrue(any(ev.kind == "cell_changed" and ev.dest_id == MONITOR_DEST_ID for ev in events))

        # Frame 1 ramps from 0.0 -> 0.75; Frame 2 reaches steady-state 0.4 * 0.75 = 0.30
        self.assertTrue(self.matrix.render_monitor_frame(out_mon))
        self.assertTrue(self.matrix.render_monitor_frame(out_mon))
        self.assertAlmostEqual(float(np.mean(out_mon)), 0.30, places=3)

        # Disabling monitor again gates off routing queries while preserving the saved cell
        events.clear()
        self.matrix.set_monitor_enabled(False)
        self.assertFalse(self.matrix.is_source_routed_anywhere("app:spotify"))
        self.assertFalse(self.matrix.has_external_routes("app:spotify"))
        self.assertTrue(self.matrix.get_cell("app:spotify", MONITOR_DEST_ID).enabled)
        self.assertAlmostEqual(self.matrix.get_cell("app:spotify", MONITOR_DEST_ID).volume, 0.75, places=5)
        self.assertTrue(any(ev.kind == "cell_changed" and ev.dest_id == MONITOR_DEST_ID for ev in events))

    def test_foreign_mic_triggers_sidechain_ducking(self) -> None:
        self.matrix.configure_ducking(
            {
                "enabled": True,
                "threshold_db": -30.0,
                "attenuation_db": 12.0,
                "attack_ms": 1.0,
                "hold_ms": 200.0,
                "release_ms": 200.0,
            }
        )
        self.matrix.register_source(SourceDescriptor("mic:bus_1", SourceKind.MICROPHONE, "Mic 1", bus_id="bus_1"))
        self.matrix.register_source(SourceDescriptor("media_player", SourceKind.MEDIA_PLAYER, "Media"))

        # Route foreign mic:bus_1 at 0.0 volume and duckable media_player to bus_2:
        # zero-volume foreign mic must NOT trigger ducking
        self.matrix.set_cell("mic:bus_1", "bus_2", enabled=True, volume=0.0, ducking=False)
        self.matrix.set_cell("media_player", "bus_2", enabled=True, volume=1.0, ducking=True)

        _prime_source(self.matrix, "mic:bus_1", 0.5, frames=10, frame_samples=self.frame_samples)
        _prime_source(self.matrix, "media_player", 0.5, frames=10, frame_samples=self.frame_samples)

        silent_self_mic = np.zeros((self.frame_samples,), dtype=np.float32)
        out_bus2 = np.zeros((self.frame_samples, 2), dtype=np.float32)

        for _ in range(4):
            self.matrix.publish_source_frame("mic:bus_1", np.full((self.frame_samples, 2), 0.5, dtype=np.float32))
            self.matrix.publish_source_frame("media_player", np.full((self.frame_samples, 2), 0.5, dtype=np.float32))
            out_bus2.fill(0.0)
            self.matrix.mix_into_bus("bus_2", out_bus2, mono=False, mic_frame=silent_self_mic)

        self.assertAlmostEqual(float(np.mean(out_bus2)), 0.5, places=2)

        # Now raise foreign mic send volume to 0.5: sidechain triggers ducking on media_player
        # while foreign mic itself is NOT ducked (contributes 0.5 * 0.5 = 0.25)
        self.matrix.set_cell("mic:bus_1", "bus_2", enabled=True, volume=0.5, ducking=False)
        for _ in range(4):
            self.matrix.publish_source_frame("mic:bus_1", np.full((self.frame_samples, 2), 0.5, dtype=np.float32))
            self.matrix.publish_source_frame("media_player", np.full((self.frame_samples, 2), 0.5, dtype=np.float32))
            out_bus2.fill(0.0)
            self.matrix.mix_into_bus("bus_2", out_bus2, mono=False, mic_frame=silent_self_mic)

        expected_duck_gain = 10.0 ** (-12.0 / 20.0)
        self.assertAlmostEqual(float(np.mean(out_bus2)), 0.25 + 0.5 * expected_duck_gain, places=2)

    def test_smooth_gain_ramp_starts_at_zero_on_route_enable(self) -> None:
        self.matrix.register_source(SourceDescriptor("media_player", SourceKind.MEDIA_PLAYER, "Media"))
        self.matrix.set_cell("media_player", "bus_1", enabled=True, volume=1.0, ducking=False)
        _prime_source(self.matrix, "media_player", 0.5, frames=8, frame_samples=self.frame_samples)

        out = np.zeros((self.frame_samples, 2), dtype=np.float32)
        self.matrix.mix_into_bus("bus_1", out, mono=False)

        # Frame 1 ramps linearly from 0.0 -> 0.5 (no hard step/click at sample 0)
        self.assertAlmostEqual(float(out[0, 0]), 0.0, places=5)
        self.assertAlmostEqual(float(out[-1, 0]), 0.5, places=3)
        self.assertAlmostEqual(float(np.mean(out)), 0.25, places=2)

        # Frame 2 is full steady-state 0.5
        out.fill(0.0)
        self.matrix.mix_into_bus("bus_1", out, mono=False)
        self.assertAlmostEqual(float(out[0, 0]), 0.5, places=3)
        self.assertAlmostEqual(float(np.mean(out)), 0.5, places=3)

    def test_mic_inactive_preserves_routing_cells(self) -> None:
        self.matrix.register_source(SourceDescriptor("mic:bus_1", SourceKind.MICROPHONE, "Mic 1", bus_id="bus_1"))
        self.matrix.set_cell("mic:bus_1", "bus_1", enabled=True, volume=0.8)
        self.matrix.set_cell("mic:bus_1", "bus_2", enabled=True, volume=0.6)

        self.assertTrue(self.matrix.has_external_routes("mic:bus_1"))

        # Deactivating mic stops external routing without wiping cells
        self.matrix.update_source_state("mic:bus_1", active=False)
        self.assertFalse(self.matrix.has_external_routes("mic:bus_1"))
        self.assertFalse(self.matrix.is_source_routed_anywhere("mic:bus_1"))
        self.assertEqual(self.matrix.get_cell("mic:bus_1", "bus_2"), RouteCell(enabled=True, volume=0.6, ducking=False))
        self.assertEqual(self.matrix.get_self_mic_cell("bus_1"), RouteCell(enabled=True, volume=0.8, ducking=False))

        # Reactivating mic restores active taps with preserved volumes
        self.matrix.update_source_state("mic:bus_1", active=True)
        self.assertTrue(self.matrix.has_external_routes("mic:bus_1"))
        self.assertTrue(self.matrix.is_bus_targeted("bus_2"))
        self.assertEqual(self.matrix.get_cell("mic:bus_1", "bus_2"), RouteCell(enabled=True, volume=0.6, ducking=False))

    def test_foreign_mic_never_self_ducks_and_zero_volume_does_not_duck(self):
        self.matrix.register_bus("bus_2", "Bus 2")
        self.matrix.register_source(SourceDescriptor("mic:bus_1", SourceKind.MICROPHONE, "Mic 1", bus_id="bus_1"))
        self.matrix.register_source(SourceDescriptor("app:music", SourceKind.APPLICATION, "Music"))
        self.matrix.configure_ducking({"enabled": True, "threshold_db": -35.0, "attenuation_db": 18.0, "attack_ms": 1.0, "hold_ms": 200.0, "release_ms": 200.0})

        # Foreign mic cannot be set to ducking=True
        cell = self.matrix.set_cell("mic:bus_1", "bus_2", enabled=True, volume=1.0, ducking=True)
        self.assertFalse(cell.ducking)
        self.matrix.set_cell("app:music", "bus_2", enabled=True, volume=1.0, ducking=True)

        n = self.matrix.frame_samples
        loud_mic = np.full((n, 2), 0.5, dtype=np.float32)
        music = np.full((n, 2), 0.2, dtype=np.float32)
        for _ in range(10):
            self.matrix.publish_source_frame("mic:bus_1", loud_mic)
            self.matrix.publish_source_frame("app:music", music)

        # First, test zero-volume foreign mic does NOT trigger ducking on app:music
        self.matrix.set_cell("mic:bus_1", "bus_2", enabled=True, volume=0.0)
        out_zero = np.zeros((n, 2), dtype=np.float32)
        for _ in range(3):
            self.matrix.publish_source_frame("mic:bus_1", loud_mic)
            self.matrix.publish_source_frame("app:music", music)
            out_zero.fill(0.0)
            self.matrix.mix_into_bus("bus_2", out_zero, mono=False, mic_frame=None)
        # app:music should be un-ducked (~0.2)
        self.assertGreater(float(np.mean(np.abs(out_zero))), 0.18)

        # Now raise foreign mic volume to 1.0: app:music ducks, mic:bus_1 does NOT duck itself
        self.matrix.set_cell("mic:bus_1", "bus_2", enabled=True, volume=1.0)
        out_loud = np.zeros((n, 2), dtype=np.float32)
        for _ in range(5):
            self.matrix.publish_source_frame("mic:bus_1", loud_mic)
            self.matrix.publish_source_frame("app:music", music)
            out_loud.fill(0.0)
            self.matrix.mix_into_bus("bus_2", out_loud, mono=False, mic_frame=None)
        # Foreign mic contributes 0.5 un-ducked; total >= 0.5
        self.assertGreaterEqual(float(np.mean(out_loud)), 0.48)

    def test_ring_reader_partial_read_matches_requested_count(self):
        from core.broadcast_ring import BroadcastRing, RingReader

        ring = BroadcastRing(capacity_frames=1024, channels=2)
        data = np.arange(1, 201, dtype=np.float32)[:, None] * np.ones((1, 2), dtype=np.float32)
        ring.write(data)
        reader = RingReader(frame_samples=64, channels=2)
        out = np.full((64, 2), -99.0, dtype=np.float32)
        reader.read(ring, start_pos=10.0, step=1.0, out=out, n=16)
        self.assertTrue(np.allclose(out[:16], data[10:26], atol=1e-4))
        self.assertTrue(np.all(out[16:] == -99.0))


if __name__ == "__main__":
    unittest.main()
