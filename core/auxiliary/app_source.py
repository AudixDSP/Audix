"""Live Application Audio (WASAPI Process Loopback) source for Audix.

Captures audio from multiple running applications simultaneously with independent volume
and on/off controls per application.
Uses proc-tap (C++ WASAPI backend on Windows 10 2004+ / Windows 11) for process tree loopback capture
and pycaw + psutil for enumerating active audio sessions.
All proc-tap imports are strictly contained inside this module.
"""

from __future__ import annotations

import contextlib
import queue
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from core.auxiliary.audio_source import AudioSource
from core.auxiliary.process_discovery import is_app_audio_supported
from core.buffer import BoundedFrameQueue
from utils.config import app_id_from_process_name
from utils.frame_accumulator import FrameAccumulator
from utils.gain_ramp import GainRamp
from utils.logger import get_logger

_logger = get_logger(__name__)

_MAX_QUEUE_BACKLOG = 8  # ~80 ms backlog limit before dropping stale packets


def _safe_close_proctap_capture(capture: Any) -> None:
    """Safely close each proc-tap capture exactly once without calling stop() twice."""
    if capture is None:
        return
    try:
        if hasattr(capture, "close"):
            capture.close()
        elif hasattr(capture, "stop"):
            capture.stop()
    except (OSError, RuntimeError) as exc:
        _logger.warning("Error closing proc-tap capture: %s", exc)


class AppCaptureChannel:
    """Manages WASAPI process-tree loopback capture for a single application."""

    def __init__(
        self,
        process_name: str,
        app_id: str | None = None,
        display_name: str | None = None,
        root_pid: int | None = None,
        exe_path: str = "",
        enabled: bool = False,
        volume: float = 1.0,
        target_rate: int = 48000,
        channels: int = 2,
        frame_samples: int = 480,
    ) -> None:
        self.process_name = process_name.lower().strip()
        self.app_id = app_id or app_id_from_process_name(self.process_name)
        stem = Path(self.process_name).stem
        self.display_name = display_name or (stem.capitalize() if stem.islower() else stem)
        self.root_pid = root_pid
        self.exe_path = exe_path
        self.enabled = bool(enabled)
        self._volume = max(0.0, min(2.0, float(volume)))
        self._target_rate = target_rate
        self._channels = channels
        self._frame_samples = frame_samples

        self._status: str = "not_running" if root_pid is None else "idle"
        self._status_message: str = f"'{self.process_name}' is not running" if root_pid is None else "Idle"

        # Pre-allocated audio buffers
        self._chunk_frames = max(960, self._frame_samples * 2)
        self._queue = BoundedFrameQueue(
            capacity=32,
            frame_shape=(self._chunk_frames, self._channels),
            dtype=np.float32,
        )
        self._accumulator = FrameAccumulator(
            capacity=self._frame_samples * 16,
            channels=self._channels,
        )
        self._gain_ramp = GainRamp(self._frame_samples, initial_gain=self._volume)
        self._scratch_frame = np.zeros((self._frame_samples, self._channels), dtype=np.float32)

        # SPSC Generation Counters & Per-Slot Generation Tracking
        self._generation: int = 0
        self._consumer_generation: int = 0
        self._active_capture_generation: int = 0
        self._slot_generations: list[int] = [0] * self._queue.slot_count

        # Capture Handle & Synchronization
        self._capture: Any = None
        self._capture_pid: int | None = None
        self._lock = threading.Lock()

        # Desired state & rate limiting
        self._desired_capturing: bool = False
        self._desired_pid: int | None = None
        self._last_stop_time: float = 0.0
        self._request_event = threading.Event()
        self._closed = False

        # Dedicated per-channel serial worker thread
        self._worker = threading.Thread(
            target=self._channel_worker_loop,
            name=f"app-channel-{self.app_id}",
            daemon=True,
        )
        self._worker.start()

        # Telemetry
        self.underruns: int = 0
        self.overflow_drops: int = 0

    @property
    def volume(self) -> float:
        return self._volume

    @volume.setter
    def volume(self, val: float) -> None:
        self._volume = max(0.0, min(2.0, float(val)))

    @property
    def status(self) -> str:
        return self._status

    @property
    def status_message(self) -> str:
        return self._status_message

    @property
    def is_capturing(self) -> bool:
        return self._status == "capturing" and self._capture is not None

    def mark_not_running(self, message: str | None = None) -> None:
        self._status = "not_running"
        self._status_message = message or f"'{self.process_name}' is not running"

    def reset(self) -> None:
        """Increment generation counter so consumer thread will reset buffers safely without SPSC violation."""
        self._generation += 1

    def _reset_buffers(self) -> None:
        self.reset()

    def request_state(self, capturing: bool, root_pid: int | None) -> None:
        """Update desired capture state and signal the per-channel serial worker.

        Coalesces high-frequency state changes into desired state.
        """
        self._desired_capturing = bool(capturing)
        self._desired_pid = root_pid
        self._request_event.set()

    def start_capture(self) -> bool:
        """Direct start call (synchronous execution with timeout)."""
        if self.root_pid is None:
            self._status = "not_running"
            self._status_message = f"'{self.process_name}' is not running"
            return False
        self._desired_capturing = True
        self._desired_pid = self.root_pid
        return self._do_start_capture(self.root_pid)

    def stop_capture(self) -> None:
        """Direct stop call (synchronous execution with timeout)."""
        self._desired_capturing = False
        self._do_stop_capture()

    def close(self, timeout: float = 1.0) -> None:
        """Close channel and cleanly terminate background worker thread."""
        self._closed = True
        self._desired_capturing = False
        self._request_event.set()
        self._do_stop_capture()
        if self._worker.is_alive():
            self._worker.join(timeout=timeout)

    # ── Channel Serial Worker Loop ────────────────────────────────────

    def _channel_worker_loop(self) -> None:
        while not self._closed:
            self._request_event.wait(timeout=0.2)
            self._request_event.clear()
            if self._closed:
                break

            desired = self._desired_capturing
            target_pid = self._desired_pid

            with self._lock:
                curr_cap = self._capture
                curr_pid = self._capture_pid

            if desired and target_pid is not None:
                if curr_cap is not None and curr_pid == target_pid:
                    continue
                if curr_cap is not None:
                    self._do_stop_capture()
                self._do_start_capture(target_pid)
            else:
                if curr_cap is not None:
                    self._do_stop_capture()

    def _do_start_capture(self, target_pid: int) -> bool:
        with self._lock:
            if self._capture is not None and self._capture_pid == target_pid:
                return True

        self._generation += 1
        self._active_capture_generation = self._generation

        try:
            from proctap import ProcessAudioCapture

            capture = ProcessAudioCapture(pid=target_pid, on_data=self._on_capture_data)

            backend = getattr(capture, "_backend", None)
            native = getattr(backend, "_native", None)
            if native is not None and hasattr(native, "is_process_specific") and not native.is_process_specific():
                _safe_close_proctap_capture(capture)
                raise RuntimeError("Process-specific loopback unavailable")

            capture.start()
            with self._lock:
                if self._closed or not self._desired_capturing or self._desired_pid != target_pid:
                    cancelled = True
                else:
                    self._capture = capture
                    self._capture_pid = target_pid
                    cancelled = False

            if cancelled:
                _safe_close_proctap_capture(capture)
                return False

            self._status = "capturing"
            self._status_message = f"Capturing (PID {target_pid})"
            return True
        except (OSError, RuntimeError, ImportError) as exc:
            self._status = "error"
            self._status_message = f"Capture error: {exc}"
            _logger.warning("Failed to start capture for '%s' (PID %d): %s", self.process_name, target_pid, exc)
            return False

    def _do_stop_capture(self) -> None:
        with self._lock:
            capture = self._capture
            self._capture = None
            self._capture_pid = None

        self._generation += 1
        self._last_stop_time = time.monotonic()

        if capture is not None:
            _safe_close_proctap_capture(capture)

        if self.root_pid is not None:
            self._status = "idle"
            self._status_message = "Idle"
        else:
            self._status = "not_running"
            self._status_message = f"'{self.process_name}' is not running"

    # ── Tier-1 Callback ───────────────────────────────────────────────

    def _on_capture_data(self, data: bytes, frame_count: int = 0) -> None:
        """Zero-allocation, lock-free capture callback from proctap."""
        # Generation check: drop data if capture is stale or channel disabled
        if not self.enabled or self._active_capture_generation != self._generation:
            return

        frame_bytes = 4 * self._channels
        n_bytes = len(data)
        if n_bytes < frame_bytes:
            return

        n_frames = n_bytes // frame_bytes
        samples = np.frombuffer(memoryview(data)[: n_frames * frame_bytes], dtype=np.float32).reshape(n_frames, self._channels)

        write_idx = self._queue.write_index
        reserved = self._queue.reserve_write()
        if reserved.shape[0] == 0:
            self.overflow_drops += 1
            return

        take = min(n_frames, reserved.shape[0])
        reserved[:take, :] = samples[:take, :]
        self._slot_generations[write_idx] = self._generation
        self._queue.commit_write(take)

    # ── Mixer Thread Consumer ─────────────────────────────────────────

    def read_into(self, out: np.ndarray, frame_samples: int | None = None) -> int:
        """Lock-free and zero-allocation read of up to frame_samples into out array."""
        n = frame_samples if frame_samples is not None else out.shape[0]
        if not self.enabled or self._capture is None:
            out[:n].fill(0.0)
            return 0

        # SPSC Invariant: Consumer alone resets accumulator when generation changes
        if self._consumer_generation != self._generation:
            self._accumulator.reset()
            self._consumer_generation = self._generation

        # Backlog management: cap latency drift on packet burst
        q_size = self._queue.size
        if q_size > _MAX_QUEUE_BACKLOG:
            target_size = _MAX_QUEUE_BACKLOG // 2
            while self._queue.size > target_size:
                try:
                    self._queue.get_nowait()
                    self.overflow_drops += 1
                except (queue.Empty, RuntimeError):
                    break

        # Drain pending packets into accumulator, discarding any stale generation packets
        while not self._queue.empty():
            try:
                read_idx = self._queue.read_index
                if self._slot_generations[read_idx] != self._generation:
                    self._queue.get_nowait()
                    continue
                slot, valid_rows = self._queue.reserve_read()
            except (queue.Empty, RuntimeError):
                break
            try:
                if valid_rows > 0:
                    samples = slot[:valid_rows, :]
                    if valid_rows >= self._accumulator.capacity:
                        samples = samples[-self._accumulator.capacity :]
                        self._accumulator.reset()
                    while self._accumulator.length + samples.shape[0] > self._accumulator.capacity:
                        if not self._accumulator.pop_frame(self._scratch_frame, self._frame_samples):
                            self._accumulator.reset()
                            break
                    self._accumulator.push(samples)
            finally:
                with contextlib.suppress(queue.Empty):
                    self._queue.commit_read()

        # Pop canonical frame
        popped = self._accumulator.pop_frame(out[:n], n)
        if popped:
            self._gain_ramp.apply(out[:n], self._volume)
            return n

        # Underrun
        out[:n].fill(0.0)
        self.underruns += 1
        self._gain_ramp.reset(self._volume)
        return 0

    def pull_and_mix(self, mix_out: np.ndarray) -> bool:
        """Pull one canonical frame and additively mix into mix_out on 'bg-audio-mixer' thread."""
        n = self.read_into(self._scratch_frame, self._frame_samples)
        if n > 0:
            mix_out[:n] += self._scratch_frame[:n]
            return True
        return False

    def get_status(self) -> dict[str, Any]:
        return {
            "app_id": self.app_id,
            "process_name": self.process_name,
            "display_name": self.display_name,
            "root_pid": self.root_pid,
            "exe_path": self.exe_path,
            "enabled": self.enabled,
            "volume": self._volume,
            "status": self._status,
            "status_message": self._status_message,
            "underruns": self.underruns,
            "overflow_drops": self.overflow_drops,
        }


class AppAudioSource(AudioSource):
    """Auxiliary audio source capturing and mixing sound from multiple applications."""

    def __init__(
        self,
        target_rate: int = 48000,
        channels: int = 2,
        frame_samples: int = 480,
    ) -> None:
        self._target_rate = target_rate
        self._channels_count = max(1, channels)
        self._frame_samples = max(1, frame_samples)

        supported, reason = is_app_audio_supported()
        self._is_supported = supported
        self._unsupported_reason = reason

        self._enabled: bool = False
        self._volume: float = 1.0

        # Channel registry (app_id -> AppCaptureChannel), replaced Copy-On-Write
        self._channels: dict[str, AppCaptureChannel] = {}
        self._channels_lock = threading.Lock()
        self._route_checker: Callable[[str], bool] | None = None
        self._closing = False

    @property
    def name(self) -> str:
        return "app_audio"

    @property
    def is_supported(self) -> bool:
        return self._is_supported

    @property
    def unsupported_reason(self) -> str:
        return self._unsupported_reason

    @property
    def is_enabled(self) -> bool:
        return self._enabled

    @property
    def volume(self) -> float:
        return self._volume

    @property
    def capturing_count(self) -> int:
        return sum(1 for ch in self._channels.values() if ch.is_capturing)

    @property
    def enabled_count(self) -> int:
        return sum(1 for ch in self._channels.values() if ch.enabled)

    @property
    def underruns(self) -> int:
        return sum(ch.underruns for ch in self._channels.values())

    @property
    def overflow_drops(self) -> int:
        return sum(ch.overflow_drops for ch in self._channels.values())

    def set_enabled(self, enabled: bool) -> None:
        """Set group master enable flag and reconcile desired channel states."""
        val = bool(enabled)
        if self._enabled == val:
            return
        self._enabled = val
        self._sync_all_desired_states()

    def set_volume(self, volume: float) -> None:
        self._volume = max(0.0, min(2.0, float(volume)))

    def set_route_checker(self, checker: Callable[[str], bool] | None) -> None:
        """Inject a route-activity predicate so unrouted apps stay lazily idle."""
        self._route_checker = checker
        self._sync_all_desired_states()

    def sync_desired_states(self) -> None:
        """Reconcile desired capture state across all channels against routing status."""
        self._sync_all_desired_states()

    def _should_capture_channel(self, channel: AppCaptureChannel, root_pid: int | None) -> bool:
        if not self._enabled or not channel.enabled or root_pid is None:
            return False
        checker = self._route_checker
        return checker is None or bool(checker(f"app:{channel.app_id}"))

    def configure_app(
        self,
        app_id: str,
        process_name: str,
        enabled: bool,
        volume: float,
        display_name: str | None = None,
        exe_path: str = "",
    ) -> None:
        clean_id = app_id.strip()
        clean_proc = process_name.strip().lower()
        if not clean_id or not clean_proc:
            return

        with self._channels_lock:
            if clean_id in self._channels:
                channel = self._channels[clean_id]
                channel.enabled = bool(enabled)
                channel.volume = float(volume)
                if display_name:
                    channel.display_name = display_name
                if exe_path:
                    channel.exe_path = exe_path
            else:
                channel = AppCaptureChannel(
                    process_name=clean_proc,
                    app_id=clean_id,
                    display_name=display_name,
                    exe_path=exe_path,
                    enabled=enabled,
                    volume=volume,
                    target_rate=self._target_rate,
                    channels=self._channels_count,
                    frame_samples=self._frame_samples,
                )
                new_channels = dict(self._channels)
                new_channels[clean_id] = channel
                self._channels = new_channels

        should_capture = self._should_capture_channel(channel, channel.root_pid)
        channel.request_state(should_capture, channel.root_pid)

    def set_app_enabled(self, app_id: str, enabled: bool) -> None:
        channel = self._channels.get(app_id)
        if channel is not None:
            channel.enabled = bool(enabled)
            should_capture = self._should_capture_channel(channel, channel.root_pid)
            channel.request_state(should_capture, channel.root_pid)
        else:
            inferred_proc = f"{app_id[:-4]}.exe" if app_id.endswith("_exe") else f"{app_id}.exe"
            self.configure_app(
                app_id=app_id,
                process_name=inferred_proc,
                enabled=enabled,
                volume=1.0,
            )

    def set_app_volume(self, app_id: str, volume: float) -> None:
        channel = self._channels.get(app_id)
        if channel is not None:
            channel.volume = float(volume)
        else:
            inferred_proc = f"{app_id[:-4]}.exe" if app_id.endswith("_exe") else f"{app_id}.exe"
            self.configure_app(
                app_id=app_id,
                process_name=inferred_proc,
                enabled=False,
                volume=volume,
            )

    def set_app_process_name(self, app_id: str, process_name: str) -> None:
        channel = self._channels.get(app_id)
        if channel is not None:
            channel.process_name = process_name.strip().lower()

    def reset_apps(self, apps_cfg: dict[str, dict[str, Any]]) -> None:
        """Factory reset / full configuration swap."""
        new_channels: dict[str, AppCaptureChannel] = {}
        for app_id, entry in apps_cfg.items():
            if isinstance(entry, dict):
                pname = entry.get("process_name", "")
                if pname:
                    new_channels[app_id] = AppCaptureChannel(
                        process_name=pname,
                        app_id=app_id,
                        enabled=bool(entry.get("enabled", False)),
                        volume=float(entry.get("volume", 1.0)),
                        target_rate=self._target_rate,
                        channels=self._channels_count,
                        frame_samples=self._frame_samples,
                    )

        with self._channels_lock:
            old_channels = list(self._channels.values())
            self._channels = new_channels

        for channel in old_channels:
            channel.close(timeout=0.2)

        self._sync_all_desired_states()

    def get_app_status(self, app_id: str) -> dict[str, Any] | None:
        channel = self._channels.get(app_id)
        return channel.get_status() if channel is not None else None

    def get_all_apps_status(self) -> dict[str, dict[str, Any]]:
        return {ch_id: ch.get_status() for ch_id, ch in self._channels.items()}

    def get_status(self) -> dict[str, Any]:
        return {
            "is_supported": self._is_supported,
            "unsupported_reason": self._unsupported_reason,
            "is_enabled": self._enabled,
            "volume": self._volume,
            "capturing_count": self.capturing_count,
            "enabled_count": self.enabled_count,
            "underruns": self.underruns,
            "overflow_drops": self.overflow_drops,
            "apps": self.get_all_apps_status(),
        }

    # ── Reconciliation Entry Point ────────────────────────────────────

    def reconcile(self, running_apps: list[Any]) -> None:
        """Idempotent reconciliation entry point attaching/detaching channels as processes change."""
        self._handle_reconcile(running_apps)

    def _handle_reconcile(self, running_apps: list[Any]) -> None:
        running_by_name: dict[str, Any] = {}
        for app in running_apps:
            if isinstance(app, dict):
                pname = str(app.get("process_name") or app.get("name") or "").lower().strip()
                root_pid = app.get("root_pid") or app.get("pid")
                display_name = app.get("display_name")
                exe_path = app.get("exe_path", "")
            else:
                pname = getattr(app, "process_name", "").lower().strip()
                root_pid = getattr(app, "root_pid", None)
                display_name = getattr(app, "display_name", None)
                exe_path = getattr(app, "exe_path", "")

            if pname:
                running_by_name[pname] = (root_pid, display_name, exe_path)

        with self._channels_lock:
            channels_to_update = dict(self._channels)
            modified = False

            for channel in channels_to_update.values():
                if channel.process_name in running_by_name:
                    root_pid, display_name, exe_path = running_by_name[channel.process_name]
                    channel.root_pid = root_pid
                    if display_name:
                        channel.display_name = display_name
                    if exe_path:
                        channel.exe_path = exe_path

                    should_capture = self._should_capture_channel(channel, root_pid)
                    channel.request_state(should_capture, root_pid)
                else:
                    channel.root_pid = None
                    channel.request_state(False, None)
                    channel.mark_not_running()

            for pname, (root_pid, display_name, exe_path) in running_by_name.items():
                app_id = app_id_from_process_name(pname)
                if app_id not in channels_to_update:
                    new_channel = AppCaptureChannel(
                        process_name=pname,
                        app_id=app_id,
                        display_name=display_name,
                        root_pid=root_pid,
                        exe_path=exe_path,
                        enabled=False,
                        volume=1.0,
                        target_rate=self._target_rate,
                        channels=self._channels_count,
                        frame_samples=self._frame_samples,
                    )
                    channels_to_update[app_id] = new_channel
                    modified = True

            if modified:
                self._channels = channels_to_update

    def _sync_all_desired_states(self) -> None:
        for channel in self._channels.values():
            should_capture = self._should_capture_channel(channel, channel.root_pid)
            channel.request_state(should_capture, channel.root_pid)

    # ── Mixer Pull Interface ──────────────────────────────────────────

    def pull_channel_frames(
        self,
        publish_fn: Callable[[str, np.ndarray], None],
        scratch: np.ndarray,
    ) -> bool:
        """Pull each enabled, capturing app channel into ``scratch`` and publish per-app frames.

        Zero-allocation on the mixer thread when ``scratch`` is pre-allocated.
        """
        if not self._enabled:
            return False

        channels_snapshot = self._channels
        pulled_any = False

        for channel in channels_snapshot.values():
            if not channel.enabled or not channel.is_capturing:
                continue
            n = channel.read_into(scratch, self._frame_samples)
            if n > 0:
                publish_fn(f"app:{channel.app_id}", scratch[:n])
                pulled_any = True

        return pulled_any

    def pull_frame(self, out: np.ndarray) -> bool:
        if not self._enabled:
            out.fill(0.0)
            return False

        channels_snapshot = self._channels
        out.fill(0.0)
        mixed_any = False

        for channel in channels_snapshot.values():
            if channel.enabled and channel.is_capturing and channel.pull_and_mix(out):
                mixed_any = True

        return mixed_any

    def reset(self) -> None:
        for channel in self._channels.values():
            channel.reset()
            channel.underruns = 0
            channel.overflow_drops = 0

    def close(self) -> None:
        """Release native resources, stream handles, and background threads within bounded time (<2s)."""
        self._closing = True
        self._enabled = False
        deadline = time.monotonic() + 1.8

        with self._channels_lock:
            channels = list(self._channels.values())
            self._channels = {}

        for channel in channels:
            channel.request_state(False, None)

        for channel in channels:
            rem = max(0.05, deadline - time.monotonic())
            channel.close(timeout=rem)
