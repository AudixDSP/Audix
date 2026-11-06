"""Live Application Audio (WASAPI Process Loopback) source for Audix.

Captures audio from multiple running applications simultaneously with independent volume
and on/off controls per application.
Uses proc-tap (C++ WASAPI backend on Windows 10 2004+ / Windows 11) for process tree loopback capture
and pycaw + psutil for enumerating active audio sessions.
All proc-tap and pycaw imports are strictly contained inside this module.
"""
from __future__ import annotations

import os
from pathlib import Path
import queue
import sys
import threading
import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from core.audio_source import AudioSource
from core.buffer import BoundedFrameQueue
from utils.audio_streams import stop_and_close
from utils.frame_accumulator import FrameAccumulator
from utils.gain_ramp import GainRamp
from utils.logger import get_logger

_logger = get_logger(__name__)

# Minimum Windows 10 build for ActivateAudioInterfaceAsync process loopback (20H1 / 2004)
_MIN_WINDOWS_BUILD = 20438
_MAX_QUEUE_BACKLOG = 8  # ~80 ms backlog limit before dropping stale packets
_LOG_RATE_LIMIT_S = 5.0


def app_id_from_process_name(name: str) -> str:
    """Generate a deterministic dot-free identifier from an executable name."""
    return name.strip().lower().replace(".", "_")


def is_app_audio_supported() -> tuple[bool, str]:
    """Feature-detect whether WASAPI Process Loopback is supported on this system."""
    if sys.platform != "win32":
        return False, "App Audio capture requires Windows 10 (Build 2004+) or Windows 11."

    try:
        win_ver = sys.getwindowsversion()
        if win_ver.major < 10 or (win_ver.major == 10 and win_ver.build < _MIN_WINDOWS_BUILD):
            return (
                False,
                f"Windows 10 Build {_MIN_WINDOWS_BUILD}+ required (current build: {win_ver.build}).",
            )
    except Exception as exc:
        return False, f"Failed detecting Windows version: {exc}"

    try:
        import proctap  # noqa: F401
    except ImportError as exc:
        return False, f"proc-tap library unavailable: {exc}"

    try:
        import pycaw  # noqa: F401
    except ImportError as exc:
        return False, f"pycaw library unavailable: {exc}"

    try:
        import psutil  # noqa: F401
    except ImportError as exc:
        return False, f"psutil library unavailable: {exc}"

    return True, "Supported"


def find_root_process(pid: int, expected_name: str | None = None) -> int:
    """Find the topmost ancestor process sharing the same executable name.

    Process-tree loopback only captures the target PID's subtree. Chromium and Electron apps
    spread audio rendering across child processes, so targeting the root ancestor captures
    all audio even if renderer child processes cycle.
    """
    if sys.platform != "win32" or pid <= 0:
        return pid

    try:
        import psutil

        current = psutil.Process(pid)
        target_name = (expected_name or current.name()).lower().strip()
        root_proc = current

        while True:
            parent = root_proc.parent()
            if parent is None:
                break
            try:
                pname = parent.name().lower().strip()
                if pname == target_name:
                    root_proc = parent
                else:
                    break
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                break

        return root_proc.pid
    except Exception:
        return pid


def get_exe_file_description(exe_path: str) -> str | None:
    """Query the Windows FileDescription metadata string from an executable."""
    if not exe_path or not os.path.isfile(exe_path):
        return None
    try:
        import win32api

        langs = win32api.GetFileVersionInfo(exe_path, r"\VarFileInfo\Translation")
        if langs:
            lang, codepage = langs[0]
            sub_block = rf"\StringFileInfo\{lang:04x}{codepage:04x}\FileDescription"
            desc = win32api.GetFileVersionInfo(exe_path, sub_block)
            if desc and str(desc).strip():
                return str(desc).strip()
    except Exception:
        pass
    return None


@dataclass(frozen=True)
class AudioProcessInfo:
    """Core enumeration record for a running audio application."""

    process_name: str  # normalized lowercase executable name (e.g. 'spotify.exe')
    display_name: str  # friendly display name (e.g. 'Spotify')
    root_pid: int  # topmost ancestor PID sharing the executable name
    exe_path: str  # absolute executable path

    @property
    def name(self) -> str:
        return self.process_name

    @property
    def pid(self) -> int:
        return self.root_pid

    def to_dict(self) -> dict[str, Any]:
        return {
            "process_name": self.process_name,
            "name": self.process_name,
            "display_name": self.display_name,
            "root_pid": self.root_pid,
            "pid": self.root_pid,
            "exe_path": self.exe_path,
        }

    def __getitem__(self, item: str) -> Any:
        return self.to_dict()[item]


def enumerate_audio_processes() -> list[AudioProcessInfo]:
    """Enumerate running processes that have active WASAPI audio sessions.

    Guarantees COM-safety on any calling thread (pairing CoInitialize/CoUninitialize).
    Resolves root PIDs for process-tree loopback and user-friendly display names.
    Deduplicates by process name and excludes Audix's own process.
    Does not swallow failures silently.
    """
    if sys.platform != "win32":
        return []

    com_initialized = False
    try:
        import pythoncom

        pythoncom.CoInitialize()
        com_initialized = True
    except Exception:
        com_initialized = False

    try:
        import psutil
        from pycaw.pycaw import AudioUtilities

        own_pid = os.getpid()
        apps_by_name: dict[str, AudioProcessInfo] = {}

        try:
            sessions = AudioUtilities.GetAllSessions()
        except Exception as exc:
            _logger.warning("Failed enumerating WASAPI audio sessions: %s", exc)
            raise

        for session in sessions:
            try:
                proc = session.Process
                if proc is None:
                    continue
                pid = session.ProcessId
                if pid == 0 or pid == own_pid:
                    continue
                raw_name = proc.name()
                if not raw_name:
                    continue
                pname = raw_name.lower().strip()
                if pname in apps_by_name:
                    continue

                root_pid = find_root_process(pid, pname)

                exe_path = ""
                try:
                    exe_path = psutil.Process(root_pid).exe()
                except Exception:
                    try:
                        exe_path = proc.exe()
                    except Exception:
                        pass

                display_name = ""
                sess_disp = str(getattr(session, "DisplayName", "") or "").strip()
                if sess_disp and not sess_disp.startswith("@"):
                    display_name = sess_disp
                elif exe_path:
                    file_desc = get_exe_file_description(exe_path)
                    if file_desc:
                        display_name = file_desc

                if not display_name:
                    stem = Path(pname).stem
                    display_name = stem.capitalize() if stem.islower() else stem

                apps_by_name[pname] = AudioProcessInfo(
                    process_name=pname,
                    display_name=display_name,
                    root_pid=root_pid,
                    exe_path=exe_path,
                )
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
            except Exception as exc:
                _logger.debug("Error inspecting audio session: %s", exc)
                continue

        return sorted(apps_by_name.values(), key=lambda a: a.display_name.lower())
    finally:
        if com_initialized:
            try:
                import pythoncom

                pythoncom.CoUninitialize()
            except Exception:
                pass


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
        self._status_message: str = (
            f"'{self.process_name}' is not running" if root_pid is None else "Idle"
        )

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

        # Proctap capture handle
        self._capture: Any = None
        self._capture_pid: int | None = None
        self._lock = threading.Lock()

        # Telemetry
        self.underruns: int = 0
        self.overflow_drops: int = 0
        self._last_warn_time: float = 0.0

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

    def _reset_buffers(self) -> None:
        self._queue.clear()
        self._accumulator.reset()

    # ------------------------------------------------------------------
    # Capture Lifecycle (Called strictly on the Lifecycle Worker thread)
    # ------------------------------------------------------------------

    def start_capture(self) -> bool:
        """Initialize and start loopback capture for this channel's root PID."""
        if self.root_pid is None:
            self._status = "not_running"
            self._status_message = f"'{self.process_name}' is not running"
            return False

        with self._lock:
            if self._capture is not None and self._capture_pid == self.root_pid:
                return True

        self.stop_capture()

        try:
            from proctap import ProcessAudioCapture

            self._reset_buffers()
            capture = ProcessAudioCapture(pid=self.root_pid, on_data=self._on_capture_data)

            # Defensive guard: refuse system-wide fallback loopback
            backend = getattr(capture, "_backend", None)
            native = getattr(backend, "_native", None)
            if native is not None and hasattr(native, "is_process_specific"):
                if not native.is_process_specific():
                    stop_and_close(capture, name=f"proctap system fallback ({self.process_name})")
                    self._status = "error"
                    self._status_message = "Process-specific loopback unavailable"
                    _logger.warning(
                        "Process-specific loopback refused for '%s' (PID %d)",
                        self.process_name,
                        self.root_pid,
                    )
                    return False

            capture.start()
            with self._lock:
                self._capture = capture
                self._capture_pid = self.root_pid

            self._status = "capturing"
            self._status_message = f"Capturing (PID {self.root_pid})"
            _logger.info(
                "Started App Audio capture for '%s' (Root PID %d)",
                self.process_name,
                self.root_pid,
            )
            return True
        except Exception as exc:
            self._status = "error"
            self._status_message = f"Capture error: {exc}"
            _logger.warning(
                "Failed to start capture for '%s' (PID %d): %s",
                self.process_name,
                self.root_pid,
                exc,
            )
            self.stop_capture()
            return False

    def stop_capture(self) -> None:
        """Stop and close active capture handle."""
        with self._lock:
            capture = self._capture
            self._capture = None
            self._capture_pid = None

        if capture is not None:
            stop_and_close(capture, name=f"app audio capture ({self.process_name})")

        self._reset_buffers()
        if self.root_pid is not None:
            self._status = "idle"
            self._status_message = "Idle"
        else:
            self._status = "not_running"
            self._status_message = f"'{self.process_name}' is not running"

    # ------------------------------------------------------------------
    # Capture Callback (Tier-1 context)
    # ------------------------------------------------------------------

    def _on_capture_data(self, data: bytes, frame_count: int = 0) -> None:
        """Zero-allocation, lock-free capture callback from proctap."""
        if not self.enabled:
            return

        n_bytes = len(data)
        if n_bytes < 8:  # 4 bytes * 2 channels = 8 bytes per stereo frame
            return

        n_frames = n_bytes // 8
        samples = np.frombuffer(data[: n_frames * 8], dtype=np.float32).reshape(
            n_frames, self._channels
        )

        reserved = self._queue.reserve_write()
        if reserved.shape[0] == 0:
            self.overflow_drops += 1
            return

        take = min(n_frames, reserved.shape[0])
        reserved[:take, :] = samples[:take, :]
        self._queue.commit_write(take)

    # ------------------------------------------------------------------
    # Mixer Pull & Sum (Mixer thread 'bg-audio-mixer' context)
    # ------------------------------------------------------------------

    def pull_and_mix(self, mix_out: np.ndarray) -> bool:
        """Pull one canonical frame, apply per-channel GainRamp, and additively sum into mix_out.

        Real-time invariants:
        - Never blocks or performs heap allocations.
        - Never queries psutil or the OS.
        - On underrun: mix_out is left untouched (does not affect other active channels),
          resets gain ramp, increments telemetry, returns False.
        """
        if not self.enabled or self._capture is None:
            return False

        # 1. Backlog management: cap latency drift on packet burst
        q_size = self._queue.size
        if q_size > _MAX_QUEUE_BACKLOG:
            target_size = _MAX_QUEUE_BACKLOG // 2
            while self._queue.size > target_size:
                try:
                    self._queue.get_nowait()
                    self.overflow_drops += 1
                except Exception:
                    break

        # 2. Drain all pending packets into accumulator
        while not self._queue.empty():
            try:
                slot, valid_rows = self._queue.get_nowait()
                if valid_rows > 0:
                    self._accumulator.push(slot[:valid_rows, :])
            except Exception:
                break

        # 3. Pop canonical 480-sample frame
        popped = self._accumulator.pop_frame(self._scratch_frame, self._frame_samples)
        if popped:
            self._gain_ramp.apply(self._scratch_frame, self._volume)
            mix_out += self._scratch_frame
            return True

        # Underrun: no audio produced in this frame
        self.underruns += 1
        self._gain_ramp.reset(self._volume)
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
    """Auxiliary audio source capturing and mixing sound from multiple applications.

    Acts as the single AudioSource registered with BackgroundAudioController.
    Its enabled flag and volume serve as the group master.
    Internally manages one AppCaptureChannel per application.
    Channel registry updates are Copy-On-Write so the mixer thread iterates lock-free.
    """

    def __init__(
        self,
        target_rate: int = 48000,
        channels: int = 2,
        frame_samples: int = 480,
    ) -> None:
        self._target_rate = target_rate
        self._channels_count = max(1, channels)
        self._frame_samples = max(1, frame_samples)

        # Feature detection
        supported, reason = is_app_audio_supported()
        self._is_supported = supported
        self._unsupported_reason = reason

        # Master settings
        self._enabled: bool = False
        self._volume: float = 1.0

        # Channel registry (app_id -> AppCaptureChannel), replaced Copy-On-Write
        self._channels: dict[str, AppCaptureChannel] = {}

        # Dedicated lifecycle worker for capture start/stop/reconnect
        self._lifecycle_queue: queue.Queue[tuple[str, Any]] = queue.Queue()
        self._closing = False
        self._worker = threading.Thread(
            target=self._lifecycle_loop, name="app-audio-lifecycle", daemon=True
        )
        self._worker.start()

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
        """Set group master enable flag."""
        val = bool(enabled)
        if self._enabled == val:
            return
        self._enabled = val
        self._lifecycle_queue.put(("master_toggle", self._enabled))

    def set_volume(self, volume: float) -> None:
        """Set group master volume (0.0 to 2.0)."""
        self._volume = max(0.0, min(2.0, float(volume)))

    # ------------------------------------------------------------------
    # Per-App Configuration API
    # ------------------------------------------------------------------

    def configure_app(
        self,
        app_id: str,
        process_name: str,
        enabled: bool,
        volume: float,
        display_name: str | None = None,
        exe_path: str = "",
    ) -> None:
        """Create or update a channel configuration."""
        clean_id = app_id.strip()
        clean_proc = process_name.strip().lower()
        if not clean_id or not clean_proc:
            return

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
            # Copy-on-write registry update
            new_channels = dict(self._channels)
            new_channels[clean_id] = channel
            self._channels = new_channels

        self._lifecycle_queue.put(("sync_channel", clean_id))

    def set_app_enabled(self, app_id: str, enabled: bool) -> None:
        """Enable or disable audio capture for a specific application."""
        channel = self._channels.get(app_id)
        if channel is not None:
            channel.enabled = bool(enabled)
            self._lifecycle_queue.put(("sync_channel", app_id))
        else:
            self.configure_app(
                app_id=app_id,
                process_name=f"{app_id}.exe",
                enabled=enabled,
                volume=1.0,
            )

    def set_app_volume(self, app_id: str, volume: float) -> None:
        """Set volume level for a specific application (0.0 to 2.0)."""
        channel = self._channels.get(app_id)
        if channel is not None:
            channel.volume = float(volume)
        else:
            self.configure_app(
                app_id=app_id,
                process_name=f"{app_id}.exe",
                enabled=False,
                volume=volume,
            )

    def set_app_process_name(self, app_id: str, process_name: str) -> None:
        """Update process name for an application entry."""
        channel = self._channels.get(app_id)
        if channel is not None:
            channel.process_name = process_name.strip().lower()

    def reset_apps(self, apps_cfg: dict[str, dict[str, Any]]) -> None:
        """Factory reset / full snapshot synchronization."""
        self._lifecycle_queue.put(("reset_apps", dict(apps_cfg)))

    def get_app_status(self, app_id: str) -> dict[str, Any] | None:
        channel = self._channels.get(app_id)
        return channel.get_status() if channel is not None else None

    def get_all_apps_status(self) -> dict[str, dict[str, Any]]:
        return {ch_id: ch.get_status() for ch_id, ch in self._channels.items()}

    def get_status(self) -> dict[str, Any]:
        """Return snapshot dictionary of App Audio status for UI presentation."""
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

    # ------------------------------------------------------------------
    # Reconciliation Entry Point
    # ------------------------------------------------------------------

    def reconcile(self, running_apps: list[Any]) -> None:
        """Idempotent entry point attaching/detaching channels as processes change.

        Enqueues to the lifecycle worker so it never blocks UI or audio threads.
        """
        self._lifecycle_queue.put(("reconcile", list(running_apps)))

    # ------------------------------------------------------------------
    # Lifecycle Worker Thread
    # ------------------------------------------------------------------

    def _lifecycle_loop(self) -> None:
        while not self._closing:
            try:
                cmd, payload = self._lifecycle_queue.get(timeout=0.2)
            except queue.Empty:
                continue

            if cmd == "shutdown" or self._closing:
                break
            elif cmd == "reconcile":
                self._handle_reconcile(payload)
            elif cmd == "sync_channel":
                self._handle_sync_channel(payload)
            elif cmd == "master_toggle":
                self._handle_master_toggle(payload)
            elif cmd == "reset_apps":
                self._handle_reset_apps(payload)

    def _handle_reconcile(self, running_apps: list[Any]) -> None:
        """Process running applications list: update PIDs, attach/detach captures."""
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

        # 1. Update existing channels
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

                if self._enabled and channel.enabled:
                    if not channel.is_capturing or channel._capture_pid != root_pid:
                        channel.start_capture()
                else:
                    if channel.is_capturing:
                        channel.stop_capture()
            else:
                channel.root_pid = None
                if channel.is_capturing:
                    channel.stop_capture()
                channel._status = "not_running"
                channel._status_message = f"'{channel.process_name}' is not running"

        # 2. Add running apps that don't have channels yet (copy-on-write)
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

    def _handle_sync_channel(self, app_id: str) -> None:
        """Handle individual channel enable/disable or config change."""
        channel = self._channels.get(app_id)
        if channel is None:
            return

        if self._enabled and channel.enabled and channel.root_pid is not None:
            if not channel.is_capturing:
                channel.start_capture()
        else:
            if channel.is_capturing:
                channel.stop_capture()

    def _handle_master_toggle(self, enabled: bool) -> None:
        """Handle master enable toggle across all active channels."""
        for channel in self._channels.values():
            if enabled and channel.enabled and channel.root_pid is not None:
                if not channel.is_capturing:
                    channel.start_capture()
            else:
                if channel.is_capturing:
                    channel.stop_capture()

    def _handle_reset_apps(self, apps_cfg: dict[str, dict[str, Any]]) -> None:
        """Handle factory reset or full configuration swap."""
        # Stop all active channels
        for channel in self._channels.values():
            channel.stop_capture()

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
        self._channels = new_channels

    # ------------------------------------------------------------------
    # Mixer Pull Interface (Called strictly from 'bg-audio-mixer' thread)
    # ------------------------------------------------------------------

    def pull_frame(self, out: np.ndarray) -> bool:
        """Pull one canonical frame by additively mixing active channels.

        Real-time invariants:
        - Never blocks or performs heap allocations.
        - Iterates Copy-On-Write channel registry lock-free.
        - One channel's underrun never affects others.
        - Zeroes out buffer if master disabled or all channels underrun.
        """
        if not self._enabled:
            out.fill(0.0)
            return False

        channels_snapshot = self._channels
        out.fill(0.0)
        mixed_any = False

        for channel in channels_snapshot.values():
            if channel.enabled and channel.is_capturing:
                if channel.pull_and_mix(out):
                    mixed_any = True

        return mixed_any

    def reset(self) -> None:
        """Reset internal buffers and telemetry across all channels."""
        for channel in self._channels.values():
            channel._reset_buffers()
            channel.underruns = 0
            channel.overflow_drops = 0

    def close(self) -> None:
        """Release native resources, stream handles, and background threads."""
        self._closing = True
        self._enabled = False
        self._lifecycle_queue.put(("shutdown", None))
        if self._worker.is_alive():
            self._worker.join(timeout=2.0)

        for channel in self._channels.values():
            channel.stop_capture()
        self._channels = {}
