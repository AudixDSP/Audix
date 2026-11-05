"""Live Application Audio (WASAPI Process Loopback) source for Audix.

Captures audio from a single running application (identified by PID, selected by executable name).
Uses proc-tap (C++ WASAPI backend on Windows 10 2004+ / Windows 11) for process tree loopback capture
and pycaw + psutil for enumerating active audio sessions.
All proc-tap and pycaw imports are strictly contained inside this module.
"""
from __future__ import annotations

import os
import sys
import threading
import time
from typing import Any

import numpy as np

from core.audio_source import AudioSource
from core.buffer import BoundedFrameQueue
from utils.audio_streams import stop_and_close
from utils.frame_accumulator import FrameAccumulator
from utils.logger import get_logger

_logger = get_logger(__name__)

# Minimum Windows 10 build for ActivateAudioInterfaceAsync process loopback (20H1 / 2004)
_MIN_WINDOWS_BUILD = 20438
_MAX_QUEUE_BACKLOG = 8  # ~80 ms backlog limit before dropping stale packets
_LOG_RATE_LIMIT_S = 5.0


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


def enumerate_audio_processes() -> list[dict[str, Any]]:
    """Enumerate running processes that have active audio sessions.

    Uses pycaw to query WASAPI audio session enumerators and psutil to resolve process names.
    Deduplicates by process name and excludes Audix's own process ID.
    Must be called off the UI thread if non-blocking response is required.
    """
    if sys.platform != "win32":
        return []

    own_pid = os.getpid()
    results: dict[str, int] = {}

    try:
        import psutil
        from pycaw.pycaw import AudioUtilities

        sessions = AudioUtilities.GetAllSessions()
        for session in sessions:
            try:
                proc = session.Process
                if proc is None:
                    continue
                pid = session.ProcessId
                if pid == 0 or pid == own_pid:
                    continue
                name = proc.name()
                if not name:
                    continue
                # Keep active process name and PID
                if name not in results:
                    results[name] = pid
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
            except Exception:
                continue
    except Exception as exc:
        _logger.debug("Failed enumerating audio processes via pycaw: %s", exc)

    return [{"name": name, "pid": pid} for name, pid in sorted(results.items(), key=lambda x: x[0].lower())]


def resolve_process_name_to_pid(process_name: str) -> int | None:
    """Resolve a process executable name (e.g., 'chrome.exe') to its active PID."""
    if not process_name:
        return None

    target = process_name.lower().strip()

    # 1. Check audio sessions first (likely active audio producer)
    for app in enumerate_audio_processes():
        if app["name"].lower() == target:
            return app["pid"]

    # 2. Fallback: inspect running processes via psutil
    try:
        import psutil

        for proc in psutil.process_iter(["pid", "name"]):
            try:
                pname = proc.info.get("name")
                if pname and pname.lower() == target:
                    return proc.info["pid"]
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
    except Exception as exc:
        _logger.debug("Error resolving PID for process '%s': %s", process_name, exc)

    return None


class AppAudioSource(AudioSource):
    """Auxiliary audio source capturing sound from a selected desktop application.

    Conforms to the AudioSource protocol.
    Runs lock-free in steady state on Tier-2 without heap allocations or blocking calls.
    """

    def __init__(
        self,
        target_rate: int = 48000,
        channels: int = 2,
        frame_samples: int = 480,
    ) -> None:
        self._target_rate = target_rate
        self._channels = max(1, channels)
        self._frame_samples = max(1, frame_samples)

        # Feature detection
        supported, reason = is_app_audio_supported()
        self._is_supported = supported
        self._unsupported_reason = reason

        # SPSC queue connecting capture callback to mixer thread
        # 32 slots of up to 960 frames (20 ms @ 48kHz) to handle variable packet arrivals
        self._chunk_frames = max(960, self._frame_samples * 2)
        self._queue = BoundedFrameQueue(
            capacity=32,
            frame_shape=(self._chunk_frames, self._channels),
            dtype=np.float32,
        )

        # Ring accumulator on the mixer side to pop exact 480-sample canonical frames
        self._accumulator = FrameAccumulator(
            capacity=self._frame_samples * 16,
            channels=self._channels,
        )

        # Pre-allocated scratch buffers for mixer frame retrieval
        self._scratch_chunk = np.zeros((self._chunk_frames, self._channels), dtype=np.float32)

        # Config / State attributes
        self._enabled: bool = False
        self._volume: float = 1.0
        self._process_name: str = ""
        self._active_pid: int | None = None
        self._status: str = "unsupported" if not self._is_supported else "idle"
        self._status_message: str = self._unsupported_reason if not self._is_supported else "Idle"

        # Capture backend handle
        self._capture: Any = None
        self._lock = threading.Lock()

        # Telemetry & Logging
        self.underruns: int = 0
        self.overflow_drops: int = 0
        self._last_warn_time: float = 0.0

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
    def process_name(self) -> str:
        return self._process_name

    @property
    def active_pid(self) -> int | None:
        return self._active_pid

    @property
    def status(self) -> str:
        """One of: 'idle', 'capturing', 'app_closed', 'unsupported', 'error'."""
        return self._status

    @property
    def status_message(self) -> str:
        return self._status_message

    def set_enabled(self, enabled: bool) -> None:
        """Enable or disable application audio capture."""
        val = bool(enabled)
        if self._enabled == val:
            return

        self._enabled = val
        if self._enabled:
            self._start_capture()
        else:
            self._stop_capture()

    def set_volume(self, volume: float) -> None:
        """Set volume level for application audio (0.0 to 2.0)."""
        self._volume = max(0.0, min(2.0, float(volume)))

    def set_process_name(self, name: str) -> None:
        """Set target application executable name and restart capture if enabled."""
        norm_name = str(name).strip()
        if self._process_name == norm_name:
            return

        self._process_name = norm_name
        if self._enabled:
            # Restart capture for newly targeted application
            self._stop_capture()
            self._start_capture()

    def refresh_target(self) -> None:
        """Re-resolve process name to PID and reconnect if needed."""
        if not self._enabled:
            return
        self._stop_capture()
        self._start_capture()

    # ------------------------------------------------------------------
    # Capture Lifecycle (Off Audio Thread)
    # ------------------------------------------------------------------

    def _start_capture(self) -> None:
        """Initialize and start WASAPI process loopback capture."""
        if not self._is_supported:
            self._status = "unsupported"
            self._status_message = self._unsupported_reason
            return

        if not self._process_name:
            self._status = "idle"
            self._status_message = "No application selected"
            return

        pid = resolve_process_name_to_pid(self._process_name)
        if pid is None:
            self._active_pid = None
            self._status = "app_closed"
            self._status_message = f"'{self._process_name}' is not running"
            self._log_warn_ratelimited("Target application '%s' is not running", self._process_name)
            return

        self._active_pid = pid

        try:
            from proctap import ProcessAudioCapture

            self._reset_buffers()

            # Initialize proctap capture with process tree loopback
            capture = ProcessAudioCapture(pid=pid, on_data=self._on_capture_data)

            # Safety check: ensure proctap did not fall back to system-wide loopback
            backend = getattr(capture, "_backend", None)
            native = getattr(backend, "_native", None)
            if native is not None and hasattr(native, "is_process_specific"):
                if not native.is_process_specific():
                    stop_and_close(capture, name="proctap system fallback")
                    self._status = "error"
                    self._status_message = "Process-specific loopback unavailable"
                    self._log_warn_ratelimited("Process-specific loopback refused for PID %d", pid)
                    return

            capture.start()
            with self._lock:
                self._capture = capture

            self._status = "capturing"
            self._status_message = f"Capturing '{self._process_name}' (PID {pid})"
            _logger.info("Started App Audio capture for '%s' (PID %d)", self._process_name, pid)
        except Exception as exc:
            self._status = "error"
            self._status_message = f"Capture error: {exc}"
            self._log_warn_ratelimited("Failed to start app audio capture for PID %d: %s", pid, exc)
            self._stop_capture()

    def _stop_capture(self) -> None:
        """Stop and close active capture stream."""
        with self._lock:
            capture = self._capture
            self._capture = None

        if capture is not None:
            stop_and_close(capture, name=f"app audio capture ({self._process_name})")

        self._reset_buffers()
        if self._is_supported:
            self._status = "idle"
            self._status_message = "Idle"

    def _reset_buffers(self) -> None:
        """Clear queue and accumulator."""
        self._queue.clear()
        self._accumulator.reset()

    def _log_warn_ratelimited(self, msg: str, *args: Any) -> None:
        now = time.monotonic()
        if now - self._last_warn_time >= _LOG_RATE_LIMIT_S:
            self._last_warn_time = now
            _logger.warning(msg, *args)

    # ------------------------------------------------------------------
    # Capture Callback (Tier-1 context)
    # ------------------------------------------------------------------

    def _on_capture_data(self, data: bytes, frame_count: int = 0) -> None:
        """Lock-free, zero-allocation capture callback invoked by proctap.

        Library boundary note: the bytes object `data` is handed over by proctap's
        underlying C++ WASAPI extension. Audix performs zero steady-state heap allocations.
        """
        if not self._enabled:
            return

        n_bytes = len(data)
        if n_bytes < 8:  # 4 bytes * 2 channels = 8 bytes per stereo frame
            return

        n_frames = n_bytes // 8
        # View raw bytes as float32 interleaved stereo samples without copying
        samples = np.frombuffer(data[: n_frames * 8], dtype=np.float32).reshape(n_frames, self._channels)

        # Write into bounded SPSC ring
        reserved = self._queue.reserve_write()
        if reserved.shape[0] == 0:
            # Queue is full, drop chunk to bound latency
            self.overflow_drops += 1
            return

        take = min(n_frames, reserved.shape[0])
        reserved[:take, :] = samples[:take, :]
        self._queue.commit_write(take)

    def read_frame(self, out: np.ndarray) -> int:
        """Compatibility read method that fills out buffer and returns frame count."""
        self.pull_frame(out)
        return out.shape[0]

    # ------------------------------------------------------------------
    # Mixer Pull Interface (Called strictly from 'bg-audio-mixer' thread)
    # ------------------------------------------------------------------

    def pull_frame(self, out: np.ndarray) -> bool:
        """Pull one canonical frame into `out`.

        Real-time invariants:
        - On underrun: fills out with silence (0.0), increments `underruns`, returns False.
          Never blocks or stalls the mixer.
        - On overflow: drops oldest packets down to half backlog to bound latency.
        - Check process liveness: if target PID has terminated, update status.
        """
        if not self._enabled:
            out.fill(0.0)
            return False

        # 1. Backlog management: cap latency drift on scheduler hiccups
        q_size = self._queue.size
        if q_size > _MAX_QUEUE_BACKLOG:
            target_size = _MAX_QUEUE_BACKLOG // 2
            while self._queue.size > target_size:
                try:
                    self._queue.get_nowait()
                    self.overflow_drops += 1
                except Exception:
                    break

        # 2. Drain all pending audio packets from SPSC queue into the accumulator
        while not self._queue.empty():
            try:
                slot, valid_rows = self._queue.get_nowait()
                if valid_rows > 0:
                    self._accumulator.push(slot[:valid_rows, :])
            except Exception:
                break

        # 3. Check process liveness periodically if capturing
        if self._status == "capturing" and self._active_pid is not None:
            # Lightweight process check
            try:
                import psutil

                if not psutil.pid_exists(self._active_pid):
                    self._status = "app_closed"
                    self._status_message = f"'{self._process_name}' has closed"
                    self._log_warn_ratelimited("Target process %d terminated", self._active_pid)
            except Exception:
                pass

        # 4. Pop canonical 480-sample frame
        popped = self._accumulator.pop_frame(out, self._frame_samples)
        if popped:
            return True

        # Underrun: live source not producing audio or not enough data yet
        out.fill(0.0)
        self.underruns += 1
        return False

    def reset(self) -> None:
        """Reset internal buffers and telemetry."""
        self._reset_buffers()
        self.underruns = 0
        self.overflow_drops = 0

    def get_status(self) -> dict[str, Any]:
        """Return snapshot dictionary of App Audio status for UI presentation."""
        return {
            "is_supported": self._is_supported,
            "unsupported_reason": self._unsupported_reason,
            "is_enabled": self._enabled,
            "volume": self._volume,
            "process_name": self._process_name,
            "active_pid": self._active_pid,
            "status": self._status,
            "status_message": self._status_message,
            "underruns": self.underruns,
            "overflow_drops": self.overflow_drops,
        }

    def close(self) -> None:
        """Release native resources, stream handles, and background threads."""
        self._enabled = False
        self._stop_capture()
