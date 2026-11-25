"""Windows real-time scheduling, MMCSS registration, and GIL optimization.

Provides process-level optimizations (timer resolution, power throttling opt-out,
process priority class, CPython GIL switch interval) and thread-level MMCSS
registration with fallback to thread priority elevating.
"""

from __future__ import annotations

import atexit
import ctypes
import json
import sys
import threading
from dataclasses import dataclass, field
from typing import Any

from utils.logger import get_logger
from utils.paths import bundled_root

_logger = get_logger(__name__)

# ============================================================================
# Windows API Structures and Constants
# Verified against Microsoft Learn Documentation
# ============================================================================


# https://learn.microsoft.com/en-us/windows/win32/api/timeapi/ns-timeapi-timecaps
class TIMECAPS(ctypes.Structure):
    _fields_ = [
        ("wPeriodMin", ctypes.c_uint),
        ("wPeriodMax", ctypes.c_uint),
    ]


# https://learn.microsoft.com/en-us/windows/win32/api/processthreadsapi/ns-processthreadsapi-process_power_throttling_state
class PROCESS_POWER_THROTTLING_STATE(ctypes.Structure):
    _fields_ = [
        ("Version", ctypes.c_uint32),
        ("ControlMask", ctypes.c_uint32),
        ("StateMask", ctypes.c_uint32),
    ]


# https://learn.microsoft.com/en-us/windows/win32/api/processthreadsapi/ns-processthreadsapi-thread_power_throttling_state
class THREAD_POWER_THROTTLING_STATE(ctypes.Structure):
    _fields_ = [
        ("Version", ctypes.c_uint32),
        ("ControlMask", ctypes.c_uint32),
        ("StateMask", ctypes.c_uint32),
    ]


# Process / Thread Information Classes
# https://learn.microsoft.com/en-us/windows/win32/api/processthreadsapi/ne-processthreadsapi-process_information_class
PROCESS_POWER_THROTTLING = 4

# https://learn.microsoft.com/en-us/windows/win32/api/processthreadsapi/ne-processthreadsapi-thread_information_class
THREAD_POWER_THROTTLING = 3

# Power Throttling Flags
# https://learn.microsoft.com/en-us/windows/win32/api/processthreadsapi/ns-processthreadsapi-process_power_throttling_state
PROCESS_POWER_THROTTLING_CURRENT_VERSION = 1
PROCESS_POWER_THROTTLING_EXECUTION_SPEED = 0x1
PROCESS_POWER_THROTTLING_IGNORE_TIMER_RESOLUTION = 0x4

# https://learn.microsoft.com/en-us/windows/win32/api/processthreadsapi/ns-processthreadsapi-thread_power_throttling_state
THREAD_POWER_THROTTLING_CURRENT_VERSION = 1
THREAD_POWER_THROTTLING_EXECUTION_SPEED = 0x1

# Process Priority Classes
# https://learn.microsoft.com/en-us/windows/win32/api/processthreadsapi/nf-processthreadsapi-setpriorityclass
NORMAL_PRIORITY_CLASS = 0x00000020
ABOVE_NORMAL_PRIORITY_CLASS = 0x00008000
HIGH_PRIORITY_CLASS = 0x00000080

PRIORITY_CLASS_MAP: dict[str, int] = {
    "normal": NORMAL_PRIORITY_CLASS,
    "above_normal": ABOVE_NORMAL_PRIORITY_CLASS,
    "high": HIGH_PRIORITY_CLASS,
}

# Thread Priority Levels
# https://learn.microsoft.com/en-us/windows/win32/api/processthreadsapi/nf-processthreadsapi-setthreadpriority
THREAD_PRIORITY_NORMAL = 0
THREAD_PRIORITY_HIGHEST = 2

# MMCSS AVRT Priority Levels
# https://learn.microsoft.com/en-us/windows/win32/api/avrt/ne-avrt-avrt_priority
AVRT_PRIORITY_NORMAL = 0
AVRT_PRIORITY_HIGH = 1
AVRT_PRIORITY_CRITICAL = 2

AVRT_PRIORITY_MAP: dict[str, int] = {
    "normal": AVRT_PRIORITY_NORMAL,
    "high": AVRT_PRIORITY_HIGH,
    "critical": AVRT_PRIORITY_CRITICAL,
}

# Multimedia Timer Error Code
TIMERR_NOERROR = 0


# ============================================================================
# Windows API Isolation Wrapper
# ============================================================================


class _WinApi:
    """Encapsulates Windows API DLL bindings and function signatures."""

    def __init__(self) -> None:
        WinDLL = getattr(ctypes, "WinDLL", ctypes.CDLL)
        kernel32 = WinDLL("kernel32", use_last_error=True)
        winmm = WinDLL("winmm", use_last_error=True)
        avrt = WinDLL("avrt", use_last_error=True)

        self.GetCurrentProcess = kernel32.GetCurrentProcess
        self.GetCurrentProcess.restype = ctypes.c_void_p
        self.GetCurrentProcess.argtypes = []

        self.GetCurrentThread = kernel32.GetCurrentThread
        self.GetCurrentThread.restype = ctypes.c_void_p
        self.GetCurrentThread.argtypes = []

        self.SetProcessInformation = kernel32.SetProcessInformation
        self.SetProcessInformation.restype = ctypes.c_int
        self.SetProcessInformation.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_uint32,
        ]

        self.SetThreadInformation = kernel32.SetThreadInformation
        self.SetThreadInformation.restype = ctypes.c_int
        self.SetThreadInformation.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_uint32,
        ]

        self.SetPriorityClass = kernel32.SetPriorityClass
        self.SetPriorityClass.restype = ctypes.c_int
        self.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]

        self.SetThreadPriority = kernel32.SetThreadPriority
        self.SetThreadPriority.restype = ctypes.c_int
        self.SetThreadPriority.argtypes = [ctypes.c_void_p, ctypes.c_int]

        self.timeGetDevCaps = winmm.timeGetDevCaps
        self.timeGetDevCaps.restype = ctypes.c_uint
        self.timeGetDevCaps.argtypes = [ctypes.POINTER(TIMECAPS), ctypes.c_uint]

        self.timeBeginPeriod = winmm.timeBeginPeriod
        self.timeBeginPeriod.restype = ctypes.c_uint
        self.timeBeginPeriod.argtypes = [ctypes.c_uint]

        self.timeEndPeriod = winmm.timeEndPeriod
        self.timeEndPeriod.restype = ctypes.c_uint
        self.timeEndPeriod.argtypes = [ctypes.c_uint]

        self.AvSetMmThreadCharacteristicsW = avrt.AvSetMmThreadCharacteristicsW
        self.AvSetMmThreadCharacteristicsW.restype = ctypes.c_void_p
        self.AvSetMmThreadCharacteristicsW.argtypes = [
            ctypes.c_wchar_p,
            ctypes.POINTER(ctypes.c_uint32),
        ]

        self.AvSetMmThreadPriority = avrt.AvSetMmThreadPriority
        self.AvSetMmThreadPriority.restype = ctypes.c_int
        self.AvSetMmThreadPriority.argtypes = [ctypes.c_void_p, ctypes.c_int]

        self.AvRevertMmThreadCharacteristics = avrt.AvRevertMmThreadCharacteristics
        self.AvRevertMmThreadCharacteristics.restype = ctypes.c_int
        self.AvRevertMmThreadCharacteristics.argtypes = [ctypes.c_void_p]


_WIN_API_SINGLETON: _WinApi | None = None
_WIN_API_LOADED = False


def _win_api() -> _WinApi | None:
    """Return a cached Windows API helper singleton or None on non-Windows/error."""
    global _WIN_API_SINGLETON, _WIN_API_LOADED
    if sys.platform != "win32":
        return None
    if _WIN_API_LOADED:
        return _WIN_API_SINGLETON
    with _state_lock:
        if _WIN_API_LOADED:
            return _WIN_API_SINGLETON
        try:
            _WIN_API_SINGLETON = _WinApi()
        except Exception as exc:
            _logger.debug("Failed to load Windows API libraries: %s", exc)
            _WIN_API_SINGLETON = None
        _WIN_API_LOADED = True
        return _WIN_API_SINGLETON


# ============================================================================
# Dataclasses & Reports
# ============================================================================


@dataclass
class SchedulingReport:
    """Detailed report of process-level real-time scheduling configuration."""

    timer_resolution: str = "skipped"
    power_throttling: str = "skipped"
    process_priority: str = "skipped"
    gil_switch_interval: str = "skipped"
    details: dict[str, Any] = field(default_factory=dict)

    def describe(self) -> dict[str, Any]:
        return {
            "timer_resolution": self.timer_resolution,
            "power_throttling": self.power_throttling,
            "process_priority": self.process_priority,
            "gil_switch_interval": self.gil_switch_interval,
            "details": dict(self.details),
        }


# ============================================================================
# Module State & Helper Utilities
# ============================================================================

def _load_default_perf_cfg() -> dict[str, Any]:
    default_cfg = bundled_root() / "config-default.json"
    with default_cfg.open("r", encoding="utf-8") as f:
        return dict(json.load(f)["performance"])


def _extract_perf_dict(config: Any) -> dict[str, Any] | None:
    if config is None:
        return None
    if isinstance(config, dict):
        return config
    perf = config.get("performance")
    return dict(perf) if isinstance(perf, dict) else None


_DEFAULT_PERF_CFG: dict[str, Any] = _load_default_perf_cfg()

_state_lock = threading.Lock()
_current_perf_cfg: dict[str, Any] = dict(_DEFAULT_PERF_CFG)
_active_timer_period: int | None = None
_original_switch_interval: float | None = None
_priority_changed: bool = False
_atexit_registered: bool = False
_last_report: SchedulingReport | None = None
_warned_failures: set[str] = set()


def _warn_once(key: str, message: str, *args: Any) -> None:
    with _state_lock:
        if key not in _warned_failures:
            _warned_failures.add(key)
            _logger.warning(message, *args)


def configure(perf_cfg: Any | None) -> None:
    """Update active scheduling configuration without applying process settings."""
    extracted = _extract_perf_dict(perf_cfg)
    if extracted is None:
        return
    with _state_lock:
        _current_perf_cfg.update(extracted)


def get_config() -> dict[str, Any]:
    """Retrieve a copy of current active scheduling configuration."""
    with _state_lock:
        return dict(_current_perf_cfg)


def describe() -> dict[str, Any]:
    """Return a diagnostic summary of process scheduling settings."""
    with _state_lock:
        if _last_report is not None:
            return _last_report.describe()
        return {
            "timer_resolution": "skipped",
            "power_throttling": "skipped",
            "process_priority": "skipped",
            "gil_switch_interval": "skipped",
            "details": {"status": "uninitialized"},
        }


# ============================================================================
# Public API
# ============================================================================


def apply_process_settings(perf_cfg: Any | None = None) -> SchedulingReport:
    """Apply real-time process settings safely across all operating systems.

    Safe on any OS, never raises, logs failures at WARNING once, idempotent.
    """
    global _active_timer_period, _original_switch_interval, _priority_changed
    global _atexit_registered, _last_report

    extracted = _extract_perf_dict(perf_cfg)
    with _state_lock:
        if extracted is not None:
            _current_perf_cfg.update(extracted)
        cfg = dict(_current_perf_cfg)

        if not _atexit_registered:
            atexit.register(shutdown)
            _atexit_registered = True

    report = SchedulingReport()
    is_windows = sys.platform == "win32"
    api = _win_api() if is_windows else None

    # a) Timer Resolution
    timer_ms = int(cfg.get("timer_resolution_ms", _DEFAULT_PERF_CFG["timer_resolution_ms"]))
    if timer_ms == 0:
        report.timer_resolution = "skipped (0 = disabled)"
    elif not is_windows:
        report.timer_resolution = "skipped: non-windows"
    elif api is None:
        report.timer_resolution = "failed: win_api unavailable"
        _warn_once("timer_win_api", "Windows multimedia timer API is unavailable.")
    else:
        try:
            target_ms = timer_ms
            caps = TIMECAPS()
            if api.timeGetDevCaps(ctypes.byref(caps), ctypes.sizeof(TIMECAPS)) == TIMERR_NOERROR:
                if caps.wPeriodMin <= caps.wPeriodMax:
                    target_ms = max(int(caps.wPeriodMin), min(timer_ms, int(caps.wPeriodMax)))
            with _state_lock:
                prev_period = _active_timer_period
            if prev_period == target_ms:
                res = TIMERR_NOERROR
            else:
                if prev_period is not None:
                    api.timeEndPeriod(prev_period)
                    with _state_lock:
                        _active_timer_period = None
                res = api.timeBeginPeriod(target_ms)
            if res == TIMERR_NOERROR:
                with _state_lock:
                    _active_timer_period = target_ms
                report.timer_resolution = f"applied ({target_ms} ms)"
                report.details["effective_timer_ms"] = target_ms
            else:
                report.timer_resolution = f"failed: error {res}"
                _warn_once("timer_period", "winmm.timeBeginPeriod(%d) failed with error %d", target_ms, res)
        except Exception as exc:
            report.timer_resolution = f"failed: {exc}"
            _warn_once("timer_period_exc", "Exception setting timer resolution: %s", exc)

    # b) Power Throttling (EcoQoS Opt-Out)
    disable_throttle = bool(cfg.get("disable_power_throttling", _DEFAULT_PERF_CFG["disable_power_throttling"]))
    if not disable_throttle:
        report.power_throttling = "skipped: disabled in config"
    elif not is_windows:
        report.power_throttling = "skipped: non-windows"
    elif api is None:
        report.power_throttling = "failed: win_api unavailable"
    else:
        try:
            # ControlMask = EXECUTION_SPEED (0x1) | IGNORE_TIMER_RESOLUTION (0x4)
            # StateMask = 0 disables throttling for those subsystems
            # https://learn.microsoft.com/en-us/windows/win32/api/processthreadsapi/ns-processthreadsapi-process_power_throttling_state
            state = PROCESS_POWER_THROTTLING_STATE(
                Version=PROCESS_POWER_THROTTLING_CURRENT_VERSION,
                ControlMask=PROCESS_POWER_THROTTLING_EXECUTION_SPEED | PROCESS_POWER_THROTTLING_IGNORE_TIMER_RESOLUTION,
                StateMask=0,
            )
            h_proc = api.GetCurrentProcess()
            ret = api.SetProcessInformation(
                h_proc,
                PROCESS_POWER_THROTTLING,
                ctypes.byref(state),
                ctypes.sizeof(state),
            )
            if ret:
                report.power_throttling = "applied"
                report.details["power_throttling_opt_out"] = True
            else:
                get_err = getattr(ctypes, "get_last_error", lambda: 0)
                err = get_err()
                # Unsupported OS versions or virtualization layers fail gracefully
                _logger.debug("SetProcessInformation(ProcessPowerThrottling) failed quietly: error %s", err)
                report.power_throttling = f"failed: error {err}"
        except Exception as exc:
            _logger.debug("SetProcessInformation error: %s", exc)
            report.power_throttling = f"failed: {exc}"

    # c) Process Priority Class
    pri_name = str(cfg.get("process_priority", _DEFAULT_PERF_CFG["process_priority"])).lower()
    if not is_windows:
        report.process_priority = "skipped: non-windows"
    elif api is None:
        report.process_priority = "failed: win_api unavailable"
    else:
        try:
            pri_const = PRIORITY_CLASS_MAP.get(pri_name, ABOVE_NORMAL_PRIORITY_CLASS)
            h_proc = api.GetCurrentProcess()
            ret = api.SetPriorityClass(h_proc, pri_const)
            if ret:
                with _state_lock:
                    _priority_changed = True
                report.process_priority = f"applied ({pri_name})"
                report.details["process_priority_class"] = pri_const
            else:
                get_err = getattr(ctypes, "get_last_error", lambda: 0)
                err = get_err()
                report.process_priority = f"failed: error {err}"
                _warn_once("process_priority", "SetPriorityClass(%s) failed with error %s", pri_name, err)
        except Exception as exc:
            report.process_priority = f"failed: {exc}"
            _warn_once("process_priority_exc", "Exception setting process priority: %s", exc)

    # d) CPython GIL Switch Interval (all OSes)
    gil_interval_ms = float(cfg.get("gil_switch_interval_ms", _DEFAULT_PERF_CFG["gil_switch_interval_ms"]))
    try:
        with _state_lock:
            if _original_switch_interval is None:
                _original_switch_interval = sys.getswitchinterval()
        sys.setswitchinterval(gil_interval_ms / 1000.0)
        report.gil_switch_interval = f"applied ({gil_interval_ms:.1f} ms)"
        report.details["gil_switch_interval_ms"] = gil_interval_ms
    except Exception as exc:
        report.gil_switch_interval = f"failed: {exc}"
        _warn_once("gil_switch_interval", "Failed to set GIL switch interval: %s", exc)

    with _state_lock:
        _last_report = report

    return report


class ThreadRegistration:
    """Context manager managing real-time priority & MMCSS registration for a worker thread."""

    def __init__(
        self,
        role: str,
        task: str | None = None,
        priority: str | None = None,
        mmcss_enabled: bool | None = None,
    ) -> None:
        self.role = role
        self.task = str(_DEFAULT_PERF_CFG["mmcss_task"] if task is None else task)
        self.priority = str(_DEFAULT_PERF_CFG["mmcss_priority"] if priority is None else priority)
        self.mmcss_enabled = bool(_DEFAULT_PERF_CFG["mmcss_enabled"] if mmcss_enabled is None else mmcss_enabled)
        self.handle: Any = None
        self.fallback_used: bool = False
        self.reverted: bool = False
        self.status: str = "unregistered"

    def __enter__(self) -> ThreadRegistration:
        if sys.platform != "win32":
            self.status = "skipped: non-windows"
            return self

        api = _win_api()
        if api is None:
            self.status = "skipped: api unavailable"
            return self

        # 1. Opt out of thread power throttling (EcoQoS)
        # https://learn.microsoft.com/en-us/windows/win32/api/processthreadsapi/nf-processthreadsapi-setthreadinformation
        try:
            cur_thread = api.GetCurrentThread()
            t_state = THREAD_POWER_THROTTLING_STATE(
                Version=THREAD_POWER_THROTTLING_CURRENT_VERSION,
                ControlMask=THREAD_POWER_THROTTLING_EXECUTION_SPEED,
                StateMask=0,
            )
            api.SetThreadInformation(
                cur_thread,
                THREAD_POWER_THROTTLING,
                ctypes.byref(t_state),
                ctypes.sizeof(t_state),
            )
        except Exception as exc:
            _logger.debug("SetThreadInformation(ThreadPowerThrottling) failed for %s: %s", self.role, exc)

        # 2. MMCSS Thread Characteristics
        # https://learn.microsoft.com/en-us/windows/win32/api/avrt/nf-avrt-avsetmmthreadcharacteristicsw
        # https://learn.microsoft.com/en-us/windows/win32/api/avrt/nf-avrt-avsetmmthreadpriority
        mmcss_success = False
        if self.mmcss_enabled:
            try:
                task_idx = ctypes.c_uint32(0)
                handle = api.AvSetMmThreadCharacteristicsW(self.task, ctypes.byref(task_idx))
                if handle:
                    self.handle = handle
                    pri_val = AVRT_PRIORITY_MAP.get(self.priority, AVRT_PRIORITY_HIGH)
                    api.AvSetMmThreadPriority(handle, pri_val)
                    mmcss_success = True
                    self.status = f"applied: mmcss ({self.task}/{self.priority})"
                else:
                    _warn_once(
                        f"mmcss_{self.role}",
                        "AvSetMmThreadCharacteristicsW failed for %s (role: %s)",
                        self.task,
                        self.role,
                    )
            except Exception as exc:
                _warn_once(
                    f"mmcss_exc_{self.role}",
                    "Exception during MMCSS registration for %s: %s",
                    self.role,
                    exc,
                )

        # 3. Fallback to SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST)
        # https://learn.microsoft.com/en-us/windows/win32/api/processthreadsapi/nf-processthreadsapi-setthreadpriority
        if not mmcss_success:
            try:
                cur_thread = api.GetCurrentThread()
                if api.SetThreadPriority(cur_thread, THREAD_PRIORITY_HIGHEST):
                    self.fallback_used = True
                    self.status = "applied: fallback (THREAD_PRIORITY_HIGHEST)"
                else:
                    err = ctypes.get_last_error()
                    self.status = f"failed: error {err}"
                    _warn_once(f"thread_pri_{self.role}", "SetThreadPriority failed for %s: error %s", self.role, err)
            except Exception as exc:
                self.status = f"failed: {exc}"
                _warn_once(f"thread_pri_exc_{self.role}", "Exception setting thread priority for %s: %s", self.role, exc)

        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        if self.reverted:
            return
        self.reverted = True

        if sys.platform != "win32":
            return

        api = _win_api()
        if api is None:
            return

        if self.handle:
            try:
                api.AvRevertMmThreadCharacteristics(self.handle)
            except Exception as exc:
                _logger.debug("AvRevertMmThreadCharacteristics error for %s: %s", self.role, exc)
            self.handle = None

        if self.fallback_used:
            try:
                cur_thread = api.GetCurrentThread()
                api.SetThreadPriority(cur_thread, THREAD_PRIORITY_NORMAL)
            except Exception as exc:
                _logger.debug("SetThreadPriority revert error for %s: %s", self.role, exc)
            self.fallback_used = False


def register_current_thread(role: str) -> ThreadRegistration:
    """Return a ThreadRegistration context manager for the calling thread."""
    cfg = get_config()
    return ThreadRegistration(
        role=role,
        task=str(cfg.get("mmcss_task", _DEFAULT_PERF_CFG["mmcss_task"])),
        priority=str(cfg.get("mmcss_priority", _DEFAULT_PERF_CFG["mmcss_priority"])),
        mmcss_enabled=bool(cfg.get("mmcss_enabled", _DEFAULT_PERF_CFG["mmcss_enabled"])),
    )


def shutdown() -> None:
    """Revert all process-level scheduling modifications cleanly and idempotently."""
    global _active_timer_period, _original_switch_interval, _priority_changed
    global _last_report

    with _state_lock:
        period_to_end = _active_timer_period
        _active_timer_period = None

        switch_interval_to_restore = _original_switch_interval
        _original_switch_interval = None

        priority_to_restore = _priority_changed
        _priority_changed = False

        _last_report = None

    is_windows = sys.platform == "win32"
    api = _win_api() if is_windows else None

    # Restore multimedia timer resolution
    if period_to_end is not None and api is not None:
        try:
            api.timeEndPeriod(period_to_end)
        except Exception as exc:
            _logger.debug("timeEndPeriod error during shutdown: %s", exc)

    # Restore process priority class
    if priority_to_restore and api is not None:
        try:
            h_proc = api.GetCurrentProcess()
            api.SetPriorityClass(h_proc, NORMAL_PRIORITY_CLASS)
        except Exception as exc:
            _logger.debug("SetPriorityClass error during shutdown: %s", exc)

    # Restore CPython GIL switch interval
    if switch_interval_to_restore is not None:
        try:
            sys.setswitchinterval(switch_interval_to_restore)
        except Exception as exc:
            _logger.debug("Failed to restore GIL switch interval: %s", exc)
